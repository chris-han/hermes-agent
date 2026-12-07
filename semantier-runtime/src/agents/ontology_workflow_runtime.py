"""Thin WorkflowExecutionIR adapter over Semantier durable responsibility owners."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from agents.durable_responsibility import (
    DETERMINISTIC_CONTINUE,
    EVENT,
    TERMINAL,
    WAIT_EXTERNAL,
    ContinuationDecision,
    DurableResponsibilityDispatcher,
    DurableResponsibilityStore,
)
from agents.effect_outbox import AtomicEffectOutbox


_KIND = "ontology_workflow_execution.v1"


def _canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class OntologyWorkflowRuntime:
    """Execute the admitted deterministic/wait/effect subset of compiled native IR.

    The instance binds to one execution hash through Durable Responsibility's
    immutable domain/workflow identity. Effect dispatch uses the existing atomic
    outbox; a non-ready effect is never blindly replayed.
    """

    def __init__(
        self,
        db_path: str | Path,
        execution: dict[str, Any],
        *,
        execution_hash: str,
        effect_handlers: dict[str, Callable[[dict[str, Any], str], str]],
        owner_id: str = "wingman:ontology-workflow",
    ) -> None:
        self.execution = json.loads(_canonical(execution))
        self.execution_hash = execution_hash
        self.effect_handlers = dict(effect_handlers)
        self.store = DurableResponsibilityStore(db_path)
        self.outbox = AtomicEffectOutbox(db_path)
        self._validate()
        self.dispatcher = DurableResponsibilityDispatcher(
            self.store, handlers={_KIND: self._handle}, owner_id=owner_id,
        )

    def _validate(self) -> None:
        if self.execution.get("schemaVersion") != "workflow_execution_ir.v1":
            raise ValueError("UNSUPPORTED_WORKFLOW_EXECUTION_IR")
        if not self.execution_hash.startswith("sha256:"):
            raise ValueError("EXECUTION_HASH_REQUIRED")
        operators = self.execution.get("operators")
        if not isinstance(operators, list) or not operators:
            raise ValueError("WORKFLOW_OPERATORS_REQUIRED")
        ids = [item.get("nodeRef") for item in operators]
        if any(not isinstance(item, str) or not item for item in ids) or len(ids) != len(set(ids)):
            raise ValueError("INVALID_WORKFLOW_OPERATORS")
        supported = {"deterministic", "wait", "effect", "terminal"}
        if any(item.get("operatorKind") not in supported for item in operators):
            raise ValueError("UNSUPPORTED_WORKFLOW_OPERATOR")
        for item in operators:
            kind = item["operatorKind"]
            if kind in {"deterministic", "effect"} and not item.get("binding", {}).get("implementationRef"):
                raise ValueError("EXECUTION_BINDING_UNAVAILABLE")
            if kind == "wait" and (not item.get("wait", {}).get("sourceRef") or not item.get("wait", {}).get("correlationKey")):
                raise ValueError("WAIT_IDENTITY_UNAVAILABLE")
        controllers = self.execution.get("controllers", [])
        if any(item.get("controllerKind") != "normal" for item in controllers):
            raise ValueError("UNSUPPORTED_WORKFLOW_CONTROLLER")
        node_set = set(ids)
        if any(item.get("sourceRef") not in node_set or item.get("targetRef") not in node_set for item in controllers):
            raise ValueError("INVALID_WORKFLOW_CONTROLLER")

    def start(self, *, workspace_id: str, instance_id: str, responsibility_id: str | None = None):
        if responsibility_id is not None:
            current = self.store.get(responsibility_id)
            if current is None or current.domain_ref != self.execution_hash or current.workflow_id != self.execution["workflowId"] or current.workflow_instance_id != instance_id:
                raise ValueError("RUNNING_INSTANCE_BINDING_IMMUTABLE")
            return current
        return self.store.ensure(
            responsibility_kind=_KIND,
            workspace_id=workspace_id,
            domain_ref=self.execution_hash,
            workflow_id=self.execution["workflowId"],
            workflow_instance_id=instance_id,
        )

    def run(self, responsibility_id: str):
        return self.dispatcher.run_one(responsibility_id=responsibility_id)

    def _session(self, checkpoint) -> dict[str, Any]:
        if not checkpoint.session_ref:
            return {"executionHash": self.execution_hash, "completed": [], "effectReceipts": []}
        value = json.loads(checkpoint.session_ref)
        if value.get("executionHash") != self.execution_hash:
            raise ValueError("RUNNING_INSTANCE_BINDING_IMMUTABLE")
        return value

    def _ready_operator(self, completed: set[str]):
        incoming: dict[str, set[str]] = {item["nodeRef"]: set() for item in self.execution["operators"]}
        for edge in self.execution.get("controllers", []):
            incoming[edge["targetRef"]].add(edge["sourceRef"])
        for operator in self.execution["operators"]:
            node = operator["nodeRef"]
            if node not in completed and incoming[node] <= completed:
                return operator
        return None

    def _handle(self, record, checkpoint, claim):
        if record.domain_ref != self.execution_hash or record.workflow_id != self.execution["workflowId"]:
            raise ValueError("RUNNING_INSTANCE_BINDING_IMMUTABLE")
        session = self._session(checkpoint)
        completed = set(session["completed"])
        operator = self._ready_operator(completed)
        if operator is None:
            raise ValueError("WORKFLOW_DEADLOCK")
        node = operator["nodeRef"]
        kind = operator["operatorKind"]
        if kind == "terminal":
            completed.add(node)
            session["completed"] = sorted(completed)
            return ContinuationDecision(disposition=TERMINAL, session_ref=_canonical(session))
        if kind == "wait":
            # A satisfied wake changes the live record back to READY while the
            # immutable latest checkpoint remains the registered wait.
            if checkpoint.lifecycle_state == WAIT_EXTERNAL and record.lifecycle_state != WAIT_EXTERNAL:
                completed.add(node)
                session["completed"] = sorted(completed)
                return ContinuationDecision(disposition=DETERMINISTIC_CONTINUE, session_ref=_canonical(session))
            wait = operator["wait"]
            return ContinuationDecision(
                disposition=WAIT_EXTERNAL,
                wait_kind=EVENT,
                wait_source_ref=wait["sourceRef"],
                wait_correlation_key=wait["correlationKey"],
                session_ref=_canonical(session),
            )
        if kind == "deterministic":
            completed.add(node)
            session["completed"] = sorted(completed)
            return ContinuationDecision(disposition=DETERMINISTIC_CONTINUE, session_ref=_canonical(session))

        implementation = operator["binding"]["implementationRef"]
        payload = _canonical({
            "executionHash": self.execution_hash,
            "workflowInstanceId": record.workflow_instance_id,
            "nodeRef": node,
            "implementationRef": implementation,
        }).encode()
        with self.outbox._connect() as conn:
            identity = self.outbox.enqueue_ready(
                conn,
                workflow_id=f"{record.workflow_id}:{record.workflow_instance_id}",
                effect_type=implementation,
                semantic_round=self.execution["operators"].index(operator) + 1,
                canonical_payload=payload,
            )
        effect = self.outbox.get(identity.effect_id)
        assert effect is not None
        if effect.state == "READY":
            attempt = f"attempt:{identity.effect_id}"
            if self.outbox.claim_dispatch(effect_id=identity.effect_id, attempt_id=attempt):
                handler = self.effect_handlers.get(implementation)
                if handler is None:
                    raise ValueError("EFFECT_HANDLER_UNAVAILABLE")
                receipt = handler(json.loads(payload), identity.idempotency_key)
                self.outbox.mark_completed(effect_id=identity.effect_id, attempt_id=attempt, receipt_ref=receipt)
            effect = self.outbox.get(identity.effect_id)
            assert effect is not None
        if effect.state != "COMPLETED" or not effect.receipt_ref:
            raise ValueError("EFFECT_RECONCILIATION_REQUIRED")
        completed.add(node)
        session["completed"] = sorted(completed)
        session["effectReceipts"] = sorted(set([*session["effectReceipts"], effect.receipt_ref]))
        return ContinuationDecision(
            disposition=DETERMINISTIC_CONTINUE,
            session_ref=_canonical(session),
            pending_effect_refs=(identity.effect_id,),
        )

    def result(self, responsibility_id: str) -> dict[str, Any]:
        record = self.store.get(responsibility_id)
        if record is None or record.lifecycle_state != TERMINAL:
            raise ValueError("WORKFLOW_NOT_TERMINAL")
        session = self._session(self.store.latest_checkpoint(responsibility_id))
        return {
            "workflowId": record.workflow_id,
            "workflowInstanceId": record.workflow_instance_id,
            "executionHash": self.execution_hash,
            "completed": session["completed"],
            "effectReceipts": session["effectReceipts"],
        }
