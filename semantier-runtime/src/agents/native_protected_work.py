"""A protected plugin operation reuses the incumbent Work owner and receipt row.

The package owns its deterministic transition. The host owns admission,
claim/reservation, the durable receipt and last-send fence. No plugin-specific
storage, platform route, real account or transport is defined here.
"""
from copy import deepcopy

from agents import job_store
from agents.durable_responsibility import ResponsibilityClaim, StaleResponsibilityClaim
from agents.native_protected_operation import (
    consume_current_native_dispatch,
    current_native_receipt_contract,
    hosted_work_binding,
    native_work_receipt_only,
    require_protected_native_work,
)
from services.core_work_service import CoreWorkService, lock


class ProtectedNativeWork:
    def __init__(self, context, active, *, work_id, title, work_input):
        self._context = context
        self._active = active
        self._work_id = work_id
        self._title = title
        self._selection = require_protected_native_work(context, work_id, title, work_input, active=active)
        self._input = deepcopy(work_input)
        self._run_id = "native-" + work_id
        self._service = CoreWorkService()
        self._receipt = current_native_receipt_contract(active)
        if self._input.get("receipt_namespace") != self._receipt.namespace:
            raise PermissionError("NATIVE_EFFECT_OWNER_REQUIRED")
        self._pending = None

    def _current(self):
        return require_protected_native_work(
            self._context, self._work_id, self._title, self._input, active=self._active,
        )

    def _stored(self):
        row = self._service._load(self._context, self._work_id)
        reservation = row.get("execution_reservation") or {}
        if (
            row.get("input") != self._input or row.get("title") != self._title
            or not row.get("responsibility_id") or reservation.get("run_id") != self._run_id
        ):
            raise StaleResponsibilityClaim("protected native operation identity changed")
        return row, reservation

    def _claim(self, row, reservation):
        _, responsibility = self._service._bind(self._context, row)
        return ResponsibilityClaim(
            responsibility.responsibility_id, responsibility.lease_owner,
            reservation["lease_epoch"], responsibility.lease_expires_at,
            reservation["checkpoint_version"],
        )

    def _storage(self):
        from agents.corework_execution import scheduler_storage, workspace_execution_storage
        from agents.task_process_boundary import scoped_runtime_credentials_protected

        return (scheduler_storage(self._context, workspace=True) if scoped_runtime_credentials_protected()
                else workspace_execution_storage(self._context))

    def retain(self, action, target, witness=None, draft_ref=None):
        """A transition defined by the selected installed package, not its caller."""
        self._current()
        with self._storage():
            return self._retain(action, target, witness, draft_ref)

    def _retain(self, action, target, witness, draft_ref):
        selection = self._current()
        starts = self._receipt.starts(action)
        if type(starts) is not bool:
            raise ValueError("NATIVE_EFFECT_INVALID")
        if native_work_receipt_only(self._active) and not starts:
            raise PermissionError("NATIVE_WORK_PHYSICAL_RECEIPT_REQUIRED")
        if self._pending is not None:
            _, sent = self._pending
            if not sent:
                raise PermissionError("NATIVE_EFFECT_NOT_DISPATCHED")
            self._pending = None
        claim = None
        if starts:
            work, _ = self._service.create(self._context, {
                "request_id": self._work_id, "title": self._title, "input": self._input,
            })
            execution = work.get("execution")
            if execution is None:
                claim = self._service.reserve_execution(
                    self._context, self._work_id, run_id=self._run_id, skill=selection.plugin_id,
                )
                if claim is None:
                    return {"status": "EFFECT_UNKNOWN", "dispatch": False, "reconcile_only": True,
                            "work_ref": self._work_id}
            elif execution.get("run_id") != self._run_id:
                raise StaleResponsibilityClaim("protected native operation owner changed")
        if claim is None:
            with lock(self._context, self._work_id):
                row, reservation = self._stored()
                prior = reservation.get("protected_native_receipt")
                if row.get("result_hash"):
                    if not prior or prior.get("namespace") != self._receipt.namespace:
                        raise StaleResponsibilityClaim("protected native receipt unavailable")
                    state, result = self._receipt.transition(deepcopy(prior["state"]), action,
                                                             target, witness, draft_ref)
                    if state != prior["state"] or result.get("dispatch") is not False:
                        raise StaleResponsibilityClaim("completed native effect cannot dispatch")
                    self._current()
                    return {**result, "dispatch": False, "reconcile_only": True,
                            "work_ref": self._work_id, "receipt": state}
                claim = self._claim(row, reservation)
        self._current()
        result = job_store.retain_managed_protected_native_receipt(
            context=self._context, active=self._active, work_id=self._work_id,
            title=self._title, expected_input=self._input, run_id=self._run_id,
            claim=claim, action=action, target=target, witness=witness, reference=draft_ref,
        )
        self._current()
        if result["dispatch"]:
            self._pending = ((claim, deepcopy(result)), False)
        terminal = result["receipt_terminal"]
        if type(terminal) is not bool:
            raise ValueError("NATIVE_EFFECT_INVALID_TERMINAL")
        if terminal and not native_work_receipt_only(self._active):
            if result["dispatch"]:
                raise ValueError("NATIVE_EFFECT_TERMINAL_DISPATCH")
            self._current()
            try:
                self._service.finish_execution(
                    self._context, self._work_id, claim=claim, run_id=self._run_id,
                    result={"status": result["status"], "receipt": result["receipt"]},
                )
            except StaleResponsibilityClaim:
                result["lifecycle_pending"] = True
        return result

    def before_send(self):
        """Consume only this in-process receipt's one last-send fence."""
        self._current()
        with self._storage():
            self._before_send()

    def _before_send(self):
        self._current()
        if native_work_receipt_only(self._active):
            raise PermissionError("NATIVE_WORK_ORIGINAL_WINDOW_REQUIRED")
        if self._pending is None or self._pending[1]:
            raise PermissionError("NATIVE_EFFECT_PERMIT_UNAVAILABLE")
        (claim, retained), _ = self._pending
        # Read the incumbent Work before asking for the native proof, then
        # revalidate it after receiving that proof. Do not keep the Work lock
        # through the bounded wait; a concurrent cancellation/revocation must
        # be able to change the durable claim and invalidate this attempt.
        self._require_retained_permit(claim, retained)
        self._current()
        consume_current_native_dispatch(self._active, retained["permit_digest"])
        self._require_retained_permit(claim, retained)
        self._current()
        self._pending = ((claim, retained), True)

    def _require_retained_permit(self, claim, retained):
        with lock(self._context, self._work_id):
            row, reservation = self._stored()
            own = reservation.get("protected_native_receipt")
            if (
                row.get("result_hash") or not own or own.get("namespace") != self._receipt.namespace
                or own.get("state") != retained["receipt"] or retained["dispatch"] is not True
            ):
                raise StaleResponsibilityClaim("protected native receipt changed")
            fresh = self._service.validate_execution(self._context, self._work_id,
                                                      claim=claim, run_id=self._run_id)
            if fresh.get("execution_reservation", {}).get("protected_native_receipt") != own:
                raise StaleResponsibilityClaim("protected native receipt changed")


    def hosted_handoff(self, permit_digest, *, consume=False):
        """Re-read or consume the exact existing Hosted reservation only.

        Trusted signed host calls this with its current receipt-only scope;
        it cannot issue a digest, admit a native main, or send. A different
        Work, claim, epoch, selection, turn, or terminal result fails closed.
        """
        self._current()
        if not native_work_receipt_only(self._active) or type(consume) is not bool:
            raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
        binding = hosted_work_binding(self._active)
        with self._storage():
            with lock(self._context, self._work_id):
                row, reservation = self._stored()
                envelope = reservation.get("protected_native_receipt")
                handoff = envelope.get("hosted_handoff") if type(envelope) is dict else None
                if (row.get("result_hash") or not envelope
                        or envelope.get("namespace") != self._receipt.namespace or envelope.get("terminal") is not False
                        or type(handoff) is not dict or handoff.get("permit_digest") != permit_digest
                        or (handoff.get("selection"), handoff.get("turn")) != binding
                        or handoff.get("state") not in ("reserved", "consumed")):
                    raise PermissionError("NATIVE_WORK_HOSTED_HANDOFF_REQUIRED")
                claim = self._claim(row, reservation)
                current = self._service.validate_execution(self._context, self._work_id,
                                                           claim=claim, run_id=self._run_id)
                if current.get("execution_reservation", {}).get("protected_native_receipt") != envelope:
                    raise StaleResponsibilityClaim("protected native receipt changed")
                observed = deepcopy(handoff)
            self._current()
            if not consume:
                return observed
            return job_store.consume_hosted_native_work_handoff(
                context=self._context, active=self._active, work_id=self._work_id,
                title=self._title, expected_input=self._input, run_id=self._run_id,
                claim=claim, permit_digest=permit_digest,
            )
