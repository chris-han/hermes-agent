"""Tutor's scoped plan pointer and request receipts on the existing ontology store."""

from contracts.semantic_kernel import DecisionRecord, Evidence
from contracts.tutor_learning import TutorPlanRevision
from eos.artifact_hashing import content_hash
from storage.hosted_postgres import sql_query
from storage.project_continuity_fence import project_fence_enabled


class TutorPlanStore:
    def __init__(self, build_store):
        self.store = build_store

    def result(self, *, organization_id, workspace_id, learner_id, project_ref, plan_ref, request_id, request_hash):
        return self.store.get_operation_result(
            organization_id=organization_id, workspace_id=workspace_id, actor_ref=learner_id,
            operation="TUTOR_PLAN_WRITE:" + content_hash([project_ref, plan_ref]), request_id=request_id,
            request_hash=request_hash, artifact_kind=TutorPlanRevision.ARTIFACT_KIND,
        )

    def revision(self, pin, *, organization_id, workspace_id, learner_id, project_ref, plan_ref):
        record = self.store.get(organization_id=organization_id, workspace_id=workspace_id,
                                artifact_ref=pin.artifact_ref, contract_type=TutorPlanRevision)
        if record is None or record.pin() != pin or (record.learner_id, record.project_ref, record.plan_ref) != (
            learner_id, project_ref, plan_ref,
        ):
            raise ValueError("TUTOR_PLAN_REVISION_UNAVAILABLE")
        return record

    def project_plans(self, *, organization_id, workspace_id, learner_id, project_ref):
        rows = self.store._connection.execute(sql_query(
            "SELECT request_id,receipt_ref,receipt_hash FROM workspace_operation_request_index WHERE organization_id=? AND workspace_id=? AND actor_ref=? AND operation='TUTOR_PLAN_HEAD' ORDER BY request_id",
            "SELECT request_id,receipt_ref,receipt_hash FROM workspace_operation_request_index WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s AND operation='TUTOR_PLAN_HEAD' ORDER BY request_id",
        ), (organization_id, workspace_id, learner_id)).fetchall()
        plans = []
        for key, ref, digest in rows:
            head = self.store.get(organization_id=organization_id, workspace_id=workspace_id,
                                  artifact_ref=ref, contract_type=TutorPlanRevision)
            if (head is None or head.artifact_hash != digest or head.learner_id != learner_id
                    or content_hash([head.project_ref, head.plan_ref]) != key):
                raise ValueError("TUTOR_PLAN_HEAD_INTEGRITY")
            if head.project_ref == project_ref:
                plans.append({"plan_ref": head.plan_ref, "goal": head.goal, "revision": head.revision})
        return plans

    def current(self, *, organization_id, workspace_id, learner_id, project_ref, plan_ref):
        key = content_hash([project_ref, plan_ref])
        row = self.store._connection.execute(sql_query(
            "SELECT receipt_ref,receipt_hash FROM workspace_operation_request_index WHERE organization_id=? AND workspace_id=? AND actor_ref=? AND operation='TUTOR_PLAN_HEAD' AND request_id=?",
            "SELECT receipt_ref,receipt_hash FROM workspace_operation_request_index WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s AND operation='TUTOR_PLAN_HEAD' AND request_id=%s",
        ), (organization_id, workspace_id, learner_id, key)).fetchone()
        if row is None:
            return None
        value = self.store.get(organization_id=organization_id, workspace_id=workspace_id,
                               artifact_ref=row[0], contract_type=TutorPlanRevision)
        if value is None or (value.artifact_hash, value.learner_id, value.project_ref, value.plan_ref) != (
            row[1], learner_id, project_ref, plan_ref,
        ):
            raise ValueError("TUTOR_PLAN_HEAD_INTEGRITY")
        return value

    def publish(self, revision, *, request_id, request_hash, verify_current, decisions=(), evidence=()):
        revision = TutorPlanRevision.model_validate(revision.model_dump(mode="json"))
        decisions = tuple(DecisionRecord.model_validate(item.model_dump(mode="json")) for item in decisions)
        evidence = tuple(Evidence.model_validate(item.model_dump(mode="json")) for item in evidence)
        scope = (revision.organization_id, revision.workspace_id, revision.learner_id)
        key = content_hash([revision.project_ref, revision.plan_ref])
        operation = "TUTOR_PLAN_WRITE:" + key
        winner = revision.pin()

        def validate(connection):
            nonlocal winner
            verify_current()
            saved = self.store.get_operation_result(
                organization_id=scope[0], workspace_id=scope[1], actor_ref=scope[2], operation=operation,
                request_id=request_id, request_hash=request_hash, artifact_kind=revision.ARTIFACT_KIND,
            )
            if saved is not None:
                winner = saved
                return False
            head = self.current(organization_id=scope[0], workspace_id=scope[1], learner_id=scope[2],
                                project_ref=revision.project_ref, plan_ref=revision.plan_ref)
            if ((head.pin() if head else None) != revision.predecessor or
                    revision.revision != (head.revision + 1 if head else 1)):
                raise ValueError("TUTOR_PLAN_REVISION_CONFLICT")
            frozen = {item.value_ref for item in head.exercises} if head else set()
            if any(attempt.exercise.artifact_ref not in frozen for attempt in revision.attempts):
                raise ValueError("TUTOR_EXERCISE_MUST_PRECEDE_SUBMISSION")
            if head and any(
                getattr(revision, field)[:len(getattr(head, field))] != getattr(head, field)
                for field in ("exercises", "attempts", "assessments", "lessons")
            ):
                raise ValueError("TUTOR_LEARNING_HISTORY_CHANGED")
            previous = {item.value_ref for item in head.assessments} if head else set()
            added = [item for item in revision.assessments if item.value_ref not in previous]
            self._verify_decisions(revision, added, decisions, evidence)
            return True

        def update(conn):
            insert = sql_query(
                "INSERT INTO workspace_operation_request_index "
                "(organization_id,workspace_id,actor_ref,operation,request_id,request_hash,receipt_ref,receipt_hash) "
                "VALUES (?,?,?,?,?,?,?,?)",
                "INSERT INTO workspace_operation_request_index "
                "(organization_id,workspace_id,actor_ref,operation,request_id,request_hash,receipt_ref,receipt_hash) "
                "VALUES (%s,%s,%s,%s,%s,%s,%s,%s)",
            )
            receipt = (request_hash, revision.artifact_ref, revision.artifact_hash)
            conn.execute(insert, (*scope, operation, request_id, *receipt))
            if revision.predecessor is None:
                conn.execute(insert, (*scope, "TUTOR_PLAN_HEAD", key, *receipt))
                return
            changed = conn.execute(sql_query(
                "UPDATE workspace_operation_request_index SET request_hash=?,receipt_ref=?,receipt_hash=? WHERE organization_id=? AND workspace_id=? AND actor_ref=? AND operation='TUTOR_PLAN_HEAD' AND request_id=? AND receipt_ref=? AND receipt_hash=?",
                "UPDATE workspace_operation_request_index SET request_hash=%s,receipt_ref=%s,receipt_hash=%s WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s AND operation='TUTOR_PLAN_HEAD' AND request_id=%s AND receipt_ref=%s AND receipt_hash=%s",
            ), (*receipt, *scope, key, revision.predecessor.artifact_ref, revision.predecessor.artifact_hash))
            if changed.rowcount != 1:
                raise ValueError("TUTOR_PLAN_REVISION_CONFLICT")

        self.store.atomic_write(artifacts=(*evidence, *decisions, revision), validate_before_insert=validate,
                                mutate_indexes=update, verify_before_commit=verify_current,
                                project_fence_scope=scope[0] if project_fence_enabled() else None)
        return winner

    @staticmethod
    def _verify_decisions(revision, assessments, decisions, evidence):
        by_pin = {item.artifact_ref: item for item in decisions}
        facts = {item.artifact_ref: item for item in evidence}
        if (len(by_pin) != len(decisions) or len(facts) != len(evidence)
                or set(by_pin) != {item.decision.artifact_ref for item in assessments}
                or set(facts) != {pin.artifact_ref for decision in decisions for pin in decision.evidence}):
            raise ValueError("TUTOR_DECISION_SET_MISMATCH")
        scope = revision.organization_id, revision.workspace_id
        for assessment in assessments:
            decision = by_pin[assessment.decision.artifact_ref]
            if (decision.pin() != assessment.decision or decision.subject != assessment.attempt
                    or decision.purpose != "EVALUATION" or decision.result_code != assessment.result
                    or (decision.organization_id, decision.workspace_id) != scope
                    or decision.actor_id != revision.learner_id):
                raise ValueError("TUTOR_ASSESSMENT_DECISION_MISMATCH")
            remaining = list(assessment.sources)
            for pin in decision.evidence:
                fact = facts[pin.artifact_ref]
                if fact.pin() != pin or (fact.organization_id, fact.workspace_id) != scope:
                    raise ValueError("TUTOR_DECISION_EVIDENCE_MISMATCH")
                matched = [entry for entry in remaining if entry.evidence in fact.provenance
                           and (entry.source_identity_ref, entry.source_hash, entry.selector_hash)
                           == (fact.source_ref, fact.source_hash, fact.selector_hash)]
                if len(matched) != 1:
                    raise ValueError("TUTOR_DECISION_EVIDENCE_MISMATCH")
                remaining.remove(matched[0])
            if remaining:
                raise ValueError("TUTOR_DECISION_EVIDENCE_MISMATCH")
