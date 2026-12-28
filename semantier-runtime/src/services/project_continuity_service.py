"""Development-only canonical Project access in the Workspace semantic owner."""

from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import os
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from contracts.ontology_building import ArtifactPinV1
from contracts.project_continuity import ProjectSemanticHead
from contracts.semantic_kernel import ContextGraph, DecisionRecord, ReasoningTrace
from contracts.knowledge_classification import RuntimeContextDTO
from contracts.ontology_workbench_context import WorkspaceArtifactPreparationV1, WorkspaceArtifactV1
from contracts.runtime_temporal_source import (
    RuntimeTemporalNormalizationV1, RuntimeTemporalSourceArchiveV1, RuntimeTemporalSourceGraphV1,
)
from contracts.semantic_kernel import Evidence, Ontology, validate_context_admission_transition
from contracts.project_graph_evaluation import PROJECT_GRAPH_DEV_VERSION
from eos.artifact_hashing import content_hash
from services.normalized_byte_custody import _context
from services.project_graph_admission_service import ProjectGraphAdmissionService
from services.working_context_projection_service import WorkingContextProjectionService
from services.workspace_artifact_service import WorkspaceArtifactService
from storage.hosted_postgres import sql_query


class ProjectIdentity(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    project_ref: str
    organization_id: str
    workspace_id: str
    owner_actor_id: str
    graph: ArtifactPinV1


WORKBENCH_GRAPH_POLICY = "workspace-runtime-target-preparation.v1"


class ProjectContinuityService:
    """Bind access to the signed current actor and existing Graph authority."""

    def __init__(self, *, store, source_store):
        self._store = store
        self._source_store = source_store
        self._graph = ProjectGraphAdmissionService(store=store, source_store=source_store)
        self._notes = WorkspaceArtifactService(
            build_store=store, authority_resolver=self._graph._authority, max_bytes=65536,
        )

    @staticmethod
    def _scope(request):
        if os.environ.get("SEMANTIER_PROJECT_CONTINUITY_DEV") != "1":
            raise PermissionError("PROJECT_DEV_DISABLED")
        ctx = _context(request)
        return ctx.organization_id, ctx.workspace_id, ctx.user_id

    @staticmethod
    def _session_ref(ctx) -> str:
        if not ctx.session_token_hash:
            raise PermissionError("PROJECT_SESSION_REQUIRED")
        return "project-session:" + content_hash(("project-transport-v1", ctx.session_token_hash))

    @staticmethod
    def _identity(scope, row):
        return ProjectIdentity(
            project_ref=row[0], organization_id=scope[0], workspace_id=scope[1],
            owner_actor_id=scope[2],
            graph=ArtifactPinV1(artifact_kind="context_graph", artifact_ref=row[1], artifact_hash=row[2]),
        )

    def _active_project(self, scope, project_ref):
        row = self._store._connection.execute(
            """SELECT project_ref, graph_ref, graph_hash FROM workspace_projects
               WHERE organization_id=%s AND workspace_id=%s AND owner_actor_id=%s
                 AND project_ref=%s AND retired_at IS NULL""",
            (*scope, project_ref),
        ).fetchone()
        if row is None:
            raise PermissionError("PROJECT_UNAVAILABLE")
        return self._identity(scope, row)

    def _exact_graph_input(self, scope, pin, model):
        value = self._store.get(
            organization_id=scope[0], workspace_id=scope[1],
            artifact_ref=pin.artifact_ref, contract_type=model,
        )
        if value is None or (value.organization_id, value.workspace_id) != scope[:2]:
            raise ValueError("PROJECT_GRAPH_DEPENDENCY_UNAVAILABLE")
        return value

    def _workbench_graph(self, ctx, scope, graph):
        """Reopen the original Workbench admission and its published source bytes."""
        if graph.world.source_graph is None or graph.formation.formation_policy is None:
            raise ValueError("PROJECT_GRAPH_DEPENDENCY_UNAVAILABLE")
        proposed = self._exact_graph_input(scope, graph.predecessor, ContextGraph)
        decision = self._exact_graph_input(scope, graph.admission_decision, DecisionRecord)
        validate_context_admission_transition(proposed, decision, graph)
        if (
            decision.actor_id != scope[2]
            or decision.result_code != "ADMITTED"
            or decision.authorization.operation != "ADMIT_CONTEXT"
            or decision.reasoning.strategy != "governed_context_admission"
            or decision.evidence != graph.evidence
            or proposed.intent != graph.intent
            or proposed.world != graph.world
            or proposed.nodes != graph.nodes
            or proposed.edges != graph.edges
            or proposed.assertions != graph.assertions
            or proposed.evidence != graph.evidence
            or proposed.formation.model_copy(update={"predecessor_context": proposed.pin()}) != graph.formation
        ):
            raise ValueError("PROJECT_GRAPH_ADMISSION_MISMATCH")

        receipt = self._store._connection.execute(
            sql_query(
                """SELECT request_id FROM workspace_operation_request_index
                   WHERE organization_id=? AND workspace_id=? AND actor_ref=?
                     AND operation='START_RUNTIME' AND receipt_ref=? AND receipt_hash=?""",
                """SELECT request_id FROM workspace_operation_request_index
                   WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s
                     AND operation='START_RUNTIME' AND receipt_ref=%s AND receipt_hash=%s""",
            ),
            (*scope, graph.artifact_ref, graph.artifact_hash),
        ).fetchmany(2)
        if len(receipt) != 1:
            raise ValueError("PROJECT_GRAPH_ADMISSION_MISMATCH")

        policy = graph.formation.formation_policy
        preparation = self._notes._get(ctx, policy, WorkspaceArtifactPreparationV1, "preparation_hash")
        source_pin = graph.world.source_graph
        if (
            policy.artifact_kind != "workspace_artifact_preparation"
            or preparation.preparation_ref != policy.artifact_ref
            or preparation.prepared_by != scope[2]
            or preparation.purpose != "RUNTIME_TARGET"
            or preparation.outcome != "READY"
            or source_pin not in preparation.derived_artifact_pins
        ):
            raise ValueError("PROJECT_GRAPH_PREPARATION_MISMATCH")
        artifact = self._notes.resolve(ctx=ctx, artifact_pin=preparation.artifact_pin)
        source = self._exact_graph_input(scope, source_pin, RuntimeTemporalSourceGraphV1)
        archive = self._exact_graph_input(scope, source.source, RuntimeTemporalSourceArchiveV1)
        normalization = self._exact_graph_input(scope, source.normalization, RuntimeTemporalNormalizationV1)
        if (
            source.artifact_pin() != source_pin
            or source.ontology != graph.ontology
            or set(graph.evidence) != set(source.evidence) | {
                evidence for assertion in graph.assertions for evidence in assertion.evidence
            }
            or archive.artifact_pin() != source.source
            or normalization.artifact_pin() != source.normalization
            or normalization.source != source.source
            or not {source.source, source.normalization} <= set(preparation.derived_artifact_pins)
            or archive.content_hash != artifact.content_hash
            or {source.actor_id, archive.actor_id} != {scope[2]}
        ):
            raise ValueError("PROJECT_GRAPH_SOURCE_MISMATCH")
        for pin, model in ((graph.ontology, Ontology), *((item, Evidence) for item in graph.evidence)):
            if self._exact_graph_input(scope, pin, model).pin() != pin:
                raise ValueError("PROJECT_GRAPH_DEPENDENCY_MISMATCH")
        for pin in set(graph.evidence) - set(source.evidence):
            evidence = self._exact_graph_input(scope, pin, Evidence)
            if (
                evidence.evidence_role != "temporal_source_relationship"
                or evidence.source_ref != archive.archive_ref
                or evidence.source_hash != archive.content_hash
                or set(evidence.provenance) != {source.source, source.normalization}
                or not evidence.selector.exact_quote
            ):
                raise ValueError("PROJECT_GRAPH_DEPENDENCY_MISMATCH")
        return decision

    def _verify_graph(self, request, scope, pin, *, current=True, **task):
        if self._scope(request) != scope:
            raise PermissionError("PROJECT_UNAVAILABLE")
        graph = self._exact_graph_input(scope, pin, ContextGraph)
        if graph.pin() != pin or graph.state != "ADMITTED":
            raise ValueError("PROJECT_GRAPH_ADMITTED_REQUIRED")
        if graph.formation.formation_policy_version == PROJECT_GRAPH_DEV_VERSION:
            return self._graph.replay(request, graph_pin=pin, project_context=current, **task)
        if graph.formation.formation_policy_version != WORKBENCH_GRAPH_POLICY:
            raise ValueError("PROJECT_GRAPH_POLICY_UNSUPPORTED")
        decision = self._workbench_graph(_context(request), scope, graph)
        if not current:
            return graph, decision
        return WorkingContextProjectionService(
            build_store=self._store, authority_resolver=self._graph._authority,
            runtime_actor_id="project-continuity",
        ).project(
            actor_context=RuntimeContextDTO(scope[0], scope[1], scope[2]),
            context=pin, task_ref=task.get("task_ref", graph.artifact_ref),
            task_goal=task.get("task_goal", graph.intent.goal),
            selected_node_ids=tuple(node.node_id for node in graph.nodes),
            selected_edge_ids=tuple(edge.edge_id for edge in graph.edges),
            selected_assertion_ids=tuple(item.assertion_id for item in graph.assertions),
            delegated_operation="form-working-context", commitment_mode="CONFIRM",
            formed_at=datetime.now(timezone.utc),
        )

    def create(self, request, *, graph_pin: ArtifactPinV1) -> ProjectIdentity:
        scope = self._scope(request)
        project = self._identity(scope, (f"project:{uuid4().hex}", graph_pin.artifact_ref, graph_pin.artifact_hash))
        if project.graph != graph_pin:
            raise ValueError("PROJECT_GRAPH_PIN_INVALID")

        def validate(_):
            self._verify_graph(request, scope, project.graph)
            return True

        def insert(conn):
            conn.execute(
                """INSERT INTO workspace_projects
                   (organization_id, workspace_id, owner_actor_id, project_ref, graph_ref, graph_hash, created_at)
                   VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (*scope, project.project_ref, project.graph.artifact_ref, project.graph.artifact_hash,
                 datetime.now(timezone.utc).isoformat()),
            )

        self._store.atomic_write(
            artifacts=(), validate_before_insert=validate, mutate_indexes=insert,
            project_fence_scope=scope[0],
        )
        return project

    def get(self, request, *, project_ref: str) -> ProjectIdentity:
        scope = self._scope(request)
        project = self._active_project(scope, project_ref)
        self._verify_graph(request, scope, project.graph)
        return project

    def active_for_tutor_progress(self, request, *, project_ref: str) -> ProjectIdentity:
        """Resolve the active scoped project without replaying its unrelated graph payload.

        Tutor progress validates its immutable plan and every current evidence source below;
        it needs project ownership and retirement state, not a graph materialization.
        """
        return self._active_project(self._scope(request), project_ref)

    def list(self, request) -> tuple[ProjectIdentity, ...]:
        scope = self._scope(request)
        rows = self._store._connection.execute(
            """SELECT project_ref, graph_ref, graph_hash FROM workspace_projects
               WHERE organization_id=%s AND workspace_id=%s AND owner_actor_id=%s
                 AND retired_at IS NULL ORDER BY project_ref""",
            scope,
        ).fetchall()
        projects = tuple(self._identity(scope, row) for row in rows)
        for project in projects:
            self._verify_graph(request, scope, project.graph)
        return projects

    def retire(self, request, *, project_ref: str) -> None:
        scope = self._scope(request)

        def validate(_):
            project = self._active_project(scope, project_ref)
            self._verify_graph(request, scope, project.graph, current=False)
            return True

        def retire_project(conn):
            result = conn.execute(
                """UPDATE workspace_projects SET retired_at=%s
                   WHERE organization_id=%s AND workspace_id=%s AND owner_actor_id=%s
                     AND project_ref=%s AND retired_at IS NULL""",
                (datetime.now(timezone.utc).isoformat(), *scope, project_ref),
            )
            if result.rowcount != 1:
                raise PermissionError("PROJECT_UNAVAILABLE")

        self._store.atomic_write(
            artifacts=(), validate_before_insert=validate, mutate_indexes=retire_project,
            project_fence_scope=scope[0],
        )

    def _note(self, request, scope, pin):
        ctx = _context(request)
        if (ctx.organization_id, ctx.workspace_id, ctx.user_id) != scope:
            raise PermissionError("PROJECT_UNAVAILABLE")
        note = self._notes.resolve(ctx=ctx, artifact_pin=pin)
        if note.created_by != scope[2] or note.media_type != "text/markdown":
            raise ValueError("PROJECT_NOTE_INVALID")

    def _pointer(self, scope, project_ref):
        row = self._store._connection.execute(
            """SELECT head_ref, head_hash FROM workspace_projects
               WHERE organization_id=%s AND workspace_id=%s AND owner_actor_id=%s
                 AND project_ref=%s AND retired_at IS NULL""",
            (*scope, project_ref),
        ).fetchone()
        if row is None:
            raise PermissionError("PROJECT_UNAVAILABLE")
        ref, digest = row
        if (ref is None) != (digest is None):
            raise ValueError("PROJECT_HEAD_INTEGRITY")
        return None if ref is None else ArtifactPinV1(
            artifact_kind=ProjectSemanticHead.ARTIFACT_KIND, artifact_ref=ref, artifact_hash=digest,
        )

    def _head(self, project, pin):
        published = self._store._connection.execute(
            """SELECT 1 FROM workspace_operation_request_index
               WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s
                 AND operation=%s AND receipt_ref=%s AND receipt_hash=%s""",
            (project.organization_id, project.workspace_id, project.owner_actor_id,
             self._commit_operation(project.project_ref), pin.artifact_ref, pin.artifact_hash),
        ).fetchone()
        if published is None:
            raise ValueError("PROJECT_HEAD_INTEGRITY")
        head = self._store.get(
            organization_id=project.organization_id, workspace_id=project.workspace_id,
            artifact_ref=pin.artifact_ref, contract_type=ProjectSemanticHead,
        )
        if head is None or head.pin() != pin or (
            head.project_ref, head.owner_actor_id, head.graph
        ) != (project.project_ref, project.owner_actor_id, project.graph):
            raise ValueError("PROJECT_HEAD_INTEGRITY")
        return head

    @staticmethod
    def _commit_operation(project_ref: str) -> str:
        return f"PROJECT_HEAD_COMMIT:{project_ref}"

    @staticmethod
    def _decision(fields, graph, note, scope, now):
        # The Head carries the authored text. The DecisionRecord binds the same
        # text through its result code and pins the existing Note and Graph.
        return DecisionRecord.create(
            organization_id=scope[0], workspace_id=scope[1], actor_id=scope[2],
            purpose="EVALUATION", subject=note, context=graph.pin(), ontology=graph.ontology,
            result_code="PROJECT_DECISION:" + content_hash(fields), epistemic_status="KNOWN",
            evidence=graph.evidence, reasoning=ReasoningTrace(
                strategy="authenticated-author-decision", reasoning_version="1", invocations=(),
            ), reasoner_identity=scope[2], recorded_at=now,
        )

    def current_head(self, request, *, project_ref: str) -> ProjectSemanticHead | None:
        scope = self._scope(request)
        project = self._active_project(scope, project_ref)
        self._verify_graph(request, scope, project.graph)
        pin = self._pointer(scope, project_ref)
        if pin is None:
            return None
        return self.replay(request, project_ref=project_ref, head_pin=pin)[0]

    def commit(
        self, request, *, project_ref: str, request_id: str,
        expected_head: ArtifactPinV1 | None, note: ArtifactPinV1,
        goal: str, question: str, claim: str, rationale: str,
    ) -> ProjectSemanticHead:
        scope = self._scope(request)
        session_ref = self._session_ref(_context(request))
        project = self._active_project(scope, project_ref)
        if not 1 <= len(request_id) <= 128:
            raise ValueError("PROJECT_REQUEST_ID_INVALID")
        fields = dict(goal=goal, question=question, claim=claim, rationale=rationale)
        if any(not value.strip() for value in fields.values()):
            raise ValueError("PROJECT_DECISION_TEXT_REQUIRED")
        note = ArtifactPinV1.model_validate(note)
        if expected_head is not None:
            expected_head = ArtifactPinV1.model_validate(expected_head)
        request_hash = "sha256:" + content_hash({
            "project": project_ref, "decision": fields, "note": note.model_dump(mode="json"),
            "parent": expected_head.model_dump(mode="json") if expected_head is not None else None,
        })
        operation = dict(
            organization_id=scope[0], workspace_id=scope[1], actor_ref=scope[2],
            operation=self._commit_operation(project_ref), request_id=request_id, request_hash=request_hash,
        )
        self._verify_graph(request, scope, project.graph)
        self._note(request, scope, note)
        graph, admission = self._verify_graph(request, scope, project.graph, current=False)
        parent = self._head(project, expected_head) if expected_head is not None else None
        now = datetime.now(timezone.utc)
        decision = self._decision(fields, graph, note, scope, now)
        head = ProjectSemanticHead.create(
            organization_id=scope[0], workspace_id=scope[1], owner_actor_id=scope[2],
            project_ref=project_ref, revision=1 if parent is None else parent.revision + 1,
            parent=expected_head, note=note, graph=graph.pin(), admission=admission.pin(),
            ontology=graph.ontology, evidence=graph.evidence, decision=decision.pin(),
            transport_session_ref=session_ref, recorded_at=now, **fields,
        )
        result = head

        def verify_current():
            if self._active_project(scope, project_ref) != project:
                raise PermissionError("PROJECT_UNAVAILABLE")
            self._verify_graph(request, scope, project.graph)
            self._note(request, scope, note)

        def validate(_):
            nonlocal result
            verify_current()
            saved = self._store.get_operation_result(**operation, artifact_kind=head.ARTIFACT_KIND)
            if saved is not None:
                result = self._head(project, saved)
                return False
            if self._pointer(scope, project_ref) != expected_head:
                raise ValueError("PROJECT_HEAD_CONFLICT")
            return True

        def publish(conn):
            match_ref = expected_head.artifact_ref if expected_head is not None else None
            match_hash = expected_head.artifact_hash if expected_head is not None else None
            updated = conn.execute(
                """UPDATE workspace_projects SET head_ref=%s, head_hash=%s
                   WHERE organization_id=%s AND workspace_id=%s AND owner_actor_id=%s
                     AND project_ref=%s AND retired_at IS NULL
                     AND head_ref IS NOT DISTINCT FROM %s AND head_hash IS NOT DISTINCT FROM %s""",
                (head.artifact_ref, head.artifact_hash, *scope, project_ref, match_ref, match_hash),
            )
            if updated.rowcount != 1:
                raise ValueError("PROJECT_HEAD_CONFLICT")
            conn.execute(
                """INSERT INTO workspace_operation_request_index
                   (organization_id, workspace_id, actor_ref, operation, request_id, request_hash, receipt_ref, receipt_hash)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                (*scope, operation["operation"], request_id, request_hash, head.artifact_ref, head.artifact_hash),
            )

        self._store.atomic_write(
            artifacts=(decision, head), validate_before_insert=validate, mutate_indexes=publish,
            verify_before_commit=verify_current, project_fence_scope=scope[0],
        )
        return result


    def _require_logical_task_binding(self, request, logical):
        from agents.webapi.project_folder_routes import require_project_task
        from contracts.project_task_association import assert_current_native_task

        scope = self._scope(request)
        ctx = _context(request)
        self._session_ref(ctx)
        if (ctx.organization_id, ctx.workspace_id, ctx.user_id) != scope:
            raise PermissionError("PROJECT_UNAVAILABLE")
        row = require_project_task(
            ctx, logical.logical_project_id, logical.session_ref, logical.project_binding_revision,
        )
        assert_current_native_task(logical, row)
        return scope

    def _logical_task_association_row(self, operation):
        return self._store._connection.execute(
            sql_query(
                """SELECT request_hash,receipt_ref,receipt_hash FROM workspace_operation_request_index
                   WHERE organization_id=? AND workspace_id=? AND actor_ref=? AND operation=? AND request_id=?""",
                """SELECT request_hash,receipt_ref,receipt_hash FROM workspace_operation_request_index
                   WHERE organization_id=%s AND workspace_id=%s AND actor_ref=%s AND operation=%s AND request_id=%s""",
            ),
            (operation["organization_id"], operation["workspace_id"], operation["actor_ref"],
             operation["operation"], operation["request_id"]),
        ).fetchone()

    def resolve_logical_task_project(self, request, *, logical):
        """Read an explicit immutable owner association; never infer one from a session."""
        from contracts.project_task_association import (
            LogicalProjectTaskV1, ProjectTaskAssociationV1, association_operation, verify_association_index,
        )

        logical = LogicalProjectTaskV1.model_validate(logical.model_dump(mode="python"))
        scope = self._require_logical_task_binding(request, logical)
        operation = association_operation(scope, logical)
        row = self._logical_task_association_row(operation)
        if row is None:
            return None
        anchor = self._store.get(
            organization_id=scope[0], workspace_id=scope[1],
            artifact_ref=row[1], contract_type=ProjectSemanticHead,
        )
        verify_association_index(scope, logical, anchor, row)
        # Existing signed Project/Work readback validates the published
        # historical head and the complete active chain. No Work lookup is made.
        readback = self.replay_case_work(request, project_ref=anchor.project_ref, head_pin=anchor.pin())
        if (
            readback["head"] != anchor
            or self._require_logical_task_binding(request, logical) != scope
            or self._pointer(scope, anchor.project_ref) != readback["current_head"]
        ):
            raise PermissionError("PROJECT_TASK_ASSOCIATION_CHANGED")
        return ProjectTaskAssociationV1.from_owner_replay(
            scope=scope, logical=logical, anchor=anchor, current_head=readback["current_head"],
            current_head_observed_at=readback["current_head_observed_at"],
        )

    def bind_logical_task_project(self, request, *, logical, project_ref: str, head_pin: ArtifactPinV1):
        """Explicit owner operation, not a route or automatic Project/Work creation.

        A new slot requires the currently published semantic Project head and
        native logical-task revisions. An exact repeated association is immutable;
        another head or Project in the same slot is conflict, never repoint.
        """
        from contracts.project_task_association import (
            LogicalProjectTaskV1, association_operation, association_request_hash, verify_association_index,
            assert_current_project_replay,
        )

        logical = LogicalProjectTaskV1.model_validate(logical.model_dump(mode="python"))
        scope = self._require_logical_task_binding(request, logical)
        anchor, _ = self.replay(request, project_ref=project_ref, head_pin=head_pin)
        if anchor.pin() != head_pin:
            raise ValueError("PROJECT_TASK_ASSOCIATION_HEAD")
        operation = association_operation(scope, logical)
        request_hash = association_request_hash(scope, logical, anchor)

        def verify_current():
            if self._require_logical_task_binding(request, logical) != scope:
                raise PermissionError("PROJECT_TASK_ASSOCIATION_CHANGED")
            project = self._active_project(scope, project_ref)
            if self._pointer(scope, project_ref) != head_pin:
                raise ValueError("PROJECT_TASK_ASSOCIATION_STALE_HEAD")
            self._verify_graph(request, scope, project.graph)
            readback = self.replay_case_work(request, project_ref=project_ref, head_pin=head_pin)
            assert_current_project_replay(scope, anchor, readback)
            if self._require_logical_task_binding(request, logical) != scope:
                raise PermissionError("PROJECT_TASK_ASSOCIATION_CHANGED")

        def validate(_):
            if self._require_logical_task_binding(request, logical) != scope:
                raise PermissionError("PROJECT_TASK_ASSOCIATION_CHANGED")
            row = self._logical_task_association_row(operation)
            if row is not None:
                verify_association_index(scope, logical, anchor, row)
                # Idempotent historical replay: current head may have advanced.
                retained, _ = self.replay(request, project_ref=project_ref, head_pin=head_pin)
                if retained != anchor:
                    raise ValueError("PROJECT_TASK_ASSOCIATION_CONFLICT")
                return False
            verify_current()
            return True

        def publish(conn):
            conn.execute(
                sql_query(
                    """INSERT INTO workspace_operation_request_index
                       (organization_id,workspace_id,actor_ref,operation,request_id,request_hash,receipt_ref,receipt_hash)
                       VALUES (?,?,?,?,?,?,?,?)""",
                    """INSERT INTO workspace_operation_request_index
                       (organization_id,workspace_id,actor_ref,operation,request_id,request_hash,receipt_ref,receipt_hash)
                       VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
                ),
                (*scope, operation["operation"], operation["request_id"], request_hash,
                 anchor.artifact_ref, anchor.artifact_hash),
            )

        self._store.atomic_write(
            artifacts=(), validate_before_insert=validate, mutate_indexes=publish,
            verify_before_commit=verify_current, project_fence_scope=scope[0],
        )
        # Independent stores are not one atomic current snapshot. A logical
        # rebind racing publication leaves an old historical slot, not a
        # current mapping, and no external effect/automatic retry follows.
        result = self.resolve_logical_task_project(request, logical=logical)
        if result is None or result.association_head != head_pin:
            raise PermissionError("PROJECT_TASK_ASSOCIATION_CHANGED")
        return result

    def materials(self, request):
        scope = self._scope(request)
        ctx = _context(request)
        tenant = dict(organization_id=scope[0], workspace_id=scope[1])
        graphs, notes = [], []
        for item in self._store.list_artifact_pins(**tenant, schema_version="semantier.context_graph.v1"):
            graph = self._store.get(**tenant, artifact_ref=item.artifact_ref, contract_type=ContextGraph)
            if graph is None or graph.state != "ADMITTED":
                continue
            if graph.artifact_hash != item.artifact_hash:
                raise ValueError("PROJECT_GRAPH_PIN_INVALID")
            try:
                self._verify_graph(request, scope, graph.pin())
            except (ValueError, PermissionError, FileNotFoundError):
                continue
            graphs.append({"pin": graph.pin(), "label": graph.intent.goal})

        for item in self._store.list_artifact_pins(**tenant, schema_version="workspace_artifact.v1"):
            note = self._store.get(**tenant, artifact_ref=item.artifact_ref, contract_type=WorkspaceArtifactV1)
            if note is None or note.created_by != scope[2] or note.media_type != "text/markdown":
                continue
            pin = ArtifactPinV1(artifact_kind="workspace_artifact", artifact_ref=item.artifact_ref,
                                artifact_hash=item.artifact_hash)
            try:
                self._note(request, scope, pin)
            except (ValueError, FileNotFoundError):
                continue
            notes.append({"pin": pin, "label": note.original_name})
        return {"graphs": graphs, "notes": notes}

    def teach_tutor_objective(self, request, *, project_ref, command, teach, release, infer):
        from services.tutor_teaching_service import teach_objective
        from services.tutor_source_service import TutorSourceService
        from storage.tutor_plan_store import TutorPlanStore

        return teach_objective(request, projects=self, plans=TutorPlanStore(self._store),
                               sources=TutorSourceService(self._source_store), project_ref=project_ref,
                               command=command, teach=teach, release=release, infer=infer)

    def prepare_tutor_exercise(self, request, *, project_ref, command, prepare):
        from services.tutor_practice_service import TutorPracticeService
        from services.tutor_source_service import TutorSourceService
        from storage.tutor_plan_store import TutorPlanStore

        service = TutorPracticeService(projects=self, plans=TutorPlanStore(self._store),
                                       sources=TutorSourceService(self._source_store))
        return service.prepare(request, project_ref=project_ref, command=command, build_exercise=prepare)

    def assessment_graph(self, request, *, project):
        graph, _ = self._verify_graph(request, self._scope(request), project.graph, current=False)
        return graph

    def review_tutor_key(self, request, *, project_ref, command, invoke):
        from storage.tutor_plan_store import TutorPlanStore

        project = self.get(request, project_ref=project_ref)
        head = TutorPlanStore(self._store).current(organization_id=project.organization_id,
            workspace_id=project.workspace_id, learner_id=project.owner_actor_id,
            project_ref=project_ref, plan_ref=command.plan_ref)
        assessment = next((a for a in head.assessments if a.value_ref == command.assessment_ref), None) if head else None
        if assessment is None or assessment.exercise.artifact_ref != command.exercise_ref:
            raise ValueError("TUTOR_CURRENT_ASSESSMENT_REQUIRED")
        attempt = next(a for a in head.attempts if a.pin() == assessment.attempt)
        args = dict(project_ref=project_ref, plan_ref=head.plan_ref, exercise_ref=command.exercise_ref,
                    expected_revision=command.expected_revision, request_id=command.request_id, answer=attempt.answer)
        return invoke(args, lambda grade, release: self.submit_tutor_answer(
            request, project_ref=project_ref, command=command, grade=grade, release=release))

    def submit_tutor_answer(self, request, *, project_ref, command, grade, release):
        from services.tutor_submission_service import TutorSubmissionService
        from services.tutor_source_service import TutorSourceService
        from storage.tutor_plan_store import TutorPlanStore

        service = TutorSubmissionService(projects=self, plans=TutorPlanStore(self._store),
                                         sources=TutorSourceService(self._source_store))
        return service.submit(request, project_ref=project_ref, command=command, grade=grade, release=release)

    @contextmanager
    def _tutor_preparation(self):
        from services.workspace_artifact_preparation_service import (
            KnowledgeDesignSourcePreparationAdapter, WorkspaceArtifactPreparationService,
        )
        from storage.knowledge_extraction_store import KnowledgeExtractionStore

        extraction = KnowledgeExtractionStore(self._source_store._db_path)
        try:
            preparation = WorkspaceArtifactPreparationService(
                artifact_service=self._notes, design_adapter=KnowledgeDesignSourcePreparationAdapter(
                    artifact_service=self._notes, knowledge_store=self._source_store, extraction_store=extraction,
                ),
            )
            yield preparation
        finally:
            extraction._conn.close()

    def tutor_passages(self, request, *, project_ref, command):
        from services.tutor_source_service import TutorSourceService

        self.get(request, project_ref=project_ref)
        with self._tutor_preparation() as preparation:
            return TutorSourceService(self._source_store).passages(
                request, preparation_service=preparation, artifact_pin=command.artifact,
                preparation_pin=command.preparation, offset=command.offset)

    def apply_tutor_plan(self, request, *, project_ref, command):
        from services.tutor_plan_service import TutorPlanService
        from services.tutor_source_service import TutorSourceService
        from storage.tutor_plan_store import TutorPlanStore

        with self._tutor_preparation() as preparation:
            service = TutorPlanService(projects=self, plans=TutorPlanStore(self._store),
                                       sources=TutorSourceService(self._source_store), preparation=preparation)
            return service.apply(request, project_ref=project_ref, command=command)

    def project_tutor_plans(self, project):
        from storage.tutor_plan_store import TutorPlanStore

        return TutorPlanStore(self._store).project_plans(
            organization_id=project.organization_id, workspace_id=project.workspace_id,
            learner_id=project.owner_actor_id, project_ref=project.project_ref)

    def tutor_progress(self, request, *, project_ref, plan_ref):
        from services.tutor_progress_service import TutorProgressService
        from services.tutor_source_service import TutorSourceService
        from storage.tutor_plan_store import TutorPlanStore

        return TutorProgressService(
            projects=self, plans=TutorPlanStore(self._store), sources=TutorSourceService(self._source_store),
        ).read(request, project_ref=project_ref, plan_ref=plan_ref)

    def continue_project(self, request, *, project_ref: str):
        scope = self._scope(request)
        session_ref = self._session_ref(_context(request))
        project = self._active_project(scope, project_ref)
        pin = self._pointer(scope, project_ref)
        head = None if pin is None else self.replay(request, project_ref=project_ref, head_pin=pin)[0]
        task = {"task_ref": f"{project_ref}:{session_ref}"}
        if head is not None:
            task["task_goal"] = head.goal
        context = self._verify_graph(request, scope, project.graph, **task)
        return project, head, context, session_ref

    def replay(
        self, request, *, project_ref: str, head_pin: ArtifactPinV1,
    ) -> tuple[ProjectSemanticHead, DecisionRecord]:
        scope = self._scope(request)
        project = self._active_project(scope, project_ref)
        head = self._head(project, head_pin)
        self._note(request, scope, head.note)
        graph, admission = self._verify_graph(request, scope, head.graph, current=False)
        if (head.admission, head.ontology, head.evidence) != (admission.pin(), graph.ontology, graph.evidence):
            raise ValueError("PROJECT_HEAD_INTEGRITY")
        decision = self._store.get(
            organization_id=scope[0], workspace_id=scope[1],
            artifact_ref=head.decision.artifact_ref, contract_type=DecisionRecord,
        )
        fields = head.model_dump(include={"goal", "question", "claim", "rationale"})
        if decision is None or decision.pin() != head.decision or decision != self._decision(
            fields, graph, head.note, scope, head.recorded_at,
        ):
            raise ValueError("PROJECT_DECISION_INTEGRITY")
        return head, decision

    def replay_case_work(self, request, *, project_ref: str, head_pin: ArtifactPinV1,
                         work_id: str | None = None):
        """Read a native DEVELOPMENT Project association, not an execution grant."""
        from contracts.project_case_work_binding import (
            MAX_CASE_CHAIN, bind_replayed_project_case, case_work_observation,
        )

        # PostgreSQL's row-locking Work Identity selector cannot run in the
        # Project read-only transaction. Close that scope before entering the
        # separate Work owner, and re-enter it for the final replay check.
        from storage.hosted_postgres import enabled as hosted_postgres_enabled

        project_reads = nullcontext
        if work_id is not None and hosted_postgres_enabled():
            from agents.auth_db_postgres import read_scope

            project_reads = read_scope
        with project_reads():
            ctx = _context(request)
            scope = self._scope(request)
            self._session_ref(ctx)
            if (ctx.organization_id, ctx.workspace_id, ctx.user_id) != scope:
                raise PermissionError("PROJECT_UNAVAILABLE")
            # Admit the selected Project/head through its real owner before any Work lookup.
            selected, decision = self.replay(request, project_ref=project_ref, head_pin=head_pin)
            current_pin = self._pointer(scope, project_ref)
            cursor, history = current_pin, []
            while cursor is not None:
                if len(history) >= MAX_CASE_CHAIN:
                    raise ValueError("PROJECT_CASE_CHAIN_BOUNDS")
                if cursor == head_pin:
                    head, authored = selected, decision
                else:
                    head, authored = self.replay(request, project_ref=project_ref, head_pin=cursor)
                sources = tuple(self._exact_graph_input(scope, pin, Evidence) for pin in head.evidence)
                history.append((head, authored, sources))
                cursor = head.parent
            binding = bind_replayed_project_case(
                tuple(reversed(history)), scope=scope, project_ref=project_ref,
                selected_head=head_pin, current_head=current_pin,
            )
            payload = {
                "head": selected, "decision": decision, "case_work_binding": binding,
                "current_head": current_pin, "source_authority": "HISTORICAL_OWNER_REPLAY",
                "case_scope": "DEVELOPMENT_PROJECT_ONLY",
            }
        if work_id is not None:
            # Separate incumbent Work authorization and store binding. Project
            # membership or a caller declaration never grants Work access.
            from agents.task_api import validate_task_context
            from agents.task_process_boundary import scoped_runtime_credentials_protected
            from agents.corework_execution import scheduler_storage, workspace_execution_storage
            from services.core_work_service import CoreWorkService

            protected = scoped_runtime_credentials_protected()
            validate_task_context(ctx, hosted=protected)
            try:
                storage = (scheduler_storage(ctx, workspace=True) if protected
                           else workspace_execution_storage(ctx))
                with storage:
                    retained = CoreWorkService().read_bound_work(ctx, work_id, verify_case_request=True)
                payload["work_observation"] = case_work_observation(
                    retained, binding=binding, work_id=work_id, selected_recorded_at=selected.recorded_at,
                    observed_at=datetime.now(timezone.utc),
                )
            except (KeyError, PermissionError, ValueError, RuntimeError) as error:
                raise PermissionError("PROJECT_CASE_WORK_UNAVAILABLE") from error
        with project_reads():
            if self._scope(request) != scope or self._pointer(scope, project_ref) != current_pin:
                raise ValueError("PROJECT_CASE_REPLAY_CHANGED")
            payload["current_head_observed_at"] = datetime.now(timezone.utc)
        # The Work observation, if requested, has its own independently captured
        # timestamp. No atomic multi-owner/current-source-authority claim.
        return payload
