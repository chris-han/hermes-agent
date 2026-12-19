"""Restricted deterministic China-law work on the existing Cloud task owner."""
from contextlib import ExitStack
from datetime import datetime
import os
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

from services.china_law_catalog import CATALOGS, HISTORICAL_ORIGINALS

KIND = "china_law_etl.v1"
CATALOG_KIND = "china_law_catalog_etl.v1"
OFFICIAL_HOSTS = ("www.samr.gov.cn", "www.npc.gov.cn", "www.gov.cn")


def validate_input(work):
    if isinstance(work, dict) and work.get("kind") == CATALOG_KIND:
        if set(work) - {"kind", "session_ref", "catalog_keys", "historical"} or not {"session_ref", "catalog_keys"} <= work.keys():
            raise ValueError("invalid China law catalog input")
        session, keys = work["session_ref"], work["catalog_keys"]
        if (not isinstance(session, str) or not session.strip() or len(session) > 256
                or not isinstance(keys, list) or not keys
                or any(not isinstance(key, str) or key not in CATALOGS for key in keys)
                or len(keys) != len(set(keys))):
            raise ValueError("China law catalog requires a governed session and known catalog keys")
        if "historical" in work:
            from contracts.ontology_building import ArtifactPinV1
            pins = work["historical"]
            if (not isinstance(pins, dict) or set(pins) != HISTORICAL_ORIGINALS.keys()
                    or any(ArtifactPinV1.model_validate(pin).artifact_kind != "workspace_artifact"
                           for pin in pins.values())):
                raise ValueError("historical catalog requires retained original pins")
        return work
    if not isinstance(work, dict) or set(work) != {
        "kind", "session_ref", "provision_path", "official_url"
    } or work.get("kind") != KIND:
        raise ValueError("invalid China law ETL input")
    session = work["session_ref"]
    path = work["provision_path"]
    url = work["official_url"]
    if not isinstance(session, str) or not session.strip() or len(session) > 256:
        raise ValueError("China law ETL requires a governed session")
    if (not isinstance(path, str) or not path.startswith("china/national/acts/")
            or not path.endswith(".md") or ".." in path.split("/") or len(path) > 1024):
        raise ValueError("China law ETL requires one China provision path")
    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("invalid official source URL")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in OFFICIAL_HOSTS
            or parsed.username or parsed.password or parsed.port not in (None, 443)):
        raise ValueError("official source must use a configured public legal publisher")
    return work


def _work_storage(context):
    from agents.corework_execution import scheduler_storage, workspace_execution_storage
    from agents.task_process_boundary import scoped_runtime_credentials_protected

    if scoped_runtime_credentials_protected():
        return scheduler_storage(context, workspace=True)
    return workspace_execution_storage(context)


class CloudChinaLawSchedule:
    """One operator-selected series in the existing Workspace Core Work store."""

    def __init__(self, binding):
        fields = {"user_id", "organization_id", "workspace_id", "workspace_slug", "work_id"}
        if (not isinstance(binding, dict) or not fields <= binding.keys()
                or set(binding) - fields - {"live_catalog_input"}
                or any(not isinstance(binding[field], str) or not binding[field] for field in fields)):
            raise ValueError("invalid China law schedule binding")
        from services.core_work_service import _ID
        from services.core_work_execution_service import ManagedWorkExecutionService

        self.work_id = binding["work_id"]
        if not _ID.fullmatch(self.work_id):
            raise ValueError("invalid China law series identity")
        self.scope = {key: binding[key] for key in fields - {"work_id"}}
        self.live_catalog_input = binding.get("live_catalog_input")
        if "live_catalog_input" in binding:
            work = validate_input(self.live_catalog_input)
            if set(work) != {"kind", "session_ref", "catalog_keys"} or work["kind"] != CATALOG_KIND:
                raise ValueError("protected China law requires exact live catalog input")
        self.executor = ManagedWorkExecutionService()

    def current_context(self, scope):
        from agents.auth_session import background_identity_context

        if scope != self.scope:
            raise PermissionError("China law schedule scope changed")
        ctx = background_identity_context(**scope)
        if ctx.membership_status != "active":
            raise PermissionError("current China law Workspace required")
        return ctx

    def _allows_protected_catalog(self, ctx, series, work):
        return (
            os.environ.get("SEMANTIER_ENVIRONMENT") == "development"
            and self.live_catalog_input is not None
            and series == self.work_id
            and work == self.live_catalog_input
            and all(getattr(ctx, key, None) == value for key, value in self.scope.items())
        )

    def _owner(self):
        from services.core_scheduled_work_service import CoreScheduledWorkService

        return CoreScheduledWorkService(
            self.executor, resolve_context=self.current_context,
            allows_protected_catalog=self._allows_protected_catalog,
        )

    def request(self, ctx, work_id, method, payload=None):
        if not ctx.authenticated or any(getattr(ctx, key) != value for key, value in self.scope.items()):
            raise PermissionError("current China law schedule owner required")
        if work_id != self.work_id:
            raise KeyError(work_id)
        with _work_storage(ctx):
            owner = self._owner()
            if method == "create":
                if not isinstance(payload, dict) or payload.get("request_id") != work_id or "recurrence" not in payload:
                    raise ValueError("configured recurring series required")
                work = validate_input(payload.get("input"))
                from agents.corework_execution import scheduler_owner

                if scheduler_owner() and not self._allows_protected_catalog(ctx, work_id, work):
                    raise PermissionError("exact configured live catalog required")
                if "historical" in work:
                    from services.teaching_candidate_scope import require_teaching_scope
                    require_teaching_scope(ctx, organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
                from agents.webapi.ontology_workbench_context_routes import (
                    _pin_scheduled_workbench_session, _workbench_owner_context,
                )

                owners = _workbench_owner_context(
                    ctx=ctx, session_locator=work["session_ref"], channel="cloud",
                    authorization_class="WORKSPACE_LOCAL",
                )
                with ExitStack() as stack:
                    stack.callback(owners.source_registry.close)
                    stack.callback(owners.build_store.close)
                    catalog_session = _pin_scheduled_workbench_session(ctx, owners) if scheduler_owner() else None
                    return owner.create(ctx, payload, catalog_session=catalog_session)
            row, _ = owner._series_load(ctx, work_id)
            validate_input(row["input"])
            if method == "action":
                return owner.action(ctx, work_id, payload)
            return owner.get(ctx, work_id)

    def tick(self):
        from services.core_one_shot_timer_service import PREFIX
        from services.core_work_service import lock

        ctx = self.current_context(self.scope)
        with _work_storage(ctx):
            owner = self._owner()
            with lock(ctx, self.work_id):
                try:
                    root, _ = owner._series_load(ctx, self.work_id)
                except KeyError:
                    return
                validate_input(root["input"])
                owner._series_repair(ctx, self.work_id)
                _, series = owner._series_load(ctx, self.work_id)
                if series["phase"] != "SERIES_ACTIVE" or series["paused"]:
                    return
                child = series["current_work_id"]
                row, _, schedule = owner._load(ctx, child)
                if schedule.get("series_id") != self.work_id or row["input"] != root["input"]:
                    raise PermissionError("China law occurrence scope changed")
                if schedule["phase"] == "WAITING":
                    timer_id = schedule["timer_id"]
                    timer, binding = owner._timer_row(timer_id)
                    if binding["scope"] != self.scope or binding["work_id"] != child:
                        raise PermissionError("China law timer scope changed")
                    if timer["provider_ref"] is None:
                        owner.timers.arm(timer_id=timer_id, provider=owner.provider)
                    elif timer["provider_ref"] != PREFIX + timer_id:
                        raise PermissionError("China law timer provider changed")
                    owner.accept_timer(timer_id)
                    row, _, schedule = owner._load(ctx, child)
                if schedule["phase"] == "WOKEN" and not row.get("execution_reservation"):
                    owner._submit_input(ctx, child, schedule)


def submit(executor, context, work_id, *, resolve_context, schedule_version, catalog_session=None):
    """Run one finite, model-free ETL under the existing worker lifecycle."""
    from agents.durable_responsibility import DurableResponsibilityError
    import logging
    import threading
    import traceback
    import uuid
    from agents import job_store
    from agents.corework_execution import worker_storage_context
    from services.core_work_service import lock

    row = executor.core._load(context, work_id)
    work = validate_input(row["input"])
    if not row.get("schedule") or schedule_version is None:
        raise DurableResponsibilityError("China law ETL requires scheduled work")
    owner_scope = executor._key(context, work_id)
    current = resolve_context()
    if executor._key(current, work_id) != owner_scope:
        raise PermissionError("China law ETL execution authority changed")
    run_id = "legal-etl-" + uuid.uuid4().hex
    claim = executor.core.reserve_execution(
        current, work_id, run_id=run_id, schedule_version=schedule_version,
    )
    if claim is None:
        return executor.core.get(current, work_id)
    cancelled = threading.Event()

    def check_current():
        if cancelled.is_set():
            raise PermissionError("China law ETL execution was cancelled")
        current = resolve_context()
        if executor._key(current, work_id) != owner_scope:
            raise PermissionError("China law ETL execution authority changed")
        with lock(current, work_id):
            if cancelled.is_set():
                raise PermissionError("China law ETL execution was cancelled")
            retained = executor.core.validate_execution(current, work_id, claim=claim, run_id=run_id)
            if catalog_session is not None:
                series_id = row["schedule"]["series_id"]
                parent = job_store.get_job(user_id=current.user_id, workspace_id=current.workspace_id, job_id=series_id)
                if (retained["input"] != work or retained["schedule"].get("series_id") != series_id
                        or not parent or parent["input"] != work
                        or parent["schedule"].get("catalog_session") != catalog_session):
                    raise PermissionError("scheduled catalog Workbench binding changed")
        return current

    def scheduled_session(ctx, canonical):
        from agents.sessiondb_dev_selector import require_scheduled_workspace_session

        current = check_current()
        if executor._key(ctx, work_id) != owner_scope or canonical != catalog_session["session_ref"]:
            raise PermissionError("exact scheduled Workbench session required")
        require_scheduled_workspace_session(current, canonical, catalog_session["source_scope"])

    def retain_stopped():
        try:
            job_store.mark_managed_execution_stopped(
                context=context, work_id=work_id, run_id=run_id,
                epoch=claim.lease_epoch, process_status="uncertain", reaped=True,
            )
        except Exception:
            pass  # The durable reservation remains; uncertainty never redispatches.

    def run():
        committed = False
        try:
            current = check_current()
            bounds = {"scheduled_session": scheduled_session} if catalog_session is not None else {}
            result = execute(current, work, request_id=run_id, check_current=check_current, **bounds)
            if not isinstance(result, dict) or result.get("outcome") != "READY":
                raise ValueError("China law source preparation is not ready")
            current = check_current()
            executor.core.finish_execution(
                current, work_id, claim=claim, run_id=run_id, result=result,
            )
            committed = True
        except Exception as exc:
            frame = traceback.extract_tb(exc.__traceback__)[-1]
            logging.getLogger(__name__).warning(
                "China law ETL ended without a committed result (error=%s, function=%s, line=%s)",
                type(exc).__name__, frame.name, frame.lineno,
            )
        finally:
            if not committed:
                retain_stopped()
            with executor.lock:
                if executor.running.get(owner_scope, (None,))[0] is cancelled:
                    executor.running.pop(owner_scope, None)

    thread = threading.Thread(
        target=worker_storage_context().run, args=(run,), name=run_id, daemon=True,
    )
    try:
        with executor.lock:
            executor.running[owner_scope] = (cancelled, thread)
            thread.start()
    except Exception:
        with executor.lock:
            if executor.running.get(owner_scope, (None,))[0] is cancelled:
                executor.running.pop(owner_scope, None)
        retain_stopped()
        raise
    return executor.core.get(context, work_id)

def execute(ctx, work, *, request_id, check_current, scheduled_session=None):
    """Called by the TaskAPI worker; never activate or certify collected material."""
    validate_input(work)
    from agents.webapi.ontology_workbench_context_routes import _workbench_owner_context
    from services.workspace_artifact_service import WorkspaceArtifactService
    from services.workspace_artifact_preparation_service import (
        WorkspaceArtifactPreparationService, KnowledgeDesignSourcePreparationAdapter,
    )
    from storage.knowledge_extraction_store import KnowledgeExtractionStore
    from storage.workbench_projection_cursor_store import WorkbenchProjectionCursorStore
    from services.china_law_etl_service import ChinaLawETLService

    check_current()
    with ExitStack() as stack:
        owners = _workbench_owner_context(
            ctx=ctx, session_locator=work["session_ref"], channel="cloud",
            authorization_class="WORKSPACE_LOCAL", scheduled_session=scheduled_session,
        )
        stack.callback(owners.source_registry.close)
        stack.callback(owners.build_store.close)
        cursors = WorkbenchProjectionCursorStore(
            build_store=owners.build_store, authority_resolver=owners.authority_resolver,
            session_resolver=owners.session_resolver, session_ref=owners.session_ref,
        )
        artifacts = WorkspaceArtifactService(
            build_store=owners.build_store, authority_resolver=owners.authority_resolver,
            cursor_store=cursors, max_bytes=10_000_000,
        )
        extraction = KnowledgeExtractionStore(owners.source_registry._db_path)
        stack.callback(extraction._conn.close)
        preparations = WorkspaceArtifactPreparationService(
            artifact_service=artifacts,
            design_adapter=KnowledgeDesignSourcePreparationAdapter(
                artifact_service=artifacts, knowledge_store=owners.source_registry,
                extraction_store=extraction,
            ),
        )
        catalog_keys = work.get("catalog_keys")
        hosts = [urlsplit(CATALOGS[key].listing_url).hostname for key in catalog_keys] if catalog_keys else list(OFFICIAL_HOSTS)
        service = ChinaLawETLService(
            artifacts=artifacts, preparations=preparations, official_domain_allowlist=hosts,
        )
        if catalog_keys:
            return service.run_catalogs(
                ctx=ctx, catalog_keys=catalog_keys, request_id=request_id,
                check_current=check_current, historical=work.get("historical"),
            )
        return service.run(
            ctx=ctx,
            read_law_arguments={
                "path":work["provision_path"],
                "date":datetime.now(ZoneInfo("Asia/Shanghai")).date().isoformat(),
                "max_chars":20000,
            },
            official_url=work["official_url"], request_id=request_id,
            check_current=check_current,
        )
