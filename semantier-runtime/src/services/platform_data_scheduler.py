"""Governed Admin adapter for the existing CoreWork recurring scheduler and worker."""
from __future__ import annotations

from contextlib import contextmanager
import logging
import threading
from uuid import uuid4

from agents import job_store
from agents.corework_execution import scheduler_storage, worker_storage_context
from contracts.platform_data_pipeline import validate_work
from services.core_work_service import lock
from services.platform_data_pipeline import PlatformDataPipelines, _scope, _operator, configured_platform_principal
from storage import hosted_postgres as hosted

log = logging.getLogger(__name__)


def submit(executor, pipelines, context, work_id, *, schedule, resolve_context):
    """One model-free occurrence under the existing Work claim and worker registry."""
    core = executor.core
    row = core._load(context, work_id)
    work = validate_work(row["input"])
    series_id = schedule["series_id"]
    key = executor._key(context, work_id)
    with executor.lock:
        running = executor.running.get(key)
        if running is not None and running[1].is_alive():
            return core.get(context, work_id)
    current = resolve_context()

    def authorize(expected_work, expected_series):
        pipelines.require_schedule_binding(current, expected_series, expected_work, active=True)

    run_id = "public-ingestion-" + uuid4().hex
    reserved = core.reserve_platform_occurrence(current, work_id, run_id=run_id,
                                                schedule_version=schedule["version"], authorize=authorize)
    if reserved is None:
        return core.get(current, work_id)
    claim, attempt = reserved
    cancelled = threading.Event()

    def validate_locked():
        if cancelled.is_set():
            raise PermissionError("platform occurrence cancelled")
        ctx = resolve_context()
        if executor._key(ctx, work_id) != key:
            raise PermissionError("platform occurrence identity changed")
        # The EOS transaction checks the grant directly. Never reopen EOS here.
        actual = core.validate_execution(ctx, work_id, claim=claim, run_id=run_id)
        if actual["input"] != work or any(actual["schedule"][k] != schedule[k] for k in (
                "series_id", "scheduled_at", "version", "platform_occurrence_ordinal")):
            raise PermissionError("platform occurrence changed")
        return ctx

    def check_current():
        with lock(current, work_id):
            return validate_locked()

    @contextmanager
    def work_guard():
        # Cancellation records intent under the parent before acting on
        # the child. Keep this order through EOS commit or rollback. Never
        # reacquire either advisory lock from the transaction callback.
        with lock(current, series_id), lock(current, work_id):
            validate_locked()
            yield validate_locked

    def perform():
        committed = False
        try:
            check_current()
            result = pipelines.refresh(work, scheduled_at=schedule["scheduled_at"],
                                       lease_owner=run_id, check_current=check_current, work_guard=work_guard,
                                       work_id=work_id, ordinal=schedule["platform_occurrence_ordinal"],
                                       attempt=attempt)
            if result.get("retryable"):
                raise RuntimeError("platform occurrence retry pending")
            ctx = check_current()
            pipelines.require_schedule_binding(ctx, series_id, work, active=True)
            core.finish_execution(ctx, work_id, claim=claim, run_id=run_id,
                                  result={"pipeline": work["pipeline_id"], "attempt": attempt, **result})
            committed = True
        except Exception as error:
            log.warning("Platform data occurrence did not complete (%s)", type(error).__name__)
        finally:
            if not committed:
                try:
                    job_store.mark_managed_execution_stopped(
                        context=context, work_id=work_id, run_id=run_id, epoch=claim.lease_epoch,
                        process_status="uncertain", reaped=True)
                except Exception:
                    pass  # Retain the original native reservation until safely expired.
            with executor.lock:
                if executor.running.get(key, (None,))[0] is cancelled:
                    executor.running.pop(key, None)

    worker = threading.Thread(target=worker_storage_context().run, args=(perform,), name=run_id, daemon=True)
    try:
        with executor.lock:
            executor.running[key] = (cancelled, worker)
            worker.start()
    except Exception:
        with executor.lock:
            if executor.running.get(key, (None,))[0] is cancelled:
                executor.running.pop(key, None)
        job_store.mark_managed_execution_stopped(context=context, work_id=work_id, run_id=run_id,
                                                 epoch=claim.lease_epoch, process_status="uncertain", reaped=True)
        raise
    return core.get(context, work_id)


class PlatformDataScheduler:
    """Opt-in hosted adapter. No new clock, worker store, or privilege fallback."""

    def __init__(self, pipelines=None):
        from agents.task_process_boundary import scoped_runtime_credentials_protected
        from services.core_work_execution_service import ManagedWorkExecutionService

        if not hosted.enabled() or not scoped_runtime_credentials_protected():
            raise PermissionError("sealed PostgreSQL CoreWork authority required")
        self.pipelines = pipelines or PlatformDataPipelines()
        self.executor = ManagedWorkExecutionService()
        self.cursor = ""
        # Verify the actual reserved platform account and sealed scheduler
        # mapping; no credential or scope is created by this constructor.
        ctx = configured_platform_principal()
        with scheduler_storage(ctx, workspace=True):
            self._owner()

    def _resolve(self, scope):
        ctx = configured_platform_principal()
        if _scope(ctx) != scope:
            raise PermissionError("configured platform owner changed")
        return ctx

    def _owner(self):
        from services.core_scheduled_work_service import CoreScheduledWorkService
        return CoreScheduledWorkService(self.executor, resolve_context=self._resolve,
                                        platform_pipelines=self.pipelines)

    def create(self, ctx, *, title, scheduled_at, adapter_id, source, rights_basis, redistribution, consumers, transform=None):
        ctx = _operator(ctx)
        with scheduler_storage(ctx, workspace=True):
            admitted = self.pipelines.admit(ctx, adapter_id=adapter_id, source=source,
                                            rights_basis=rights_basis, redistribution=redistribution,
                                            consumers=consumers, transform=transform)
            pid = admitted["pipeline_id"]
            work = self.pipelines.make_work(ctx, pid)
            binding = self.pipelines.store.get(pid)["policy"]["source"]
            return self._owner().create(ctx, {"request_id": pid, "title": title, "input": work,
                "scheduled_at": scheduled_at,
                "recurrence": {"interval_seconds": binding["interval_seconds"], "times": None, "timezone": "UTC"}})[0]

    def read(self, ctx, pipeline_id, *, after_ordinal=0, limit=50):
        ctx = _operator(ctx)
        grant = self.pipelines._belongs(pipeline_id, ctx)
        with scheduler_storage(ctx, workspace=True):
            owner = self._owner()
            try:
                schedule = owner.get(ctx, pipeline_id)
                history = owner.platform_history(ctx, pipeline_id, after_ordinal=after_ordinal, limit=limit)
            except KeyError:
                schedule, history = None, []
        return {"grant": grant, "schedule": schedule, "execution_history": history}

    def list(self, ctx, *, after="", limit=50):
        ctx = _operator(ctx)
        return {"items": [self.pipelines._belongs(pid, ctx)
                          for pid in self.pipelines.store.list_ids(after=after, limit=limit)]}

    def action(self, ctx, pipeline_id, data):
        ctx = _operator(ctx)
        grant = self.pipelines._belongs(pipeline_id, ctx)
        if not grant["active"] and data.get("action") != "cancel":
            raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
        with scheduler_storage(ctx, workspace=True):
            return self._owner().action(ctx, pipeline_id, data)

    def revoke(self, ctx, pipeline_id, *, generation):
        # The publication fence commits even when the native timer is currently
        # unavailable. No personal logout modifies this persistent grant.
        ctx = _operator(ctx)
        result = self.pipelines.revoke(ctx, pipeline_id, generation=generation)
        try:
            with scheduler_storage(ctx, workspace=True):
                owner = self._owner()
                try:
                    row = owner.get(ctx, pipeline_id)
                    if row["status"] != "cancelled":
                        row = owner.action(ctx, pipeline_id, {
                            "request_id": "platform-revoke-" + str(generation),
                            "expected_version": row["schedule"]["version"], "action": "cancel",
                        })
                    result["timer_status"] = row["status"]
                except KeyError:
                    result["timer_status"] = "NOT_PRESENT"
        except Exception:
            result["timer_status"] = "PUBLICATION_FENCED_TIMER_UNCONFIRMED"
        return result

    def consumers(self, ctx, pipeline_id, data):
        ctx = _operator(ctx)
        if set(data) - {"transform"} != {"expected_policy_hash", "consumers"}:
            raise ValueError("exact consumer policy update required")
        return self.pipelines.set_consumers(ctx, pipeline_id, **data)

    def tick(self):
        ctx = configured_platform_principal()
        ids = self.pipelines.store.list_ids(after=self.cursor, limit=16)
        self.cursor = ids[-1] if len(ids) == 16 else ""
        with scheduler_storage(ctx, workspace=True):
            owner = self._owner()
            for pid in ids:
                row = self.pipelines.store.get(pid)
                if row["policy"]["owner"] != _scope(ctx) or not row["active"]:
                    continue
                try:
                    owner.tick_registered_series(ctx, pid, validate_work)
                except (PermissionError, KeyError):
                    log.info("Platform pipeline was revoked or unavailable")
                except Exception as error:
                    log.warning("Platform pipeline tick failed (%s)", type(error).__name__)
