"""Admin-owned generic public data collections; all domain adapters are explicit server code."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext

from agents.auth_session import background_identity_context
from agents.gateway_identity import get_user_record, get_user_organization_context
from agents.model_platform_admin import PLATFORM_ADMIN_BOOTSTRAP, PLATFORM_ADMIN_USER_ID, is_platform_admin
from eos.artifact_hashing import content_hash
from services import platform_data_transforms as transforms_service
from storage.platform_public_data_store import PlatformPublicDataStore

from contracts.platform_data_pipeline import WORK_KIND, validate_work, _id

_SCOPE = ("user_id", "workspace_id", "workspace_slug", "organization_id")


def _scope(ctx):
    return {key: _id(getattr(ctx, key, None)) for key in _SCOPE}


def _resolved(scope):
    # Public-source authority depends on current identity/membership, not on
    # a consumer's private dataset. Re-entering dataset enrichment while the
    # publication transaction holds the EOS authority-write lock would block.
    ctx = background_identity_context(**scope, include_dataset_context=False)
    if ctx.membership_status != "active" or _scope(ctx) != scope:
        raise PermissionError("PLATFORM_PUBLIC_DATA_CURRENT_MEMBERSHIP_REQUIRED")
    return ctx


def _platform_principal(scope):
    # Only the already-existing reserved platform identity, not personal
    # org_admin nor an operator's own workspace merely marked platform_admin.
    record = get_user_record(PLATFORM_ADMIN_USER_ID)
    if (scope["user_id"] != PLATFORM_ADMIN_USER_ID or not is_platform_admin(record)
            or record.get("platform_admin_bootstrap") != PLATFORM_ADMIN_BOOTSTRAP):
        raise PermissionError("PLATFORM_PUBLIC_DATA_DEDICATED_ADMIN_REQUIRED")
    return _resolved(scope)


def configured_platform_principal():
    record = get_user_record(PLATFORM_ADMIN_USER_ID)
    membership = get_user_organization_context(PLATFORM_ADMIN_USER_ID, include_dataset_context=False)
    if not record or not membership:
        raise PermissionError("PLATFORM_PUBLIC_DATA_DEDICATED_ADMIN_REQUIRED")
    scope = {key: _id(record[key]) for key in ("user_id", "workspace_id", "workspace_slug")}
    scope["organization_id"] = _id(membership.get("organization_id"))
    return _platform_principal(scope)


def _signed(ctx):
    from agents.auth_db import is_session_revoked

    token = getattr(ctx, "session_token_hash", None)
    if not ctx.authenticated or not token or is_session_revoked(token):
        raise PermissionError("PLATFORM_PUBLIC_DATA_SIGNED_SESSION_REQUIRED")


def _operator(ctx):
    _signed(ctx)
    _platform_principal(_scope(ctx))
    # Preserve the signed request's session identity for subsequent management
    # checks. Background service resolution is a different authority lane.
    return ctx


def _consumer(ctx):
    _signed(ctx)
    return _resolved(_scope(ctx))


def _consumer_pairs(consumers, *, allow_empty=False):
    if not isinstance(consumers, list) or not (0 if allow_empty else 1) <= len(consumers) <= 100:
        raise ValueError("EXACT_PUBLIC_SOURCE_CONSUMER_REQUIRED")
    pairs = []
    for item in consumers:
        if not isinstance(item, dict) or set(item) != {"product_id", "organization_id"}:
            raise ValueError("EXACT_PUBLIC_SOURCE_CONSUMER_REQUIRED")
        pairs.append((_id(item["product_id"]), _id(item["organization_id"])))
    if len(set(pairs)) != len(pairs):
        raise ValueError("DUPLICATE_PUBLIC_SOURCE_CONSUMER")
    return [list(pair) for pair in sorted(pairs)]


class PlatformDataPipelines:
    """Registry policy and execution authority separate from source activation.

    The trusted gateway hands in authenticated RequestContext instances.
    Product IDs select explicit catalog grants; the caller cannot grant
    itself a product or organization by declaring an identifier.
    """
    def __init__(self, store=None, adapters=None, transforms=None):
        self.store = store or PlatformPublicDataStore()
        if adapters is None:
            from eos.platform_public_legal_source import PublicLegalSourceAdapter
            native = PublicLegalSourceAdapter()
            adapters = {native.adapter_id: native}
        self.adapters = dict(adapters)
        self.transforms = dict(transforms or {})

    def admit(self, ctx, *, adapter_id, source, rights_basis, redistribution, consumers, transform=None):
        owner = _scope(_operator(ctx))
        if (not isinstance(rights_basis, str) or not rights_basis.strip() or len(rights_basis) > 2048
                or redistribution not in {"metadata_only", "full_text"}
                or not isinstance(consumers, list) or not 1 <= len(consumers) <= 100):
            raise ValueError("EXACT_PUBLIC_SOURCE_AND_REDISTRIBUTION_RIGHTS_REQUIRED")
        adapter = self.adapters[_id(adapter_id)]
        pairs = _consumer_pairs(consumers)
        binding = adapter.admit(owner, source)
        key = content_hash({"adapter_id": adapter_id, "source_key": adapter.source_key(binding)})
        policy = {"owner": owner, "adapter_id": adapter_id, "source": binding,
                  "rights_basis": rights_basis.strip(), "redistribution": redistribution,
                  "consumers": pairs}
        if transform is not None:
            policy["transform"] = transforms_service.select(self.transforms, transform, key, pairs)
        row = self.store.admit(key, policy)
        return {"pipeline_id": row["pipeline_id"], "generation": row["generation"],
                "active": bool(row["active"]), "policy_hash": row["policy_hash"]}

    def _belongs(self, pipeline_id, ctx):
        scope = _scope(_operator(ctx))
        row = self.store.get(_id(pipeline_id))
        if row["policy"]["owner"] != scope:
            raise PermissionError("PLATFORM_PUBLIC_DATA_OWNER_CHANGED")
        return row

    def set_consumers(self, ctx, pipeline_id, *, expected_policy_hash, consumers, transform=...):
        grant = self._belongs(pipeline_id, ctx)
        pairs = _consumer_pairs(consumers, allow_empty=True)
        if transform is ...:
            selected = grant["policy"].get("transform")
            if selected:
                selected = selected | {"consumers": [x for x in selected["consumers"] if x[:2] in pairs]}
        else:
            selected = transforms_service.select(self.transforms, transform, grant["source_key"], pairs)
        row = self.store.set_consumers(pipeline_id, expected_policy_hash, pairs, selected)
        return {"pipeline_id": pipeline_id, "generation": row["generation"],
                "policy_hash": row["policy_hash"], "consumers": pairs}

    def revoke(self, ctx, pipeline_id, *, generation):
        self._belongs(pipeline_id, ctx)
        row = self.store.revoke(pipeline_id, generation)
        return {"pipeline_id": pipeline_id, "active": bool(row["active"]), "generation": row["generation"]}

    def require_schedule_binding(self, ctx, series_id, work, *, active=False):
        work = validate_work(work)
        if series_id != work["pipeline_id"]:
            raise PermissionError("PLATFORM_PUBLIC_DATA_SERIES_NOT_BOUND")
        grant = self.store.get(series_id)
        policy = grant["policy"]
        if _scope(ctx) != policy["owner"]:
            raise PermissionError("PLATFORM_PUBLIC_DATA_OWNER_CHANGED")
        _platform_principal(policy["owner"])
        generation = work["generation"]
        if grant["active"]:
            if grant["generation"] != generation:
                raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_CHANGED")
        elif active or grant["generation"] != generation + 1:
            raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
        return grant

    def live_owner(self, pipeline_id, generation):
        row = self.store.require_live(pipeline_id, generation)
        return _platform_principal(row["policy"]["owner"])

    def make_work(self, ctx, pipeline_id):
        row = self._belongs(pipeline_id, ctx)
        if not row["active"]:
            raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
        return validate_work({"kind": WORK_KIND, "pipeline_id": pipeline_id, "generation": row["generation"]})

    def refresh(self, work, *, scheduled_at, lease_owner, check_current=None,
                work_id=None, ordinal=None, attempt=1, work_guard=None):
        # No permission based on work input alone: persisted grant + current
        # dedicated identity establish the scoped service authority.
        work = validate_work(work)
        pid, generation = work["pipeline_id"], work["generation"]
        row = self.store.require_live(pid, generation)
        policy = row["policy"]
        _platform_principal(policy["owner"])
        from storage import hosted_postgres as hosted
        if hosted.enabled():
            from agents.corework_execution import scheduler_owner
            principal = scheduler_owner()
            expected = {k: policy["owner"][k] for k in ("user_id", "workspace_id", "organization_id")}
            if principal != expected or not callable(work_guard):
                raise PermissionError("PLATFORM_PUBLIC_DATA_SEALED_WORKER_REQUIRED")
        execution = None
        if work_id is not None:
            if (type(ordinal) is not int or ordinal <= 0 or type(attempt) is not int
                    or not 1 <= attempt <= 4 or not callable(check_current)):
                raise ValueError("EXACT_NATIVE_PUBLIC_WORK_REQUIRED")
            execution = dict(occurrence_id=_id(work_id), ordinal=ordinal, scheduled_at=scheduled_at)
        elif policy.get("transform") or hosted.enabled():
            raise PermissionError("NATIVE_PUBLIC_WORK_REQUIRED")

        def validate_current(current_policy, validate_work_claim=check_current):
            _platform_principal(current_policy["owner"])
            if current_policy != policy:
                raise PermissionError("PLATFORM_PUBLIC_DATA_POLICY_CHANGED")
            if validate_work_claim:
                validate_work_claim()

        @contextmanager
        def write_guard():
            with work_guard() if work_guard else nullcontext(check_current) as validate:
                yield lambda current_policy: validate_current(current_policy, validate)

        validate_current(policy)
        obs = self.store.occurrence(pid, generation, work_id) if execution else None
        if obs:
            if any(obs[k] != v for k, v in execution.items()):
                raise ValueError("PUBLIC_OCCURRENCE_CONFLICT")
            release = self.store.release(pid, generation, obs["release_id"])
            scan_ref = obs["scan_ref"]
        else:
            if attempt > 3:
                return {"status": "FAILED_RETRY_EXHAUSTED"}
            validate_current(self.store.require_live(pid, generation)["policy"])
            adapter = self.adapters[policy["adapter_id"]]
            result = adapter.refresh(policy["owner"], policy["source"], scheduled_at, lease_owner=lease_owner)
            if result["status"] != "OBSERVED":
                return result
            pin, scan_ref = result["pin"], result["scan_ref"]
            validate_current(policy)
            with write_guard() as validate:
                release = self.store.publish(pid, generation, pin["revision_digest"], pin,
                                             validate_current=validate, execution=execution, scan_ref=scan_ref)
            if execution:
                obs = self.store.occurrence(pid, generation, work_id)
        outcome = {"status": "OBSERVED", "scan_ref": scan_ref,
                   "release_id": release["release_id"], "revision_digest": release["revision_digest"]}
        if obs:
            outcome.update(occurrence_id=work_id, observed_at=obs["pin"]["observed_at"])
            if obs["transform"]:
                event = transforms_service.reconcile(self, row, obs, release, attempt, validate_current, write_guard)
                outcome.update(derived_status=event["status"], snapshot_id=event["snapshot_id"],
                               retryable=event["status"] == "FAILED_RETRYABLE")
        return outcome

    def read_for_product(self, ctx, *, product_id, pipeline_id, release_id=None, occurrence_id=None):
        consumer = _consumer(ctx)
        row = self.store.get(_id(pipeline_id))
        policy = row["policy"]
        pair = [_id(product_id), consumer.organization_id]
        if not row["active"] or pair not in policy["consumers"]:
            raise PermissionError("PLATFORM_PUBLIC_DATA_CONSUMER_NOT_GRANTED")
        generation = row["generation"]
        obs = None
        if occurrence_id is not None:
            obs = self.store.occurrence(pipeline_id, generation, _id(occurrence_id))
            if not obs or (release_id is not None and release_id != obs["release_id"]):
                raise KeyError("PUBLIC_OCCURRENCE_NOT_FOUND")
            release_id = obs["release_id"]
        elif release_id is None:
            release_id = row["current_release_id"]
            obs = self.store.occurrence(pipeline_id, generation)
            if obs and obs["release_id"] != release_id:
                raise KeyError("PUBLIC_OCCURRENCE_CHANGED")
        release = self.store.release(pipeline_id, generation, release_id)
        adapter = self.adapters[policy["adapter_id"]]
        public = adapter.read(policy["owner"], policy["source"], release["pin"],
                              full_text=policy["redistribution"] == "full_text")
        public["source_status"] = {"availability_state": "UNKNOWN", "last_check": None}
        if row["current_observed_at"] and (obs or self.store.occurrence(pipeline_id, generation)):
            public.update(current_observed_at=row["current_observed_at"], current_release_id=row["current_release_id"])
            status = getattr(adapter, "source_status", None)
            if status:
                public["source_status"] = status(policy["owner"], policy["source"])
        if obs:
            if obs["pin"]["revision_digest"] != release["revision_digest"]:
                raise PermissionError("PUBLIC_OCCURRENCE_PIN_MISMATCH")
            adapter.read(policy["owner"], policy["source"], obs["pin"], full_text=False)
            public.update(occurrence_id=obs["occurrence_id"], previous_occurrence_id=obs["previous_id"],
                          occurrence_observed_at=obs["pin"]["observed_at"],
                          occurrence_artifact_ref=obs["pin"]["artifact_ref"])
            derived = transforms_service.project(self, row, obs, release, pair)
            if derived:
                public["derived"] = derived
        # No stale tenant/rights projection after a long read.
        _consumer(ctx)
        current = self.store.require_live(pipeline_id, generation)
        if current["policy_hash"] != row["policy_hash"] or pair not in current["policy"]["consumers"]:
            raise PermissionError("PLATFORM_PUBLIC_DATA_CONSUMER_NOT_GRANTED")
        if "current_release_id" in public and (current["current_release_id"] != row["current_release_id"]
                or current["current_observed_at"] != row["current_observed_at"]):
            raise KeyError("PUBLIC_OCCURRENCE_CHANGED")
        return {**public, "pipeline_id": pipeline_id, "release_id": release["release_id"],
                "published_at": release["published_at"], "redistribution": policy["redistribution"]}
