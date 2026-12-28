"""Optional server registry and post-commit projection for public source Work."""
from __future__ import annotations

from contracts.platform_data_pipeline import _id
from eos.artifact_hashing import content_hash

_MODES = ("none", "metadata_only", "structured_fields")


def registered(registry, selector, source_key):
    from services.shared_native_transformations import _binding
    from services.etl_transformations import validate_typed_definition

    ref = _id(selector["binding_ref"])
    stage = registry[ref]
    binding = _binding(stage.binding)
    schemas = {stage.source_name: stage.schema}
    if (stage.source_key != source_key or binding["binding_ref"] != ref
            or binding["binding_hash"] != selector["binding_hash"] or binding["lookup_pins"]
            or content_hash(stage.recipe) != binding["recipe_digest"]
            or content_hash(schemas) != binding["input_schema_digest"]
            or content_hash(validate_typed_definition(stage.recipe, schemas)[stage.stage_id])
            != binding["output_schema_digest"]):
        raise ValueError("PUBLIC_TRANSFORM_REGISTRATION_MISMATCH")
    return stage, binding


def select(registry, selector, source_key, pairs):
    if selector is None:
        return None
    if (not isinstance(selector, dict)
            or set(selector) != {"binding_ref", "binding_hash", "may_process", "consumers"}
            or type(selector["may_process"]) is not bool or not isinstance(selector["consumers"], list)):
        raise ValueError("EXACT_PUBLIC_TRANSFORM_REQUIRED")
    _, binding = registered(registry, selector, source_key)
    modes = {}
    for item in selector["consumers"]:
        if not isinstance(item, dict) or set(item) != {"product_id", "organization_id", "distribution"}:
            raise ValueError("EXACT_DERIVATIVE_CONSUMER_REQUIRED")
        pair = (_id(item["product_id"]), _id(item["organization_id"]))
        mode = item["distribution"]
        if (list(pair) not in pairs or pair in modes
                or _MODES.index(mode) > _MODES.index(binding["derivative_distribution"])):
            raise ValueError("DERIVATIVE_CONSUMER_NOT_ELIGIBLE")
        modes[pair] = mode
    return dict(binding=binding, may_process=selector["may_process"],
                consumers=[[*pair, modes[pair]] for pair in sorted(modes)])


def _pin(release):
    return {k: release[k] for k in ("pipeline_id", "generation", "release_id", "revision_digest")} | {
        k: release["pin"][k] for k in ("artifact_ref", "original_uri", "observed_at", "change_classification")}


def _cached(store, release, binding):
    from services.shared_native_transformations import _check_receipt

    snapshot = store.snapshot(release["release_id"], binding["binding_hash"])
    if snapshot:
        core = _check_receipt(snapshot)
        if core["source_pin"] != _pin(release) or core["binding"] != binding:
            raise PermissionError("PUBLIC_SNAPSHOT_PIN_MISMATCH")
    return snapshot


def compute(service, grant, obs, release, check):
    from services.shared_native_transformations import project_snapshot, compare_snapshots

    policy = grant["policy"]
    store = service.store
    stage, binding = registered(service.transforms, policy["transform"]["binding"], grant["source_key"])
    check(store.require_live(obs["pipeline_id"], obs["generation"])["policy"])
    current = _cached(store, release, binding)
    if current is None:
        source = service.adapters[policy["adapter_id"]].read(
            policy["owner"], policy["source"], release["pin"], full_text=True)
        pin = _pin(release)
        if (any(source[k] != pin[k] for k in ("revision_digest", "artifact_ref", "original_uri", "observed_at"))
                or content_hash({"sha256_bytes": source["content_hex"]}) != pin["revision_digest"]):
            raise PermissionError("PUBLIC_TRANSFORM_INPUT_MISMATCH")
        check(store.require_live(obs["pipeline_id"], obs["generation"])["policy"])
        inputs = stage.stage(dict(pin), bytes.fromhex(source["content_hex"]))
        current = project_snapshot(source_pin=pin, binding=binding, source_name=stage.source_name,
                                   inputs=inputs, recipe=stage.recipe, stage_id=stage.stage_id)
    previous = None
    if obs["previous_id"]:
        prior = store.occurrence(obs["pipeline_id"], obs["generation"], obs["previous_id"])
        receipt = store.latest(prior["occurrence_id"])
        if (not receipt or not receipt["snapshot_id"] or prior["transform"]["binding"] != binding):
            return current, None
        prior_release = store.release(obs["pipeline_id"], obs["generation"], prior["release_id"])
        previous = _cached(store, prior_release, binding)
        if not previous or previous["snapshot_id"] != receipt["snapshot_id"]:
            raise PermissionError("PUBLIC_PREDECESSOR_PIN_MISMATCH")
    return current, compare_snapshots(current, previous)


def reconcile(service, grant, obs, release, attempt, check, write_guard):
    store = service.store
    event = store.latest(obs["occurrence_id"])
    if event["status"] not in ("PENDING", "FAILED_RETRYABLE") or event["attempt"] >= attempt:
        return event

    def finish(status, snapshot=None, comparison=None):
        with write_guard() as validate:
            return store.finish_derivation(obs, attempt, status, validate, snapshot, comparison)

    if grant["policy_hash"] != obs["policy_hash"]:
        return finish("WITHHELD")
    if attempt > 3:
        return finish("FAILED_RETRY_EXHAUSTED")
    try:
        snapshot, comparison = compute(service, grant, obs, release, check)
    except Exception:
        # Parser errors may include source text. Only retain a bounded failure
        # state. The same claim/policy fence also applies to failure receipts.
        return finish("FAILED_RETRYABLE")
    registered(service.transforms, obs["transform"]["binding"], grant["source_key"])
    return finish("READY", snapshot, comparison)


def _mode(transform, pair):
    if not transform or not transform["may_process"]:
        return 0
    return next((_MODES.index(mode) for product, org, mode in transform["consumers"]
                 if pair == [product, org]), 0)


def project(service, grant, obs, release, pair):
    current = grant["policy"].get("transform")
    original = obs["transform"]
    level = min(_mode(current, pair), _mode(original, pair))
    if not level or original["binding"] != current["binding"]:
        return None
    try:
        _, binding = registered(service.transforms, current["binding"], grant["source_key"])
    except (KeyError, ValueError):
        return None
    receipt = service.store.latest(obs["occurrence_id"])
    public = {"status": receipt["status"], "distribution": _MODES[level]}
    if receipt["status"] != "READY":
        return public
    snapshot = _cached(service.store, release, binding)
    if not snapshot or snapshot["snapshot_id"] != receipt["snapshot_id"]:
        raise PermissionError("PUBLIC_SNAPSHOT_NOT_BOUND")
    comparison = receipt["comparison"]
    public.update(snapshot_id=snapshot["snapshot_id"], semantic_digest=snapshot["semantic_digest"],
                  row_count=snapshot["row_count"], binding_hash=binding["binding_hash"],
                  basis=comparison["basis"] if comparison else "predecessor_unavailable")
    previous_level = level
    if comparison and obs["previous_id"]:
        prior = service.store.occurrence(obs["pipeline_id"], obs["generation"], obs["previous_id"])
        previous_level = min(level, _mode(prior["transform"], pair))
        if previous_level == 0 or prior["transform"]["binding"] != binding:
            previous_level = 0
            public["basis"] = "predecessor_unavailable"
        else:
            previous = service.store.latest(prior["occurrence_id"])
            if (comparison["basis"] != "paired" or not previous
                    or previous["snapshot_id"] != comparison["previous_snapshot_id"]
                    or snapshot["snapshot_id"] != comparison["current_snapshot_id"]
                    or receipt["previous_id"] != prior["occurrence_id"]):
                raise PermissionError("PUBLIC_TRANSITION_NOT_BOUND")
            public.update(transition_id=comparison["transition_id"],
                          from_release_id=prior["release_id"], to_release_id=release["release_id"])
    if comparison and previous_level:
        public["counts"] = comparison["counts"]
    if level == 2:
        def fields(row):
            return {k: row[k] for k in binding["allowed_fields"]} if row else None

        public["rows"] = [fields(entry["row"]) for entry in snapshot["rows"]]
        if comparison and previous_level == 2:
            public["changes"] = [dict(state=item["state"], previous=fields(item["previous_row"]),
                                      current=fields(item["current_row"])) for item in comparison["changes"]]
    return public
