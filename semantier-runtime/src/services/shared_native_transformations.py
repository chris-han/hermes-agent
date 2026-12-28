"""Pure post-commit shared-data transformation candidate.

No source retrieval, scheduler, storage, claims, product-grant or legal authority.
The existing platform owner provides admitted immutable pins and rights; it alone
may commit a result after a fresh grant/lease/policy check. This module only
computes a candidate for that owner.
"""
from copy import deepcopy
import re
from typing import Any

from contracts.etl_pipeline import EtlRelationSchema
from eos.artifact_hashing import canonical_json, content_hash
from services.etl_transformations import MAX_ROWS, evaluate, is_typed_definition


EXECUTOR = "native-etl.v1"
ADAPTER = "native-shared-transform.v1"
PAIR_VERSION = "native-keyed-compare.v1"
PIN_FIELDS = {
    "pipeline_id", "generation", "release_id", "revision_digest", "artifact_ref",
    "original_uri", "observed_at", "change_classification",
}
BINDING_FIELDS = {
    "binding_ref", "binding_version", "binding_hash", "recipe_digest",
    "input_schema_digest", "output_schema_digest", "parser_pin", "executor_pin",
    "executor", "adapter_version", "comparison_version", "key_columns",
    "compare_columns", "lookup_pins", "rights_basis", "rights_version", "may_process",
    "derivative_distribution", "allowed_fields",
}
HEX = re.compile(r"^[0-9a-f]{64}$")


class TransformRejected(ValueError):
    """No receipt candidate exists on rejected or incomplete computation."""

    def __init__(self, code: str, issues: list[dict[str, Any]] | None = None):
        super().__init__(code)
        self.code = code
        self.issues = issues or []


def _require(condition, code):
    if not condition:
        raise TransformRejected(code)


def _nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def _hash(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def _pin(pin):
    _require(isinstance(pin, dict) and set(pin) == PIN_FIELDS, "INVALID_SOURCE_PIN")
    _require(type(pin["generation"]) is int and pin["generation"] > 0,
             "INVALID_SOURCE_GENERATION")
    _require(all(_nonempty(pin[k]) for k in PIN_FIELDS - {"generation"}),
             "INVALID_SOURCE_PIN")
    _require(_hash(pin["revision_digest"]), "INVALID_SOURCE_REVISION_DIGEST")
    return deepcopy(pin)


def _binding(binding):
    _require(isinstance(binding, dict) and set(binding) == BINDING_FIELDS,
             "INVALID_TRANSFORM_BINDING")
    value = deepcopy(binding)
    digest = value.pop("binding_hash")
    _require(_hash(digest) and digest == content_hash(value),
             "TRANSFORM_BINDING_HASH_MISMATCH")
    _require(value["may_process"] is True, "TRANSFORM_PROCESSING_NOT_PERMITTED")
    _require(value["executor"] == EXECUTOR and value["adapter_version"] == ADAPTER
             and value["comparison_version"] == PAIR_VERSION, "ENGINE_BINDING_MISMATCH")
    for field in ("binding_ref", "binding_version", "parser_pin", "executor_pin",
                  "rights_basis", "rights_version"):
        _require(_nonempty(value[field]), "INVALID_TRANSFORM_BINDING")
    for field in ("recipe_digest", "input_schema_digest", "output_schema_digest"):
        _require(_hash(value[field]), "INVALID_TRANSFORM_BINDING_DIGEST")
    for field in ("key_columns", "compare_columns", "allowed_fields"):
        cols = value[field]
        _require(isinstance(cols, list) and all(_nonempty(x) and not x.startswith("__") for x in cols)
                 and len(set(cols)) == len(cols), "INVALID_TRANSFORM_COLUMNS")
    _require(bool(value["key_columns"]) and bool(value["compare_columns"])
             and not set(value["key_columns"]) & set(value["compare_columns"]),
             "INVALID_COMPARISON_COLUMNS")
    _require(isinstance(value["lookup_pins"], dict) and all(_nonempty(name) and isinstance(pin, dict) and set(pin) == {"artifact_ref", "revision_digest"} and _nonempty(pin["artifact_ref"]) and _hash(pin["revision_digest"]) for name, pin in value["lookup_pins"].items()), "INVALID_LOOKUP_PIN_BINDING")
    distribution = value["derivative_distribution"]
    _require(distribution in ("none", "metadata_only", "structured_fields")
             and ((distribution == "structured_fields") == bool(value["allowed_fields"])),
             "INVALID_DERIVATIVE_DISTRIBUTION")
    return {**value, "binding_hash": digest}


def _schema(value):
    out = EtlRelationSchema.model_validate(value).model_dump()
    _require(out["known"], "UNKNOWN_INPUT_SCHEMA")
    return out


def _inputs(inputs, pin, source_name):
    """Validate staged source boundaries, not the underlying acquisition or rights.

    The owner supplies pinned public input rows, including existing native
    __sources coordinates. Bind each source coordinate to its declared artifact
    rather than accepting a private or arbitrary locator. Business value/
    cardinality assertions are still executed by the native typed ETL recipe.
    """
    _require(isinstance(inputs, dict) and source_name in inputs, "SOURCE_INPUT_MISSING")
    schemas, staged, hashes, pins = {}, {}, {}, {}
    for name, item in inputs.items():
        _require(_nonempty(name) and isinstance(item, dict)
                 and set(item) == {"artifact_ref", "revision_digest", "schema", "rows"},
                 "INVALID_STAGED_INPUT")
        _require(_nonempty(item["artifact_ref"]) and _hash(item["revision_digest"]),
                 "INVALID_STAGED_INPUT_PIN")
        if name == source_name:
            _require(item["artifact_ref"] == pin["artifact_ref"]
                     and item["revision_digest"] == pin["revision_digest"],
                     "PRIMARY_INPUT_PIN_MISMATCH")
        schema = _schema(item["schema"])
        schemas[name] = schema
        cols = {c["name"] for c in schema["columns"]}
        rows = item["rows"]
        _require(isinstance(rows, list) and len(rows) <= MAX_ROWS,
                 "NATIVE_ETL_ROW_LIMIT")
        clean = []
        for raw in rows:
            _require(isinstance(raw, dict) and set(raw) == cols | {"__sources"},
                     "INPUT_ROW_SCHEMA_MISMATCH")
            row = deepcopy(raw)
            _require(all(v is None or isinstance(v, (str, int)) and not isinstance(v, bool) for k, v in row.items() if k != "__sources"), "NONCANONICAL_STAGED_VALUE")
            coordinates = row["__sources"]
            _require(isinstance(coordinates, list) and len(coordinates) == 1,
                     "INPUT_EVIDENCE_REQUIRED")
            coord = coordinates[0]
            _require(isinstance(coord, dict) and set(coord) <= {"source", "sheet", "row", "locator"}
                     and coord.get("source") == name and _nonempty(coord.get("sheet"))
                     and type(coord.get("row")) is int and coord["row"] > 0
                     and ("locator" not in coord or _nonempty(coord["locator"])),
                     "INVALID_INPUT_EVIDENCE")
            row["__sources"] = [{**coord, "artifact_ref": item["artifact_ref"],
                                 "revision_digest": item["revision_digest"]}]
            clean.append(row)
        clean.sort(key=lambda row: (row["__sources"][0]["sheet"], row["__sources"][0]["row"]))
        _require(len({(row["__sources"][0]["sheet"], row["__sources"][0]["row"]) for row in clean}) == len(clean), "DUPLICATE_INPUT_COORDINATE")
        staged[name] = clean
        pins[name] = {"artifact_ref": item["artifact_ref"],
                      "revision_digest": item["revision_digest"]}
        hashes[name] = content_hash(clean)
    return schemas, staged, hashes, pins


def _seal(candidate):
    return {**candidate, "candidate_hash": content_hash(candidate)}


def _check_receipt(receipt):
    _require(isinstance(receipt, dict) and receipt.get("status") == "computed_candidate",
             "INVALID_TRANSFORM_CANDIDATE")
    core = {k: v for k, v in receipt.items() if k != "candidate_hash"}
    _require(receipt.get("candidate_hash") == content_hash(core),
             "TRANSFORM_CANDIDATE_HASH_MISMATCH")
    return core


def _project_key(row, columns):
    key = [row.get(c) for c in columns]
    _require(all(isinstance(k, (str, int)) and not isinstance(k, bool)
                 and (not isinstance(k, str) or bool(k.strip())) for k in key),
             "INVALID_STABLE_ROW_KEY")
    return canonical_json(key)


def _compare_value(row, columns):
    return canonical_json([row[c] for c in columns])


def project_snapshot(*, source_pin, binding, source_name, inputs, recipe, stage_id):
    """Compute an immutable snapshot candidate from admitted public inputs.

    No external effects. For the same retained source release and binding, a
    byte-for-byte admitted immutable recipe/input basis produces the same hash.
    An owner must bind exact prior receipts on replay, not rebuild a new authority.
    """
    pin, version = _pin(source_pin), _binding(binding)
    _require(content_hash(recipe) == version["recipe_digest"],
             "TRANSFORM_RECIPE_DIGEST_MISMATCH")
    _require(is_typed_definition(recipe), "TYPED_ETL_RECIPE_REQUIRED")
    schemas, staged, input_hashes, input_pins = _inputs(inputs, pin, source_name)
    _require({name: value for name, value in input_pins.items() if name != source_name} == version["lookup_pins"], "LOOKUP_PIN_BINDING_MISMATCH")
    _require(content_hash(schemas) == version["input_schema_digest"],
             "TRANSFORM_INPUT_SCHEMA_MISMATCH")
    try:
        result = evaluate(recipe, staged, stage_id, mode="run", source_schemas=schemas)
    except (ValueError, KeyError, TypeError) as exc:
        raise TransformRejected("NATIVE_ETL_CONFIGURATION_REJECTED") from exc
    if (result["status"] != "completed" or result["full_check_status"] != "passed"
            or result["executor_version"] != EXECUTOR):
        raise TransformRejected("NATIVE_ETL_REJECTED", result["issues"])
    executed = set(result["executed_nodes"])
    source_usage = {node["config"]["source"] for node in recipe["nodes"] if node["id"] in executed and node["config"]["operation"] == "source"}
    _require(source_usage == set(inputs), "UNUSED_ADMITTED_INPUT")
    # A partially quarantined input is not a proven complete snapshot.
    # Preserve the native issue reasons in rejection rather than generating
    # a false missing row candidate from an incomplete materialization.
    if result["exceptions"]:
        raise TransformRejected("NATIVE_ETL_INCOMPLETE_SNAPSHOT", result["issues"])
    relation = result["relation_schemas"][stage_id]
    _require(relation["known"] and content_hash(relation) == version["output_schema_digest"],
             "TRANSFORM_OUTPUT_SCHEMA_MISMATCH")
    fields = {c["name"] for c in relation["columns"]}
    _require(set(version["key_columns"] + version["compare_columns"] + version["allowed_fields"])
             <= fields, "TRANSFORM_FIELD_NOT_DECLARED")
    rows = {}
    for row in result["full_rows"]:
        _require(set(row) == fields | {"__sources"} and row["__sources"],
                 "NATIVE_OUTPUT_EVIDENCE_REQUIRED")
        key = _project_key(row, version["key_columns"])
        # The native recipe checks its configured unique assertions and joins;
        # this additionally protects the *composite comparison key*, which
        # etl_operation.v2 does not currently express as one typed assertion.
        _require(key not in rows, "DUPLICATE_COMPARISON_KEY")
        rows[key] = deepcopy(row)
    ordered = [{"key": key, "row": rows[key]} for key in sorted(rows)]
    identity = {k: pin[k] for k in ("pipeline_id", "generation", "release_id")}
    identity["transform_binding_hash"] = version["binding_hash"]
    # Hash the normalized semantic fields independently of native evidence
    # order or raw representation. Preserve native lineage in the receipt.
    compare_digest = content_hash([
        [entry["key"], _compare_value(entry["row"], version["compare_columns"])]
        for entry in ordered
    ])
    return _seal({
        "schema_version": "native-shared-snapshot-candidate.v1",
        "status": "computed_candidate",
        "source_pin": pin,
        "binding": version,
        "snapshot_id": content_hash(identity),
        "primary_source_name": source_name,
        "input_pins": input_pins,
        "input_hashes": input_hashes,
        "output_schema": relation,
        "semantic_digest": compare_digest,
        "row_count": len(ordered),
        "rows": ordered,
        "issues": result["issues"],
        "rejected_count": len(result["exceptions"]),
        "exceptions": result["exceptions"],
    })


def compare_snapshots(current, previous=None):
    """Compute an ordered transition, never infer legal deletion or admission."""
    c = _check_receipt(current)
    p = _check_receipt(previous) if previous is not None else None
    _require(c["schema_version"] == "native-shared-snapshot-candidate.v1",
             "WRONG_CANDIDATE_KIND")
    binding = c["binding"]
    if p is not None:
        _require(p["schema_version"] == c["schema_version"]
                 and p["binding"]["binding_hash"] == binding["binding_hash"]
                 and all(p["source_pin"][k] == c["source_pin"][k]
                         for k in ("pipeline_id", "generation")),
                 "COMPARISON_BASIS_MISMATCH")
        _require(p["snapshot_id"] != c["snapshot_id"]
                 or previous["candidate_hash"] == current["candidate_hash"],
                 "SAME_SNAPSHOT_CONFLICT")
    # No predecessor is a truthful baseline only, not evidence of first-ever
    # appearance, addition, deletion or legal effect.
    changes = []
    counts = {"unchanged": 0, "updated": 0, "added_candidate": 0,
              "missing_candidate": 0}
    if p is not None:
        import duckdb  # already in the Runtime's dependency lock

        stores = [{entry["key"]: entry["row"] for entry in snapshot["rows"]}
                  for snapshot in (p, c)]
        _require(len(stores[0]) == p["row_count"] and len(stores[1]) == c["row_count"],
                 "INVALID_SNAPSHOT_ROWS")
        with duckdb.connect(":memory:", config={
            "threads": "1", "memory_limit": "128MB", "enable_external_access": "false",
            "temp_directory": "",
        }) as con:
            for table, rows in zip(("pre", "cur"), stores):
                # Table names are fixed constants; row data is parameterized.
                con.execute(f"CREATE TEMP TABLE {table}(k VARCHAR PRIMARY KEY, v VARCHAR NOT NULL)")
                if rows:
                    con.executemany(f"INSERT INTO {table} VALUES (?, ?)", [
                        (key, _compare_value(row, binding["compare_columns"]))
                        for key, row in rows.items()
                    ])
            diff = con.execute("""
                SELECT coalesce(cur.k, pre.k),
                  CASE WHEN pre.k IS NULL THEN 'added_candidate'
                       WHEN cur.k IS NULL THEN 'missing_candidate'
                       WHEN cur.v IS DISTINCT FROM pre.v THEN 'updated'
                       ELSE 'unchanged' END
                FROM cur FULL OUTER JOIN pre ON cur.k=pre.k ORDER BY 1
            """).fetchall()
        for key, state in diff:
            counts[state] += 1
            changes.append({"key": key, "state": state,
                            "previous_row": stores[0].get(key),
                            "current_row": stores[1].get(key)})
    pair = {"previous_snapshot_id": p["snapshot_id"] if p is not None else None,
            "current_snapshot_id": c["snapshot_id"],
            "comparison_version": PAIR_VERSION}
    return _seal({
        "schema_version": "native-shared-transition-candidate.v1",
        "status": "computed_candidate",
        "transition_id": content_hash(pair),
        **pair,
        "previous_candidate_hash": previous["candidate_hash"] if p is not None else None,
        "current_candidate_hash": current["candidate_hash"],
        "basis": "paired" if p is not None else "baseline_only",
        "counts": counts,
        "changes": changes,
    })

