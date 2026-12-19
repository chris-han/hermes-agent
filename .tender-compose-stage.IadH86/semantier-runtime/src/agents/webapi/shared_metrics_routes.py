"""Anonymous, opt-in Hermes shared-metrics ingest for Semantier-owned clients.

This is *not* the diagnostics bundle endpoint and never accepts arbitrary logs.
Only the pinned, strict shared-metrics wire schema is accepted. Sender expects
202 after a durable insert; duplicate packages receive the same 202.
"""
from __future__ import annotations

import asyncio
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
from uuid import UUID
import zlib

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse
from jsonschema import Draft202012Validator, FormatChecker
from psycopg import Error as PostgresError
from psycopg.types.json import Jsonb

from agents.auth_db_postgres import connection
from agents.webapi.deps import enforce_rate_limit

router = APIRouter(tags=["shared-metrics"])

# The Hermes wire schema is data compatibility, not a Hermes runtime dependency.
# Fail closed when a deployment omits the pinned input contract.
_SCHEMA_FILE = (
    Path(__file__).resolve().parents[3]
    / "hermes-agent"
    / "hermes_cli"
    / "observability"
    / "schemas"
    / "hermes.shared_metrics.v4.schema.json"
)
_MAX_WIRE_BYTES = 1024 * 1024
_MAX_JSON_BYTES = 1024 * 1024


@lru_cache(maxsize=1)
def _validator() -> Draft202012Validator:
    override = os.environ.get("SEMANTIER_SHARED_METRICS_SCHEMA_FILE")
    source = Path(override) if override else _SCHEMA_FILE
    try:
        schema = json.loads(source.read_text(encoding="utf-8"))
        if schema.get("$id") != "urn:hermes-agent:schema:shared-metrics:v4":
            raise ValueError("unexpected shared-metrics schema")
        Draft202012Validator.check_schema(schema)
    except (OSError, ValueError) as exc:
        raise RuntimeError("Pinned shared-metrics schema unavailable") from exc
    return Draft202012Validator(schema, format_checker=FormatChecker())


async def _read_payload(request: Request) -> dict:
    length = request.headers.get("content-length")
    if length:
        try:
            if int(length) > _MAX_WIRE_BYTES:
                raise HTTPException(413, "Telemetry package too large")
        except ValueError:
            raise HTTPException(400, "Invalid content length") from None

    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/json":
        raise HTTPException(415, "JSON required")
    encoding = request.headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "gzip", ""):
        raise HTTPException(415, "Unsupported telemetry encoding")

    wire = bytearray()
    async for chunk in request.stream():
        wire.extend(chunk)
        if len(wire) > _MAX_WIRE_BYTES:
            raise HTTPException(413, "Telemetry package too large")

    try:
        if encoding == "gzip":
            dec = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
            decoded = dec.decompress(bytes(wire), _MAX_JSON_BYTES + 1)
            if dec.unconsumed_tail or len(decoded) > _MAX_JSON_BYTES:
                raise HTTPException(413, "Telemetry package too large")
            decoded += dec.flush(_MAX_JSON_BYTES + 1 - len(decoded))
            if len(decoded) > _MAX_JSON_BYTES or not dec.eof or dec.unused_data:
                raise HTTPException(400, "Invalid telemetry gzip")
        else:
            decoded = bytes(wire)
        if len(decoded) > _MAX_JSON_BYTES:
            raise HTTPException(413, "Telemetry package too large")
        payload = json.loads(
            decoded,
            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
    except (ValueError, UnicodeError, zlib.error):
        raise HTTPException(400, "Malformed telemetry package") from None
    if not isinstance(payload, dict):
        raise HTTPException(400, "Telemetry package must be an object")
    return payload


def _save_package(payload: dict, package_id: UUID, digest: str) -> None:
    # One transaction commits data before the sender receives 202. This endpoint
    # has no cross-tenant identity claims: install_id is only a random profile ID.
    with connection() as c:
        with c.transaction():
            inserted = c.execute(
                """INSERT INTO semantier_operations.shared_metric_packages
                   (package_id, payload_hash, schema_version, payload)
                   VALUES (%s,%s,%s,%s)
                   ON CONFLICT (package_id) DO NOTHING
                   RETURNING package_id""",
                (package_id, digest, payload["schema_version"], Jsonb(payload)),
            ).fetchone()
            if inserted is None:
                existing = c.execute(
                    "SELECT payload_hash FROM semantier_operations.shared_metric_packages WHERE package_id=%s",
                    (package_id,),
                ).fetchone()
                if existing is None or existing["payload_hash"] != digest:
                    raise ValueError("Telemetry package id collision")


@router.post("/v1/telemetry")
async def ingest_shared_metrics(request: Request):
    enforce_rate_limit("auth_public", request=request)
    payload = await _read_payload(request)
    try:
        valid = await asyncio.to_thread(_validator)
    except RuntimeError:
        raise HTTPException(503, "Telemetry schema unavailable") from None
    if not valid.is_valid(payload):
        # Never include invalid user-supplied values in responses/logs.
        raise HTTPException(400, "Unsupported telemetry schema")
    try:
        package_id = UUID(payload["package_id"])
    except (TypeError, ValueError, KeyError):
        raise HTTPException(400, "Invalid telemetry package id") from None
    normalized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    try:
        await asyncio.to_thread(_save_package, payload, package_id, digest)
    except ValueError:
        raise HTTPException(400, "Telemetry package id collision") from None
    except PostgresError:
        # Fail retryably; never acknowledge a package that was not persisted.
        raise HTTPException(503, "Telemetry storage unavailable") from None
    return JSONResponse(
        {"accepted": True},
        status_code=202,
        headers={"Cache-Control": "no-store"},
    )
