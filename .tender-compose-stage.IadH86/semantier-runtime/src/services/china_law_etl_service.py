"""Finite China-law acquisition in Cloud workers, using native source/artifact owners.

run() is synchronous and must not execute on an ASGI/main asyncio event loop.
Acquisition and DESIGN_SOURCE preparation do not approve or activate legal knowledge.
"""

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from uuid import uuid4

from agents.auth_session import RequestContext
from contracts.ontology_building import ArtifactPinV1
from contracts.ontology_workbench_context import (
    PrepareWorkspaceArtifactCommandV1,
    UploadWorkspaceArtifactCommandV1,
)
from eos.legal_source_acquisition import OfficialSourceAcquisitionAdapter
from services.workspace_artifact_preparation_service import WorkspaceArtifactPreparationService
from services.workspace_artifact_service import WorkspaceArtifactService
from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore

GLOBAL_LAW_ENDPOINT = "https://global-law.lexifina.com/mcp"
_MANIFEST_SCHEMA = "china_law_etl_observation.v1"


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _hash(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _artifact_pin(artifact) -> ArtifactPinV1:
    return ArtifactPinV1(
        artifact_kind="workspace_artifact",
        artifact_ref=artifact.artifact_ref,
        artifact_hash=artifact.artifact_hash,
    )


class ChinaLawETLService:
    """Capture one complete provision and an independently selected official HTML source."""

    def __init__(
        self,
        *,
        artifacts: WorkspaceArtifactService,
        preparations: WorkspaceArtifactPreparationService,
        official_domain_allowlist: list[str],
        mcp_timeout_seconds: float = 60,
        max_artifact_bytes: int = 10_000_000,
    ) -> None:
        if not official_domain_allowlist or not all(host.strip() for host in official_domain_allowlist):
            raise ValueError("OFFICIAL_DOMAIN_ALLOWLIST_REQUIRED")
        if not 0 < mcp_timeout_seconds <= 60 or max_artifact_bytes <= 0:
            raise ValueError("INVALID_ETL_LIMIT")
        self._artifacts = artifacts
        self._preparations = preparations
        self._timeout = mcp_timeout_seconds
        self._max_bytes = max_artifact_bytes
        self._official = OfficialSourceAcquisitionAdapter(
            official_domain_allowlist=official_domain_allowlist,
            mime_allowlist=["text/html"],
            max_artifact_bytes=max_artifact_bytes,
            timeout_seconds=20,
        )

    async def _read_law(self, arguments: dict[str, Any]) -> tuple[dict, dict]:
        # MCP 2 uses httpx2. Reuse its transport and session, including normal proxy/TLS settings.
        import httpx2
        from mcp import ClientSession
        from mcp.client.streamable_http import streamable_http_client

        async with asyncio.timeout(self._timeout):
            async with httpx2.AsyncClient(timeout=self._timeout) as client:
                async with streamable_http_client(GLOBAL_LAW_ENDPOINT, http_client=client) as streams:
                    async with ClientSession(
                        streams[0], streams[1],
                        read_timeout_seconds=self._timeout,
                    ) as session:
                        initialized = await session.initialize()
                        result = await session.call_tool("read_law", arguments)
                        return (
                            initialized.model_dump(mode="json", by_alias=True),
                            result.model_dump(mode="json", by_alias=True),
                        )

    @staticmethod
    def _complete_payload(response: dict, arguments: dict) -> dict:
        payload = response.get("structuredContent")
        if response.get("isError") is not False:
            raise ValueError("GLOBAL_LAW_READ_ERROR")
        if response.get("resultType") != "complete" or not isinstance(payload, dict):
            raise ValueError("GLOBAL_LAW_INCOMPLETE_RESPONSE")
        text, part = payload.get("text"), payload.get("text_part")
        if (
            not isinstance(text, str) or not text.strip() or not isinstance(part, dict)
            or part.get("offset") != 0 or part.get("next_offset") is not None
            or part.get("chars") != len(text) or payload.get("truncated") is True
        ):
            raise ValueError("GLOBAL_LAW_TRUNCATED_OR_EMPTY_TEXT")
        if payload.get("path") != arguments["path"] or payload.get("date") != arguments["date"]:
            raise ValueError("GLOBAL_LAW_SOURCE_IDENTITY_MISMATCH")
        return payload

    def _upload(self, *, ctx, name, content, media_type, request_id, check_current):
        check_current()
        projection = self._artifacts.list(ctx=ctx)
        command = UploadWorkspaceArtifactCommandV1(
            schema_version="upload_workspace_artifact_command.v1",
            request_id=request_id, idempotency_key=request_id, ingress="DIRECT",
            expected_collection_revision=projection.collection_revision,
            original_name=name, declared_media_type=media_type,
            byte_length=len(content), byte_hash=_hash(content),
        )
        check_current()
        return self._artifacts.upload(ctx=ctx, command=command, byte_stream=BytesIO(content))

    def _prepare(self, *, ctx, artifact_pin, run_id, check):
        check()
        projection = self._artifacts.list(ctx=ctx)
        candidates = [
            item for item in projection.preparations
            if item.artifact_pin == artifact_pin and item.purpose == "DESIGN_SOURCE"
        ]
        existing = max(candidates, key=lambda item: item.revision) if candidates else None
        reused = existing is not None and existing.outcome == "READY"
        expected_pin = ArtifactPinV1(
            artifact_kind="workspace_artifact_preparation",
            artifact_ref=existing.preparation_ref, artifact_hash=existing.preparation_hash,
        ) if existing else None
        if reused:
            preparation_pin = expected_pin
            outcome = "READY"
        else:
            command = PrepareWorkspaceArtifactCommandV1(
                schema_version="prepare_workspace_artifact_command.v1",
                request_id=run_id + ":prepare", idempotency_key=run_id + ":prepare", ingress="DIRECT",
                artifact_pin=artifact_pin, purpose="DESIGN_SOURCE",
                expected_preparation_pin=expected_pin,
                expected_preparation_revision=existing.revision if existing else None,
            )
            check()
            result = self._preparations.prepare(ctx=ctx, command=command)
            preparation_pin, outcome = result.preparation_pin, result.outcome
        check()
        prepared = None
        if outcome == "READY":
            prepared, _ = self._preparations.resolve_prepared_design_source(
                ctx=ctx, artifact_pin=artifact_pin, preparation_pin=preparation_pin,
            )
        return preparation_pin, outcome, reused, prepared

    def _read_manifest(self, ctx, entry):
        artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=_artifact_pin(entry.artifact))
        blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=artifact.byte_size)
        with blobs.exact_get(
            byte_owner_ref=artifact.byte_owner_ref,
            expected_hash=artifact.content_hash, expected_size=artifact.byte_size,
        ) as stream:
            return json.load(stream)

    def run_catalogs(self, *, ctx, catalog_keys, request_id, check_current, historical=None):
        """Retain each bounded scan in the same signed Workbench artifact collection."""
        from eos.legal_regulatory_monitor import LegalRegulatoryMonitor
        from eos.legal_source_acquisition import OfficialSourceAcquisitionError
        from services.china_law_catalog import CATALOGS, HISTORICAL_CATALOG, discover_catalog

        replay_key = None
        if historical is not None:
            from services.teaching_candidate_scope import require_teaching_scope
            require_teaching_scope(ctx, organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
            replay_key = "historical-tender-" + _hash(_json_bytes(historical))[7:23]
            catalog_keys = [*catalog_keys, replay_key]
        results = []
        for key in catalog_keys:
            is_replay = key == replay_key
            catalog = HISTORICAL_CATALOG if is_replay else CATALOGS[key]
            name = f"china-law-catalog-{key}-observation.json.txt"
            check_current()
            projection = self._artifacts.list(ctx=ctx)
            matching = sorted(
                (entry for entry in projection.artifacts if entry.artifact.original_name == name),
                key=lambda entry: (entry.artifact.created_at, entry.artifact.artifact_ref), reverse=True,
            )
            previous = None
            previous_pin = None
            for entry in matching:
                observed = self._read_manifest(ctx, entry)
                if (observed["catalog_key"], observed["organization_id"], observed["workspace_id"]) != (
                    key, ctx.organization_id, ctx.workspace_id,
                ):
                    raise ValueError("CATALOG_OBSERVATION_SCOPE_MISMATCH")
                if observed["request_id"] == request_id:
                    results.append(dict(observed, observation_pin=_artifact_pin(entry.artifact).model_dump(mode="json")))
                    break
                if previous is None and observed["coverage"] == "COMPLETE":
                    previous = observed
                    previous_pin = _artifact_pin(entry.artifact).model_dump(mode="json")
            else:
                observation = {
                    "schema_version": "china_law_catalog_observation.v1",
                    "organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id,
                    "catalog_key": key, "publisher": catalog.publisher, "listing_url": catalog.listing_url,
                    "scope": catalog.instrument_key, "request_id": request_id, "attempted_at": _now(),
                    "source_mode": "HISTORICAL_REPLAY" if is_replay else "LIVE",
                    "last_complete_at": previous["last_complete_at"] if previous else None,
                    "previous_complete_observation_pin": previous_pin,
                    "latest_complete_original": previous["latest_complete_original"] if previous else None,
                    "coverage": "INCOMPLETE", "unresolved": None,
                }
                try:
                    if not is_replay:
                        self._observe_catalog(
                            ctx=ctx, catalog=catalog, observation=observation, discover=discover_catalog,
                            normalize=LegalRegulatoryMonitor.normalize_observation, check=check_current,
                        )
                    else:
                        self._observe_historical_catalog(
                            ctx=ctx, historical=historical, observation=observation,
                            normalize=LegalRegulatoryMonitor.normalize_observation, check=check_current,
                        )
                except OfficialSourceAcquisitionError as exc:
                    observation["unresolved"] = exc.reason_code
                except HTTPError as exc:
                    observation["unresolved"] = f"HTTP_{exc.code}"
                except (URLError, TimeoutError):
                    observation["unresolved"] = "SOURCE_TRANSPORT_UNAVAILABLE"
                except UnicodeDecodeError:
                    observation["unresolved"] = "LISTING_ENCODING_UNSUPPORTED"
                receipt = self._upload(
                    ctx=ctx, name=name, content=_json_bytes(observation), media_type="text/plain",
                    request_id=f"{request_id}:{key}:observation", check_current=check_current,
                )
                results.append(dict(observation, observation_pin=receipt.artifact_pin.model_dump(mode="json")))
        return {
            "schema_version": "china_law_catalog_result.v1", "outcome": "READY",
            "catalogs": results, "revision_work": [
                self._open_revision_work(ctx, observation, check_current)
                for observation in results if observation.get("change") == "REVIEW_REQUIRED"
            ], "activation_performed": False,
        }

    @staticmethod
    def _open_revision_work(ctx, observation, check_current):
        from services.core_work_service import CoreWorkService

        observed = observation["latest_complete_original"]
        basis = {
            "kind": "china_law_affected_revision.v1",
            "instrument_key": observed["instrument_key"],
            "observation_pin": observation["observation_pin"],
            "previous_complete_observation_pin": observation["previous_complete_observation_pin"],
            "observed_original_pin": observed["artifact_pin"],
            "observed_canonical_source_ir_pin": observed["prepared_original"]["canonical_source_ir_pin"],
            "authority": "REVIEW_REQUIRED",
        }
        if observation.get("source_mode") == "HISTORICAL_REPLAY":
            basis.update(source_mode="HISTORICAL_REPLAY", repeal=observation["repeal"],
                         listing_pin=observation["listing"]["artifact_pin"])
        work_id = "china-law-revision:" + _hash(_json_bytes(basis))[7:]
        check_current()
        row, _ = CoreWorkService().create(ctx, {
            "request_id": work_id, "title": "Review affected Tender knowledge",
            "input": basis,
        })
        return {"work_id": row["id"], "observation_pin": observation["observation_pin"]}

    def _observe_catalog(self, *, ctx, catalog, observation, discover, normalize, check):
        key = observation["catalog_key"]
        request = f'{observation["request_id"]}:{key}'

        def retain(acquired, role):
            digest = _hash(acquired.content)
            receipt = self._upload(
                ctx=ctx, name=f"china-law-catalog-{key}-{role}.html", content=acquired.content,
                media_type="text/html", request_id=f"{request}:{role}:{digest[7:]}", check_current=check,
            )
            return {
                "artifact_pin": receipt.artifact_pin.model_dump(mode="json"), "content_hash": digest,
                "retrieved_at": _now(), "url": acquired.uri, "byte_size": len(acquired.content),
                "http_status": acquired.http_metadata.get("status_code"),
                "redirects": acquired.redirect_metadata,
            }

        listing = self._official.fetch(catalog.listing_url)
        observation["listing"] = retain(listing, "listing")
        discovery = discover(catalog, listing.content.decode("utf-8-sig"))
        if not discovery.complete:
            observation["unresolved"] = discovery.unresolved
            return
        entry, = discovery.entries
        check()
        acquired = self._official.fetch(entry.original_url)
        original = retain(acquired, "original")
        observation["observed_original"] = original
        self._observe_original(ctx=ctx, entry=entry, acquired=acquired, original=original,
                               observation=observation, normalize=normalize, check=check)

    def _observe_historical_catalog(self, *, ctx, historical, observation, normalize, check):
        from eos.legal_source_acquisition import AcquiredSourceArtifact
        from services.china_law_catalog import HISTORICAL_ORIGINALS

        def reopen(role):
            entry, expected_hash = HISTORICAL_ORIGINALS[role]
            pin = ArtifactPinV1.model_validate(historical[role])
            check()
            artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=pin)
            if artifact.content_hash != expected_hash or artifact.media_type != "text/html":
                raise ValueError("HISTORICAL_CATALOG_ORIGINAL_MISMATCH")
            blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=artifact.byte_size)
            with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref,
                                 expected_hash=artifact.content_hash, expected_size=artifact.byte_size) as stream:
                acquired = AcquiredSourceArtifact(entry.original_url, stream.read(), "text/html", {}, [])
            return entry, acquired, {"artifact_pin": pin.model_dump(mode="json"),
                    "content_hash": artifact.content_hash, "byte_size": artifact.byte_size,
                    "url": entry.original_url}

        prior = observation["latest_complete_original"]
        role = "successor" if prior is not None else "baseline"
        entry, acquired, original = reopen(role)
        entries = [original]
        if prior is not None:
            _, repeal, repeal_ref = reopen("repeal")
            repeal_text, _ = normalize({"content_hex": repeal.content.hex(), "mime_type": "text/html", "http_metadata": {}})
            if "工程建设项目招标范围和规模标准规定" not in repeal_text or "同时废止" not in repeal_text:
                observation["unresolved"] = "HISTORICAL_REPEAL_TEXT_UNRESOLVED"
                return
            observation["repeal"] = repeal_ref
            entries.append(repeal_ref)
        snapshot = {"source_mode": "HISTORICAL_REPLAY", "phase": role, "entries": entries}
        receipt = self._upload(
            ctx=ctx, name=f'china-law-catalog-{observation["catalog_key"]}-{role}-listing.json.txt',
            content=_json_bytes(snapshot), media_type="text/plain",
            request_id=f'{observation["request_id"]}:{role}:historical-listing', check_current=check,
        )
        observation["listing"] = {"artifact_pin": receipt.artifact_pin.model_dump(mode="json"), "phase": role}
        observation["observed_original"] = original
        self._observe_original(ctx=ctx, entry=entry, acquired=acquired, original=original,
                               observation=observation, normalize=normalize, check=check)

    def _observe_original(self, *, ctx, entry, acquired, original, observation, normalize, check):
        request = f'{observation["request_id"]}:{observation["catalog_key"]}'
        try:
            normalized, profile = normalize({
                "content_hex": acquired.content.hex(), "mime_type": acquired.mime_type,
                "http_metadata": acquired.http_metadata,
            })
        except ValueError as exc:
            observation["unresolved"] = str(exc)
            return
        original.update(
            instrument_key=entry.instrument_key, publisher_version_key=entry.publisher_version_key,
            normalized_hash=_hash(normalized.encode()), normalization_profile=profile,
        )
        previous = observation["latest_complete_original"]
        if previous is None:
            change = "NEW"
        elif original["content_hash"] == previous["content_hash"]:
            change = "UNCHANGED"
        elif (original["publisher_version_key"], original["normalized_hash"], profile) == (
            previous["publisher_version_key"], previous["normalized_hash"], previous["normalization_profile"],
        ):
            change = "REPRESENTATION_CHANGED"
        else:
            change = "REVIEW_REQUIRED"
        if change in {"UNCHANGED", "REPRESENTATION_CHANGED"}:
            preparation = previous["prepared_original"]
            self._preparations.resolve_prepared_design_source(
                ctx=ctx, artifact_pin=ArtifactPinV1.model_validate(preparation["artifact_pin"]),
                preparation_pin=ArtifactPinV1.model_validate(preparation["preparation_pin"]),
            )
        else:
            artifact_pin = ArtifactPinV1.model_validate(original["artifact_pin"])
            pin, outcome, _, prepared = self._prepare(
                ctx=ctx, artifact_pin=artifact_pin, run_id=request + ":" + original["content_hash"][7:], check=check,
            )
            if outcome != "READY":
                observation["unresolved"] = "ORIGINAL_PREPARATION_NOT_READY"
                return
            preparation = {
                "artifact_pin": original["artifact_pin"], "preparation_pin": pin.model_dump(mode="json"),
                "canonical_source_ir_pin": prepared.canonical_source_ir_pin.model_dump(mode="json"),
                "source_identity_pin": prepared.source_identity_pin.model_dump(mode="json"),
            }
        original["prepared_original"] = preparation
        observation.update(
            coverage="COMPLETE", change=change, last_complete_at=original.get("retrieved_at", _now()),
            latest_complete_original=original,
            impact="UNRESOLVED" if change in {"NEW", "REVIEW_REQUIRED"} else "NO_TEXT_CHANGE",
        )
        if change == "REVIEW_REQUIRED" and observation["source_mode"] == "HISTORICAL_REPLAY":
            observation["transition"] = "CROSS_INSTRUMENT_REPEAL_REVIEW"


    def _previous(self, *, ctx, projection, source_key) -> tuple[dict, ArtifactPinV1] | None:
        name = f"china-law-{source_key}-manifest.json.txt"
        entries = [entry for entry in projection.artifacts if entry.artifact.original_name == name]
        if not entries:
            return None
        entry = max(entries, key=lambda item: (item.artifact.created_at, item.artifact.artifact_ref))
        if entry.access_state != "AVAILABLE":
            raise ValueError("ETL_BASELINE_UNAVAILABLE")
        pin = _artifact_pin(entry.artifact)
        artifact = self._artifacts.resolve(ctx=ctx, artifact_pin=pin)
        blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=artifact.byte_size)
        with blobs.exact_get(
            byte_owner_ref=artifact.byte_owner_ref,
            expected_hash=artifact.content_hash, expected_size=artifact.byte_size,
        ) as stream:
            previous = json.load(stream)
        if previous.get("schema_version") != _MANIFEST_SCHEMA or previous.get("source_key") != source_key:
            raise ValueError("ETL_BASELINE_IDENTITY_MISMATCH")
        original = self._artifacts.resolve(
            ctx=ctx, artifact_pin=ArtifactPinV1.model_validate(previous["official"]["artifact_pin"]),
        )
        if original.content_hash != previous["official"]["content_hash"]:
            raise ValueError("ETL_BASELINE_HASH_MISMATCH")
        return previous, pin

    def run(
        self,
        *,
        ctx: RequestContext,
        read_law_arguments: dict[str, Any],
        official_url: str,
        request_id: str | None = None,
        check_current: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Run in an existing Cloud worker; the caller supplies resolved scope and optional work fence."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("CHINA_LAW_ETL_REQUIRES_SYNC_WORKER")
        arguments = dict(read_law_arguments)
        path = arguments.get("path")
        if not isinstance(path, str) or not path.startswith("china/") or ".." in path.split("/"):
            raise ValueError("CHINA_PROVISION_PATH_REQUIRED")
        date.fromisoformat(arguments["date"])
        if not official_url.startswith("https://"):
            raise ValueError("OFFICIAL_HTTPS_URL_REQUIRED")
        run_id = request_id or "china-law-etl-" + uuid4().hex

        def check():
            if check_current is not None:
                check_current()

        check()
        projection = self._artifacts.list(ctx=ctx)
        # Query date and response page size are observation parameters, not source identities.
        source_key = sha256(_json_bytes({"path": path, "official_url": official_url})).hexdigest()
        previous = self._previous(ctx=ctx, projection=projection, source_key=source_key)

        initialized, response = asyncio.run(self._read_law(arguments))
        mcp_retrieved_at = _now()
        check()
        raw = _json_bytes(response)
        if len(raw) > self._max_bytes:
            raise ValueError("GLOBAL_LAW_RESPONSE_TOO_LARGE")
        # Existing upload accepts text/plain, not application/json; the full JSON is retained.
        mcp_receipt = self._upload(
            ctx=ctx, name=f"china-law-{source_key}-mcp.json.txt", content=raw,
            media_type="text/plain", request_id=run_id + ":mcp", check_current=check,
        )
        payload = self._complete_payload(response, arguments)

        check()
        official = self._official.fetch(official_url)
        official_retrieved_at = _now()
        check()
        official_receipt = self._upload(
            ctx=ctx, name=f"china-law-{source_key}-official.html", content=official.content,
            media_type="text/html", request_id=run_id + ":official", check_current=check,
        )
        official_hash = _hash(official.content)
        prior = previous[0] if previous else None
        change = "NEW" if prior is None else (
            "UNCHANGED" if prior["official"]["content_hash"] == official_hash else "CHANGED"
        )
        limitations = [
            "SINGLE_PROVISION_AND_OFFICIAL_PAGE_ONLY",
            "UPSTREAM_FRESHNESS_AND_COVERAGE_ARE_NOT_CURRENT_LAW_CERTIFICATION",
            "BYTE_COMPARISON_IS_NOT_LEGAL_IMPACT_REVIEW",
        ]
        manifest = {
            "schema_version": _MANIFEST_SCHEMA, "source_key": source_key,
            "organization_id": ctx.organization_id, "workspace_id": ctx.workspace_id,
            "request_id": run_id, "change": change, "comparison_basis": "official_bytes",
            "previous_manifest_pin": previous[1].model_dump(mode="json") if previous else None,
            "previous_official_artifact_pin": prior["official"]["artifact_pin"] if prior else None,
            "mcp": {
                "endpoint": GLOBAL_LAW_ENDPOINT, "tool": "read_law", "arguments": arguments,
                "retrieved_at": mcp_retrieved_at, "initialize": initialized,
                "response_serialization": "CallToolResult.model_dump(mode=json,by_alias=True)",
                "artifact_pin": mcp_receipt.artifact_pin.model_dump(mode="json"),
                "content_hash": _hash(raw),
                "upstream_metadata": {key: value for key, value in payload.items() if key != "text"},
                "provision_text_hash": _hash(payload["text"].encode("utf-8")),
            },
            "official": {
                "requested_url": official_url, "retrieved_url": official.uri,
                "retrieved_at": official_retrieved_at, "mime_type": official.mime_type,
                "artifact_pin": official_receipt.artifact_pin.model_dump(mode="json"),
                "content_hash": official_hash, "http_metadata": official.http_metadata,
                "redirect_metadata": official.redirect_metadata,
            },
            "limitations": limitations, "legal_impact": "NOT_EVALUATED",
            "activation_performed": False,
        }
        preparation_pin, outcome, reused, prepared = self._prepare(
            ctx=ctx, artifact_pin=official_receipt.artifact_pin, run_id=run_id, check=check,
        )
        # Only a resolved preparation can advance the comparison baseline.
        manifest_kind = "manifest" if prepared is not None else "pending-manifest"
        manifest_receipt = self._upload(
            ctx=ctx, name=f"china-law-{source_key}-{manifest_kind}.json.txt",
            content=_json_bytes(manifest), media_type="text/plain",
            request_id=run_id + ":manifest", check_current=check,
        )
        return {
            "schema_version": "china_law_etl_result.v1", "source_key": source_key,
            "outcome": outcome, "change": change, "comparison_basis": "official_bytes",
            "mcp_artifact_pin": mcp_receipt.artifact_pin.model_dump(mode="json"),
            "official_artifact_pin": official_receipt.artifact_pin.model_dump(mode="json"),
            "manifest_artifact_pin": manifest_receipt.artifact_pin.model_dump(mode="json"),
            "previous_manifest_pin": manifest["previous_manifest_pin"],
            "previous_official_artifact_pin": manifest["previous_official_artifact_pin"],
            "preparation_pin": preparation_pin.model_dump(mode="json"),
            "preparation_reused": reused,
            "source_identity_pin": prepared.source_identity_pin.model_dump(mode="json") if prepared else None,
            "canonical_source_ir_pin": prepared.canonical_source_ir_pin.model_dump(mode="json") if prepared else None,
            "upstream_freshness": payload.get("freshness"), "limitations": limitations,
            "legal_impact": "NOT_EVALUATED", "activation_performed": False,
        }
