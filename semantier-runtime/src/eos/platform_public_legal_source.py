"""Legal source adapter. The platform scheduler never parses legal rules."""
from __future__ import annotations

import json
from datetime import datetime
from urllib.parse import urlsplit
from eos.legal_regulatory_monitor import LegalRegulatoryMonitor, RegulatorySourceSelection
from eos.legal_corpus_store import LegalCorpusStore
from eos.artifact_hashing import content_hash
from eos.db import now_iso


_CHECK_STATES = frozenset({
    "UNCHANGED", "CHANGE_DETECTED", "DEGRADED", "SOURCE_UNAVAILABLE",
    "SOURCE_ACCESS_DENIED", "RETRY_PENDING", "FAILED", "UNKNOWN_REVIEW_REQUIRED",
})
_AVAILABILITY = _CHECK_STATES | {
    "UNKNOWN", "HEALTHY", "DUE", "ACQUISITION_BASIS_MISSING", "CONTENT_CHANGE_DETECTED",
    "REPRESENTATION_CHANGED", "SEMANTICALLY_UNCHANGED",
}


def _timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("monitor timestamp must carry an offset")
    return stamp.isoformat().replace("+00:00", "Z")


class PublicLegalSourceAdapter:
    adapter_id = "legal_regulatory_source.v1"

    def __init__(self, store=None, *, official_fetcher=None):
        self.store = store or LegalCorpusStore()
        self.monitor = LegalRegulatoryMonitor(self.store, official_fetcher=official_fetcher)

    def admit(self, scope, config):
        if not isinstance(config, dict) or set(config) != {"source_id", "policy_version_ref"}:
            raise ValueError("EXACT_LEGAL_SOURCE_AND_POLICY_REQUIRED")
        selection = RegulatorySourceSelection(**config)
        current = self.monitor._checked_selection(
            organization_id=scope["organization_id"], workspace_id=None,
            scheduled_at=now_iso(), selection=selection,
        )
        uri = self.store.latest_source_acquisition_uri(source_id=selection.source_id)
        parsed = urlsplit(uri or "")
        policy = current["policy"]
        if not 60 <= policy["interval_seconds"] <= 31536000:
            raise ValueError("PUBLIC_SOURCE_POLICY_INTERVAL_UNSUPPORTED")
        if (parsed.scheme != "https" or parsed.username or parsed.password or parsed.fragment
                or parsed.hostname not in policy["official_domain_allowlist"]
                or parsed.port not in (None, 443)):
            raise PermissionError("PUBLIC_SOURCE_REQUIRES_APPROVED_HTTPS_ORIGIN")
        return config | {"uri": uri, "interval_seconds": policy["interval_seconds"]}

    @staticmethod
    def source_key(binding):
        # Canonical approved publisher URI; product identity is never a source key.
        return binding["uri"]

    def refresh(self, scope, binding, scheduled_at, *, lease_owner):
        selection = RegulatorySourceSelection(binding["source_id"], binding["policy_version_ref"])
        self.monitor._checked_selection(organization_id=scope["organization_id"], workspace_id=None,
                                        scheduled_at=now_iso(), selection=selection)
        if self.store.latest_source_acquisition_uri(source_id=selection.source_id) != binding["uri"]:
            raise PermissionError("PUBLIC_SOURCE_ORIGIN_CHANGED")
        result = self.monitor.execute_tick(
            organization_id=scope["organization_id"], workspace_id=None,
            scheduled_at=scheduled_at, selection=selection, lease_owner=lease_owner,
        )
        items = result["scan_items"]
        if len(items) != 1:
            if result["no_work"]:
                return {"status": "NO_WORK"}
            return {"status": "UNAVAILABLE"}
        item = items[0]
        state = item["result_class"]
        supported = {"SEMANTICALLY_UNCHANGED", "REPRESENTATION_CHANGED", "CONTENT_CHANGE_DETECTED"}
        if state not in supported:
            return {"status": state or "UNAVAILABLE", "scan_ref": item["scan_item_id"],
                    "retryable": item["status"] == "RETRY_PENDING"}
        captured = self.store.scan_item_observation(
            organization_id=scope["organization_id"], source_id=selection.source_id,
            scan_item_id=item["scan_item_id"],
        )
        if not captured or captured["uri"] != binding["uri"]:
            raise PermissionError("PUBLIC_SOURCE_CAPTURE_NOT_BOUND")
        # Content hashes are owned by the native LegalCorpusStore. No source
        # version, legal activation or effectiveness date is invented here.
        return {"status": "OBSERVED", "scan_ref": item["scan_item_id"], "pin": {
            "artifact_ref": captured["artifact_id"], "observed_at": captured["retrieved_at"],
            "revision_digest": captured["content_hash"], "change_classification": state,
            "original_uri": captured["uri"], "mime_type": captured["mime_type"],
        }}

    def source_status(self, scope, binding):
        """Only the current, exact monitor selection may describe source availability."""
        unknown = {"availability_state": "UNKNOWN", "last_check": None}
        try:
            now = now_iso()
            source_id = binding["source_id"]
            self.monitor._checked_selection(
                organization_id=scope["organization_id"], workspace_id=None, scheduled_at=now,
                selection=RegulatorySourceSelection(source_id, binding["policy_version_ref"]))
            if self.store.latest_source_acquisition_uri(source_id=source_id) != binding["uri"]:
                return unknown
            projection = self.store.get_source_status_projection(
                organization_id=scope["organization_id"], source_id=source_id, as_of=now)
            status = projection["source_status"]
            check = status["last_check"]
            if (projection["source_id"] != source_id or not check or check["source_id"] != source_id
                    or check["checked_uri"] != binding["uri"]
                    or json.loads(check["result_json"]).get("policy_version_ref") != binding["policy_version_ref"]
                    or check["status"] not in _CHECK_STATES or status["availability_state"] not in _AVAILABILITY):
                return unknown
            public = {"availability_state": status["availability_state"],
                      "last_check": {"status": check["status"], "checked_at": _timestamp(check["checked_at"])}}
            if status.get("next_due_check"):
                public["monitor_next_due"] = _timestamp(status["next_due_check"])
            return public
        except Exception:
            # Optional monitor state cannot widen the release grant. Missing,
            # malformed or unavailable status leaves the verified release usable.
            return unknown

    def read(self, scope, binding, pin, *, full_text):
        observed = self.store.read_acquired_observation(
            artifact_id=pin["artifact_ref"], organization_id=scope["organization_id"],
            source_id=binding["source_id"],
        )
        if (observed["uri"] != binding["uri"] or observed["uri"] != pin["original_uri"]
                or observed["content_hash"] != pin["revision_digest"]
                or observed["retrieved_at"] != pin["observed_at"]):
            raise PermissionError("PUBLIC_SOURCE_RELEASE_PIN_MISMATCH")
        public = {"original_uri": pin["original_uri"], "artifact_ref": pin["artifact_ref"],
            "revision_digest": pin["revision_digest"], "observed_at": pin["observed_at"],
            "change_classification": pin["change_classification"],
            "authority_status": "OBSERVED_NOT_LEGALLY_ADMITTED",
            "publication_at": None, "effective_from": None, "applicable_from": None}
        if full_text:
            # Narrow original public bytes, no HTTP metadata, private scope or
            # private case graph. Consumer may normalize via existing owners.
            if content_hash({"sha256_bytes": observed["content_hex"]}) != pin["revision_digest"]:
                raise PermissionError("PUBLIC_SOURCE_RELEASE_PIN_MISMATCH")
            public.update(content_hex=observed["content_hex"], mime_type=pin["mime_type"])
        return public
