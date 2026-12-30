"""Pure identity and materialization values shared by the gateway and signup owners."""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

DEVELOPMENT_OWNER_LOGIN = "ecs-development-owner"
T6_MATERIALIZATION_MODES = frozenset({"AUTO", "APPROVAL"})


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _normalize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip()
    return normalized or None


def _normalize_string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str):
            continue
        trimmed = item.strip()
        if not trimmed:
            continue
        normalized.append(trimmed)
    deduped = sorted({item for item in normalized})
    return deduped


def _normalize_confidence_thresholds(value: Any) -> dict[str, float]:
    if not isinstance(value, dict):
        return {}
    normalized: dict[str, float] = {}
    for key, raw in value.items():
        if not isinstance(key, str):
            continue
        threshold_key = key.strip()
        if not threshold_key:
            continue
        try:
            threshold_value = float(raw)
        except (TypeError, ValueError):
            continue
        normalized[threshold_key] = threshold_value
    return dict(sorted(normalized.items(), key=lambda item: item[0]))


def _normalize_escalation_rules(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    normalized: dict[str, Any] = {}
    for key, raw in value.items():
        if not isinstance(key, str):
            continue
        rule_key = key.strip()
        if not rule_key:
            continue
        normalized[rule_key] = raw
    return dict(sorted(normalized.items(), key=lambda item: item[0]))


def _default_t6_materialization_policy() -> dict[str, Any]:
    return {
        "default_mode": "AUTO",
        "auto_allowed_claim_classes": [],
        "approval_required_claim_classes": [],
        "confidence_thresholds": {},
        "escalation_rules": {},
    }


def _materialization_policy_hash(policy: dict[str, Any]) -> str:
    canonical = json.dumps(policy, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _normalize_t6_materialization_policy(
    policy: dict[str, Any] | None,
    *,
    existing_policy: dict[str, Any] | None = None,
    updated_at: str | None = None,
) -> dict[str, Any]:
    updates = policy if isinstance(policy, dict) else {}
    base = dict(existing_policy) if isinstance(existing_policy, dict) else _default_t6_materialization_policy()
    requested_mode = _normalize_optional_text(str(updates.get("default_mode") or ""))
    if requested_mode is not None:
        requested_mode = requested_mode.upper()
    if requested_mode in {"AUTOAPPROVE", "AUTO_APPROVE"}:
        requested_mode = "AUTO"
    default_mode = (
        requested_mode
        if requested_mode in T6_MATERIALIZATION_MODES
        else str(base.get("default_mode") or "AUTO")
    )
    if default_mode not in T6_MATERIALIZATION_MODES:
        default_mode = "AUTO"

    auto_allowed_claim_classes = (
        _normalize_string_list(updates.get("auto_allowed_claim_classes"))
        if "auto_allowed_claim_classes" in updates
        else _normalize_string_list(base.get("auto_allowed_claim_classes"))
    )
    approval_required_claim_classes = (
        _normalize_string_list(updates.get("approval_required_claim_classes"))
        if "approval_required_claim_classes" in updates
        else _normalize_string_list(base.get("approval_required_claim_classes"))
    )
    confidence_thresholds = (
        _normalize_confidence_thresholds(updates.get("confidence_thresholds"))
        if "confidence_thresholds" in updates
        else _normalize_confidence_thresholds(base.get("confidence_thresholds"))
    )
    escalation_rules = (
        _normalize_escalation_rules(updates.get("escalation_rules"))
        if "escalation_rules" in updates
        else _normalize_escalation_rules(base.get("escalation_rules"))
    )

    normalized_without_meta = {
        "default_mode": default_mode,
        "auto_allowed_claim_classes": auto_allowed_claim_classes,
        "approval_required_claim_classes": approval_required_claim_classes,
        "confidence_thresholds": confidence_thresholds,
        "escalation_rules": escalation_rules,
    }
    normalized = dict(normalized_without_meta)
    normalized["policy_version_hash"] = _materialization_policy_hash(normalized_without_meta)
    normalized["updated_at"] = updated_at or _normalize_optional_text(str(base.get("updated_at") or "")) or _now_iso()
    return normalized
