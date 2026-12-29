"""Dataset plugin registry for industry simulator fixtures."""

from __future__ import annotations

import json
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any

DEFAULT_DATASET_ID = "construction_3_year"
_REGISTRY_ROOT = Path(__file__).resolve().parent


def _dataset_dirs() -> tuple[Path, ...]:
    return tuple(
        sorted(
            (
                path
                for path in _REGISTRY_ROOT.iterdir()
                if path.is_dir()
                and not path.name.startswith("__")
                and (path / "plugin.py").exists()
                and (path / "dataset_manifest.json").exists()
            ),
            key=lambda path: (path.name != DEFAULT_DATASET_ID, path.name),
        )
    )


def _dataset_dir(dataset_id: str) -> Path:
    path = _REGISTRY_ROOT / dataset_id
    if not path.is_dir():
        raise KeyError(f"unknown industry simulator dataset: {dataset_id}")
    return path


def repo_root() -> Path:
    return _REGISTRY_ROOT.parents[1]


def list_dataset_ids() -> tuple[str, ...]:
    return tuple(path.name for path in _dataset_dirs())


def load_dataset_manifest(dataset_id: str = DEFAULT_DATASET_ID) -> dict[str, Any]:
    manifest_path = _dataset_dir(dataset_id) / "dataset_manifest.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if str(payload.get("dataset_id") or "").strip() != dataset_id:
        raise ValueError(f"dataset manifest mismatch for {dataset_id}: {manifest_path}")
    return payload


def load_dataset_plugin(dataset_id: str = DEFAULT_DATASET_ID) -> ModuleType:
    _dataset_dir(dataset_id)
    return import_module(f"bootstrap.industry_simulator.{dataset_id}.plugin")


def resolve_dataset_knowledge_dir(dataset_id: str = DEFAULT_DATASET_ID) -> Path | None:
    manifest = load_dataset_manifest(dataset_id)
    raw_path = manifest.get("knowledge_dir")
    if not raw_path:
        return None
    return _dataset_dir(dataset_id) / str(raw_path)


def resolve_dataset_sim_json_path(dataset_id: str = DEFAULT_DATASET_ID) -> Path | None:
    manifest = load_dataset_manifest(dataset_id)
    raw_path = manifest.get("sim_json_path")
    if not raw_path:
        return None
    return _dataset_dir(dataset_id) / str(raw_path)


def resolve_dataset_overlay_seed_path(dataset_id: str) -> Path | None:
    manifest = load_dataset_manifest(dataset_id)
    raw_path = manifest.get("overlay_seed_path")
    if not raw_path:
        return None
    return _dataset_dir(dataset_id) / str(raw_path)


def list_seeded_organization_profiles() -> tuple[dict[str, Any], ...]:
    profiles: list[dict[str, Any]] = []
    for dataset_id in list_dataset_ids():
        manifest = load_dataset_manifest(dataset_id)
        for profile in manifest.get("organization_profiles", []):
            if isinstance(profile, dict):
                payload = dict(profile)
                payload.setdefault("dataset_id", dataset_id)
                profiles.append(payload)
    return tuple(profiles)


def get_seeded_organization_profile(organization_id: str) -> dict[str, Any] | None:
    target = str(organization_id or "").strip()
    if not target:
        return None
    for profile in list_seeded_organization_profiles():
        if str(profile.get("organization_id") or "").strip() == target:
            return dict(profile)
        legacy_ids = profile.get("legacy_organization_ids") or ()
        if any(str(item).strip() == target for item in legacy_ids):
            return dict(profile)
    return None


def get_primary_organization_profile(dataset_id: str = DEFAULT_DATASET_ID) -> dict[str, Any] | None:
    manifest = load_dataset_manifest(dataset_id)
    profiles = manifest.get("organization_profiles") or []
    if not profiles:
        return None
    primary = profiles[0]
    return dict(primary) if isinstance(primary, dict) else None


def get_default_sample_organization_profile() -> dict[str, Any] | None:
    for profile in list_seeded_organization_profiles():
        if bool(profile.get("default_sample")):
            return dict(profile)
    for profile in list_seeded_organization_profiles():
        if str(profile.get("dataset_type") or "").strip().upper() == "DEFAULT_REALISTIC_SAMPLE":
            return dict(profile)
    return None


def resolve_dataset_output_dir(dataset_id: str = DEFAULT_DATASET_ID) -> Path | None:
    profile = get_primary_organization_profile(dataset_id)
    if not isinstance(profile, dict):
        return None
    raw_path = profile.get("output_dir")
    if not raw_path:
        return None
    return repo_root() / str(raw_path)
