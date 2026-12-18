"""Native transport only; managed authority and semantic work stay in core."""
import os

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# A source-development gateway starts a clean Python process. Bind the core
# explicitly instead of relying on a launcher's transient PYTHONPATH or copying
# an evaluator into this plugin. This does not establish tenant/legal authority.
def _bind_development_core():
    import importlib.util
    from pathlib import Path
    import re
    import shutil
    import subprocess
    import sys

    value = os.environ.get("SEMANTIER_TENDER_DEV_CORE_ROOT", "")
    expected = os.environ.get("SEMANTIER_TENDER_DEV_CORE_COMMIT", "")
    if not value and not expected:
        from services import deterministic_rule_evaluator
        source = Path(deterministic_rule_evaluator.__file__).resolve().parents[1]
        required = (source / "services/deterministic_rule_evaluator.py", source / "services/ontology_admission_service.py")
        if not all(path.is_file() and path.resolve().is_relative_to(source) for path in required):
            raise RuntimeError("NATIVE_RUNTIME_CORE_SOURCE_REQUIRED")
        for name in ("contracts", "services"):
            spec = importlib.util.find_spec(name)
            if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(source):
                raise RuntimeError("NATIVE_RUNTIME_CORE_NAMESPACE_MISMATCH")
        return dict(root=str(source.parent), runtime="embedded")
    if not value or not re.fullmatch(r"[0-9a-f]{40}", expected):
        raise RuntimeError("NATIVE_DEV_CORE_BINDING_REQUIRED")
    root = Path(value).resolve(strict=True)
    source = root / "src"
    git = shutil.which("git")
    if not git or not (source / "services/tender_native_dev_execution.py").is_file():
        raise RuntimeError("NATIVE_DEV_CORE_SOURCE_REQUIRED")
    observed = subprocess.run([git, "-C", str(root), "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    if observed != expected:
        raise RuntimeError("NATIVE_DEV_CORE_COMMIT_MISMATCH")
    sys.path.insert(0, str(source))
    # Desktop may have initialized the shared plugin namespace before loading
    # this pinned development core. Refresh its search path for core adapters.
    import plugins
    from pkgutil import extend_path

    plugins.__path__ = extend_path(plugins.__path__, plugins.__name__)
    for name in ("contracts", "services"):
        spec = importlib.util.find_spec(name)
        if spec is None or not spec.origin or not Path(spec.origin).resolve().is_relative_to(source):
            raise RuntimeError("NATIVE_DEV_CORE_NAMESPACE_MISMATCH")
    return dict(root=str(root), commit=observed)


_CORE_BINDING = _bind_development_core()

from services.tender_native_dev_session import (
    evaluate_verified_published_tender_pack,
    verify_published_tender_pack,
)

router = APIRouter()
class Command(BaseModel):
    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)


class PublishedPackScope(Command):
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)


class EvaluateAdmittedPack(Command):
    package: dict
    release_pin: dict
    target_evidence_ref: str = Field(min_length=1, max_length=500)
    admission: dict
    scope: PublishedPackScope


class VerifyDownloadedPack(Command):
    package: dict
    release_pin: dict


@router.post('/native-pack-verify')
def verify_downloaded_pack(command: VerifyDownloadedPack):
    release_pin = command.release_pin.model_dump(mode='json')
    try:
        verify_published_tender_pack(command.package, release_pin)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None
    return {'package_hash': command.package['package_hash']}


@router.post('/native-pack-evaluate')
def evaluate_admitted_pack(command: EvaluateAdmittedPack):
    """Compute locally from a previously admitted package without a Cloud session."""
    try:
        verify_published_tender_pack(command.package, command.release_pin)
        return evaluate_verified_published_tender_pack(
            command.package, release_pin=command.release_pin, imported=command.admission,
            target_evidence_ref=command.target_evidence_ref, scope=command.scope.model_dump(),
        )
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from None
    except (KeyError, ValueError) as exc:
        detail = str(exc) if isinstance(exc, ValueError) else 'NATIVE_TENDER_PACK_ADMISSION_FAILED'
        raise HTTPException(409, detail) from None
