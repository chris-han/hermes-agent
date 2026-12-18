"""Native transport only; managed authority and semantic work stay in core."""
import atexit
from contextlib import contextmanager
import os
from threading import RLock
from typing import Literal

from fastapi import APIRouter, HTTPException
import httpx
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from hermes_constants import get_hermes_home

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

from contracts.ontology_building import ArtifactPinV1
from contracts.tender_review import TenderDocumentRevisionLinkV1, TenderReviewRecordCommandV1
from contracts.tender_dev_preview import DecisionIntentEntryV1, SaveTenderScenarioComparisonV1, TenderScenarioComparisonV1, WeightedScenarioSelectionV1
from services.tender_native_dev_session import (
    NativeTenderDevSession,
    evaluate_verified_published_tender_pack,
    verify_published_tender_pack,
)

router = APIRouter()
_sessions = {}
_locks = {}
_registry_lock = RLock()


class Command(BaseModel):
    model_config = ConfigDict(extra='forbid', hide_input_in_errors=True)


class Connect(Command):
    login: str = Field(min_length=1,max_length=320)
    password: SecretStr = Field(min_length=1,max_length=4096)


class SelectSession(Command):
    session_ref: str = Field(min_length=1,max_length=500)


class Evaluate(Command):
    weighted_scenario: WeightedScenarioSelectionV1 | None = None
    decision_intent: tuple[DecisionIntentEntryV1, ...] = Field(default=(), max_length=12)
    cursor_ref: str = Field(min_length=1)
    expected_material_context_revision: int = Field(strict=True,ge=0)
    target_artifact_pin: ArtifactPinV1
    preparation_pin: ArtifactPinV1
    model_pin: ArtifactPinV1
    binding_hash: str = Field(pattern=r'^sha256:[0-9a-f]{64}$')
    subject: dict
    observations: dict
    observation_kind: Literal["MANUAL_SOURCE_OBSERVATIONS","COUNTERFACTUAL"]
    observation_note: str = Field(min_length=1,max_length=4000)


class ImportDocx(Command):
    filename: str = Field(min_length=1,max_length=255)
    content_base64: str = Field(min_length=1,max_length=27962028)
    cursor_ref: str = Field(min_length=1)
    expected_material_context_revision: int = Field(strict=True,ge=0)


class Save(Command):
    preview_pin: ArtifactPinV1
    user_note: str = Field(max_length=20000)
    action: Literal["REQUEST_MATERIAL", "LEAVE_UNRESOLVED"] = "LEAVE_UNRESOLVED"
    requested_material: str = Field(default="",max_length=2000)
    expected_head_pin: ArtifactPinV1 | None


class ExecutePublishedPack(Command):
    package: dict
    release_pin: dict
    target_evidence_ref: str = Field(min_length=1, max_length=500)
    document_revision: TenderDocumentRevisionLinkV1 | None = None


class SaveRevisionReport(Command):
    document_revision: TenderDocumentRevisionLinkV1
    legal_verification_status: Literal["UNAVAILABLE_NO_ELIGIBLE_LAW_PACK", "UNSUPPORTED", "NOT_RUN"]
    record_pin: ArtifactPinV1 | None = None


class DownloadPublishedPack(Command):
    release_pin: ArtifactPinV1


class PublishedPackScope(Command):
    organization_id: str = Field(min_length=1)
    workspace_id: str = Field(min_length=1)


class EvaluateAdmittedPack(ExecutePublishedPack):
    admission: dict
    scope: PublishedPackScope


class VerifyDownloadedPack(DownloadPublishedPack):
    package: dict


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


def _profile_key():
    # Canonical plugin-router dependency scopes this per request, including
    # multiplexed secondary profiles. A profile name never supplies tenant identity.
    return str(get_hermes_home().resolve())


@contextmanager
def _session(*, connecting=False):
    key = _profile_key()
    with _registry_lock:
        lock = _locks.setdefault(key,RLock())
    with lock:
        try:
            if connecting:
                runtime_origin = os.environ.get('SEMANTIER_TENDER_RUNTIME_ORIGIN') or os.environ.get('SEMANTIER_TENDER_DEV_RUNTIME_ORIGIN')
                origin = runtime_origin or os.environ.get('SEMANTIER_CLOUD_PUBLIC_ORIGIN')
                if not origin:raise ValueError('NATIVE_DEV_RUNTIME_NOT_CONFIGURED')
                old = _sessions.pop(key,None)
                if old:old.close()
                _sessions[key] = NativeTenderDevSession(origin, via_workspace=not runtime_origin)
            session = _sessions.get(key)
            if session is None:raise PermissionError('NATIVE_DEV_MANAGED_SIGN_IN_REQUIRED')
            yield session
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            try:detail = exc.response.json().get('detail','NATIVE_DEV_RUNTIME_REQUEST_FAILED')
            except ValueError:detail = 'NATIVE_DEV_RUNTIME_REQUEST_FAILED'
            raise HTTPException(code if 400<=code<500 else 502,detail) from None
        except httpx.HTTPError:
            raise HTTPException(502,'NATIVE_DEV_RUNTIME_UNAVAILABLE') from None
        except PermissionError as exc:
            raise HTTPException(403,str(exc)) from None
        except ValueError as exc:
            raise HTTPException(409,str(exc)) from None


@router.post('/connect')
def connect(command: Connect):
    with _session(connecting=True) as session:
        return session.connect(command.login,command.password.get_secret_value())


@router.post('/disconnect')
def disconnect():
    with _session() as session:
        session.close()
        _sessions.pop(_profile_key(),None)
    return {'connected':False}


@router.post('/select')
def select(command: SelectSession):
    with _session() as session:return session.select(command.session_ref)


@router.get('/context')
def context():
    with _session() as session:return session.context()


@router.get('/default-law-pack')
def default_law_pack():
    with _session() as session:
        return session.law_pack_inventory(included=True)


@router.get('/admitted-law-packs')
def admitted_law_packs():
    with _session() as session:
        return session.law_pack_inventory()


@router.get('/catalog-coverage')
def catalog_coverage():
    with _session() as session:
        return session.catalog_coverage()


@router.post('/evaluate')
def evaluate(command: Evaluate):
    with _session() as session:return dict(session.evaluate(**command.model_dump(mode='json')), core_source=_CORE_BINDING)


@router.get('/saved-comparisons')
def saved_comparisons():
    with _session() as session:
        return session.saved_comparisons()


@router.post('/reopen-comparison')
def reopen_comparison(pin: ArtifactPinV1):
    if pin.artifact_kind != 'tender_scenario_comparison':
        raise HTTPException(400, 'TENDER_COMPARISON_PIN_REQUIRED')
    with _session() as session:
        return session.saved_comparisons(pin.model_dump(mode='json'))


@router.post('/save-comparison')
def save_comparison(command: SaveTenderScenarioComparisonV1):
    with _session() as session:
        return session.save_comparison(command.model_dump(mode='json'))


@router.post('/compare-scenarios')
def compare_scenarios(command: TenderScenarioComparisonV1):
    with _session() as session:
        return session.compare_scenarios(command.model_dump(mode='json'))


@router.post('/import-docx')
def import_docx(command: ImportDocx):
    with _session() as session:return session.import_docx(**command.model_dump())


@router.post('/propose-documentary-change')
def propose_documentary_change(command: TenderReviewRecordCommandV1):
    with _session() as session:
        return session.propose_documentary_change(command)


@router.post('/save-review-record')
def save_review_record(command: TenderReviewRecordCommandV1):
    with _session() as session:
        return session.save_review_record(command)


@router.post('/save')
def save(command: Save):
    with _session() as session:return session.save(**command.model_dump(mode='json'))


@router.post('/reopen')
def reopen(pin: ArtifactPinV1):
    with _session() as session:return session.reopen(pin.model_dump(mode='json'))


@router.post('/report')
def report(pin: ArtifactPinV1):
    with _session() as session:return session.report(pin.model_dump(mode='json'))


@router.post('/save-revision-report')
def save_revision_report(command: SaveRevisionReport):
    with _session() as session:
        return session.revision_report(
            document_revision=command.document_revision.model_dump(mode='json'),
            legal_verification_status=command.legal_verification_status,
            record_pin=None if command.record_pin is None else command.record_pin.model_dump(mode='json'),
        )


@router.post('/export')
def export(pin: ArtifactPinV1):
    with _session() as session:return session.export(pin.model_dump(mode='json'))


@router.post('/execute-published-pack')
def execute_published_pack(command: ExecutePublishedPack):
    with _session() as session:
        return session.execute_published_pack(**command.model_dump())


@router.post('/download-published-pack')
def download_published_pack(command: DownloadPublishedPack):
    with _session() as session:
        return session.download_published_pack(release_pin=command.release_pin.model_dump(mode='json'))


@atexit.register
def _close_sessions():
    for session in list(_sessions.values()):session.close()
    _sessions.clear()
