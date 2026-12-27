"""Commands and immutable event identities for the Tender advisory workbench."""

from typing import Literal
from pydantic import Field, StrictBool, StrictInt, model_validator

from contracts.artifact_pin import ArtifactPinV1
from contracts.tender_review import _Contract
from eos.artifact_hashing import content_hash


class TenderWordInputV1(_Contract):
    name: str = Field(min_length=1, max_length=240)
    data: str = Field(min_length=1, max_length=16 * 1024 * 1024)

    @model_validator(mode="after")
    def basename(self):
        if not self.name.lower().endswith(".docx") or any(
            c in self.name for c in "/\\:\x00\r\n"
        ):
            raise ValueError("DOCX_SIZE_OR_TYPE")
        return self


class TenderCaseFactsV1(_Contract):
    regime: Literal["unknown", "applies", "outside"]
    justification: Literal["unknown", "unrelated", "required"]
    safety: StrictBool


class TenderPackDeliveryInputV1(_Contract):
    """Exact signed prior delivery selection; never a bearer authorization."""
    kind: Literal["generated_docx", "annotated_docx", "review_json"]
    receipt_ref: str = Field(min_length=1, max_length=200)
    session: str = Field(min_length=1, max_length=200)
    case: str = Field(pattern=r"^[0-9a-f]{32}$")
    event_ref: str = Field(min_length=1, max_length=200)
    event_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    revision: str = Field(min_length=1, max_length=200)
    report: str = Field(min_length=1, max_length=200)
    artifact_ref: str = Field(min_length=1, max_length=200)
    artifact_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    source_ref: str = Field(min_length=1, max_length=200)
    source_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    content_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")
    name: str = Field(min_length=1, max_length=240)
    version: str = Field(min_length=1, max_length=60)


class TenderProjectFileInputV1(_Contract):
    logical_project_id: str = Field(pattern=r"^p_[0-9a-f]{8}$")
    project_binding_revision: StrictInt = Field(gt=0)
    task_binding_revision: StrictInt = Field(gt=0)
    relative_path: str = Field(min_length=1,max_length=2048)
    content_hash: str = Field(pattern=r"^sha256:[0-9a-f]{64}$")

    @model_validator(mode="after")
    def exact_relative_locator(self):
        if self.relative_path != self.relative_path.strip() or chr(92) in self.relative_path or ":" in self.relative_path:
            raise ValueError("PROJECT_FILE_LOCATOR_INVALID")
        if any(not part or part in {".",".."} or part.startswith(".") or any(ord(c)<32 for c in part)
               for part in self.relative_path.split("/")):
            raise ValueError("PROJECT_FILE_LOCATOR_INVALID")
        return self


class TenderPackCommandV1(_Contract):
    operation: Literal[
        "policy",
        "compile",
        "reuse",
        "upload",
        "offline",
        "save",
        "review",
        "generate",
        "chat",
    ]
    version: StrictInt = Field(ge=0)
    request_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_.:-]+$")
    file: TenderWordInputV1 | None = None
    delivery: TenderPackDeliveryInputV1 | None = None
    project_input: TenderProjectFileInputV1 | None = None
    law: str | None = Field(default=None, max_length=200)
    name: str | None = Field(default=None, max_length=90)
    revision: str | None = Field(default=None, max_length=200)
    pack: str | None = Field(default=None, max_length=200)
    facts: TenderCaseFactsV1 | None = None
    ordinal: StrictInt | None = Field(default=None, gt=0)
    text: str | None = Field(default=None, max_length=16000)
    message: str | None = Field(default=None, max_length=2000)
    branch: StrictBool = False

    @model_validator(mode="after")
    def required_fields(self):
        fields = {
            "policy": (),
            "upload": (),
            "compile": ("name",),
            "reuse": ("pack",),
            "offline": ("revision",),
            "save": ("revision", "ordinal", "text"),
            "review": ("revision", "facts"),
            "generate": ("revision", "facts"),
            "chat": ("revision", "facts", "message"),
        }
        if any(getattr(self, k) is None for k in fields[self.operation]):
            raise ValueError("REQUIRED_INPUT")
        if self.operation == "save" and self.message and not self.facts:
            raise ValueError("REQUIRED_INPUT")
        if self.operation in ("policy", "upload", "offline"):
            if (self.file is None) == (self.delivery is None):
                raise ValueError("EXACTLY_ONE_WORD_INPUT_REQUIRED")
            if self.delivery and self.delivery.kind == "review_json":
                raise ValueError("DOCX_SIZE_OR_TYPE")
            if self.project_input and (not self.file or self.project_input.relative_path.split("/")[-1] != self.file.name):
                raise ValueError("PROJECT_FILE_LOCATOR_INVALID")
        elif self.file or self.delivery or self.project_input:
            raise ValueError("UNEXPECTED_INPUT")
        return self


class TenderPackReferenceCommandV1(_Contract):
    """Explicit non-review attachment of a prior delivery or selected DOCX snapshot."""
    version: StrictInt = Field(ge=0)
    delivery: TenderPackDeliveryInputV1 | None = None
    file: TenderWordInputV1 | None = None
    project_input: TenderProjectFileInputV1 | None = None

    @model_validator(mode="after")
    def exact_choice(self):
        if self.delivery is not None and self.file is None and self.project_input is None:
            return self
        if (self.delivery is None and self.file is not None and self.project_input is not None
                and self.project_input.relative_path.split("/")[-1] == self.file.name):
            return self
        raise ValueError("EXACTLY_ONE_REFERENCE_REQUIRED")


class TenderProjectFileReferenceV1(_Contract):
    """Immutable explicitly retained selected bytes; locator is not host attestation."""
    schema_version: Literal["tender_project_file_reference.v1"] = "tender_project_file_reference.v1"
    artifact_ref: str
    artifact_hash: str
    organization_id: str
    workspace_id: str
    session_ref: str
    case_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    recorded_by: str
    recorded_at: str
    project_input: TenderProjectFileInputV1
    name: str = Field(min_length=1, max_length=240)
    byte_size: StrictInt = Field(gt=0, le=12 * 1024 * 1024)
    snapshot_pin: ArtifactPinV1
    role: Literal["reference_only"] = "reference_only"

    @classmethod
    def record(cls, **fields):
        data = {key: fields.get(key, field.default)
                for key, field in cls.model_fields.items()
                if key not in ("artifact_ref", "artifact_hash")}
        value = content_hash(data)
        return cls(**data, artifact_ref="tender-project-file-reference:" + value,
                   artifact_hash="sha256:" + value)

    @model_validator(mode="after")
    def verify(self):
        value = content_hash(self.model_dump(mode="json", exclude={"artifact_ref", "artifact_hash"}))
        if (self.artifact_ref != "tender-project-file-reference:" + value
                or self.artifact_hash != "sha256:" + value
                or self.snapshot_pin.artifact_kind != "workspace_artifact"
                or self.name != self.project_input.relative_path.split("/")[-1]
                or not self.name.lower().endswith(".docx")):
            raise ValueError("REFERENCE_PIN_MISMATCH")
        return self

    def pin(self):
        return ArtifactPinV1(artifact_kind="tender_project_file_reference",
                             artifact_ref=self.artifact_ref, artifact_hash=self.artifact_hash)


class TenderPackExportCommandV1(_Contract):
    """Explicit publication of an exact frozen report's documentary output."""

    revision: str = Field(min_length=1, max_length=200)
    report: str = Field(min_length=1, max_length=200)
    format: Literal["annotated_docx", "review_json"]


class TenderPackEventV1(_Contract):
    """One actor-scoped revision of a review session. Never an activation."""

    schema_version: Literal["tender_pack_event.v1"] = "tender_pack_event.v1"
    artifact_ref: str
    artifact_hash: str
    organization_id: str
    workspace_id: str
    session_ref: str
    case_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    recorded_by: str
    recorded_at: str
    version: StrictInt = Field(gt=0)
    previous: str | None
    request_id: str
    command_hash: str
    action: Literal[
        "policy", "compile", "reuse", "upload", "offline", "save", "review", "generate"
    ]
    policy: dict | None = None
    standard: dict | None = None
    reuse: str | None = None
    revision: dict | None = None
    report: dict | None = None
    download: bool = False

    @classmethod
    def record(cls, **fields):
        data = {
            key: fields.get(key, field.default)
            for key, field in cls.model_fields.items()
            if key not in ("artifact_ref", "artifact_hash")
        }
        value = content_hash(data)
        return cls(
            **data,
            artifact_ref="tender-pack-event:" + value,
            artifact_hash="sha256:" + value,
        )

    @model_validator(mode="after")
    def verify(self):
        value = content_hash(
            self.model_dump(mode="json", exclude={"artifact_ref", "artifact_hash"})
        )
        if (
            self.artifact_ref != "tender-pack-event:" + value
            or self.artifact_hash != "sha256:" + value
        ):
            raise ValueError("PACK_EVENT_INTEGRITY")
        if bool(self.previous) != (self.version > 1):
            raise ValueError("PACK_EVENT_HISTORY")
        required = dict(
            policy="policy",
            compile="standard",
            reuse="reuse",
            save="revision",
            offline="revision",
            upload="revision",
            generate="revision",
            review="report",
        )
        if not getattr(self, required[self.action]) or (
            self.action == "generate" and not self.report
        ):
            raise ValueError("PACK_EVENT_PAYLOAD")
        return self

    def pin(self):
        return ArtifactPinV1(
            artifact_kind="tender_pack_event",
            artifact_ref=self.artifact_ref,
            artifact_hash=self.artifact_hash,
        )
