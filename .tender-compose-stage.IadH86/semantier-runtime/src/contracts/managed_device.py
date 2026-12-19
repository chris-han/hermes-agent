"""Managed Windows registration and request-proof wire schemas, separate from inference."""
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field
from contracts.cloud_device import Opaque


class Command(BaseModel):
    model_config=ConfigDict(extra='forbid',strict=True)


class EnrollmentChallenge(Command):
    public_key: Annotated[str,Field(min_length=1,max_length=2048)]
    intent: Literal['register','replace','reconnect']='register'
    replaces_device_id: Opaque | None=None


class EnrollmentProof(Command):
    challenge_id: Opaque
    signature: Annotated[str,Field(min_length=12,max_length=112)]
    attestation: dict=Field(default_factory=dict)


class DeviceCommand(Command):
    device_id: Opaque


class DeviceConsent(DeviceCommand):
    permissions: Annotated[list[Literal['skills:sync','knowledge:sync','plugin:execute']],Field(max_length=3)]


class OperationChallenge(DeviceCommand):
    permission: Literal['skills:sync','knowledge:sync','plugin:execute']
    method: Literal['GET','POST']
    path: Annotated[str,Field(min_length=1,max_length=512)]
    payload_hash: Annotated[str,Field(pattern=r'^[a-f0-9]{64}$')]
