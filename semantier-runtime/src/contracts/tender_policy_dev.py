"""Explicit compilation of an already source-reviewed policy candidate."""
from typing import Literal
from contracts.tender_review import _Contract
from contracts.ontology_building import ArtifactPinV1


class TenderPolicyCompileCommandV1(_Contract):
    candidate_pin: ArtifactPinV1
    source_role: Literal['screening_reference','proposed_institutional_policy']
    request_id: str
