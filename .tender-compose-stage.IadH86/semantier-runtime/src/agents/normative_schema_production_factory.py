"""Compose source schema production with the existing current-agent adapter."""
from pathlib import Path

from agents.hermes_current_agent_llm import HermesCurrentAgentStructuredLlm
from agents.auth_session import RequestContext
from agents.model_gateway.runtime import protected_structured_inference_enabled
from contracts.ai_grounding import StructuredGenerationError
from runtime_paths import platform_runtime_root
from services.normative_schema_production_service import NormativeSchemaProductionService
from services.normative_semantic_production_service import NormativeSemanticProductionService
from services.source_validation_case_production_service import SourceValidationCaseProductionService


def _configured_llm(inference_home, request_context, web_request):
    protected = protected_structured_inference_enabled()
    if protected:
        if not isinstance(request_context, RequestContext) or not request_context.authenticated or web_request is None:
            raise StructuredGenerationError("A signed Workspace request is required for protected Tender inference")
        home = request_context.hermes_home
    else:
        home = inference_home or platform_runtime_root()
    binding = HermesCurrentAgentStructuredLlm._load_auxiliary_binding(home)
    if protected and binding["execution_transport"] != "admitted_gateway":
        raise StructuredGenerationError("Protected Tender inference requires the admitted Workspace model binding")
    llm = HermesCurrentAgentStructuredLlm(
        hermes_home=home, request_context=request_context, web_request=web_request,
    )
    return llm, binding


def build_normative_schema_producer(*, inference_home: Path | None = None, request_context=None, web_request=None):
    llm, binding = _configured_llm(inference_home, request_context, web_request)
    return NormativeSchemaProductionService(
        llm=llm,
        provider=binding["provider"], model=binding["model"],
    )


def build_normative_semantic_producer(
    *, inference_home: Path | None = None, request_context=None, web_request=None, reexecution_control=None,
):
    llm, binding = _configured_llm(inference_home, request_context, web_request)
    return NormativeSemanticProductionService(
        llm=llm,
        provider=binding["provider"], model=binding["model"],
        request_context=request_context, reexecution_control=reexecution_control,
    )


def build_source_validation_case_producer(
    *, inference_home: Path | None = None, request_context=None, web_request=None,
):
    llm, binding = _configured_llm(inference_home, request_context, web_request)
    return SourceValidationCaseProductionService(
        llm=llm,
        provider=binding["provider"], model=binding["model"],
    )
