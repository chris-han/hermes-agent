"""One additive evidence producer over the existing authenticated Gateway."""

import json
from pathlib import Path
from contracts.canonical_structured_inference import (
    create_receipt,
    verify_receipt,
    CanonicalStructuredExecutionV2,
)
from storage.ontology_build_store import OntologyBuildStore, ontology_build_store_path


class CanonicalStructuredInferenceService:
    def __init__(self, *, gateway, workspace_root):
        self.gateway = gateway
        self.workspace_root = Path(workspace_root).resolve()

    async def execute(self, *, ctx, store, request, material, run_id, idempotency_key):
        # The same governed actor/deployment/account owners remain mandatory.
        actor = await self.gateway._actor_for_context(ctx)
        if (
            Path(ctx.workspace_root).resolve() != self.workspace_root
            or not isinstance(store, OntologyBuildStore)
            or store._path.resolve()
            != ontology_build_store_path(self.workspace_root).resolve()
        ):
            raise ValueError("CANONICAL_WORKSPACE_OWNER_MISMATCH")
        from agents.compatible_model_transport import bind_openai_structured_request

        bind_openai_structured_request(request, **material)
        # Capability facts come from the installed LiteLLM API and current
        # authorized deployment, not a new Semantier provider registry.
        deployment, _ = await self.gateway.resolve(actor, request["model"])
        import litellm

        model = deployment.provider_model_id.split("/", 1)[-1]
        supported = (
            litellm.get_supported_openai_params(
                model=model, custom_llm_provider=deployment.provider
            )
            or []
        )
        mode = request["response_format"]["type"]
        if (
            "response_format" not in supported
            or mode == "json_schema"
            and not litellm.supports_response_schema(
                model=model, custom_llm_provider=deployment.provider
            )
        ):
            raise ValueError("CANONICAL_STRUCTURED_MODE_UNSUPPORTED")
        from contracts.canonical_structured_inference import schema_validator

        schema_validator(material["json_schema"])
        response = await self.gateway.chat_for_context(
            ctx, request, idempotency_key, {"purpose": "canonical_structured_v2"}
        )
        iid = response.headers.get("x-semantier-invocation-id")
        if iid is None:
            # Read-only recovery of an already admitted idempotent request;
            # never resend an ambiguous attempt to obtain missing evidence.
            body = json.loads(response.body)
            if body.get("object") != "semantier.invocation":
                raise ValueError("CANONICAL_INVOCATION_RECEIPT_REQUIRED")
            iid = body["invocation"]["invocation_id"]
        bundle = await self.gateway.billing.export_invocation(
            actor.organization_id, iid
        )
        receipt = create_receipt(
            organization_id=actor.organization_id,
            workspace_id=actor.workspace_id,
            actor_id=actor.user_id,
            run_id=run_id,
            request=request,
            material=material,
            bundle=bundle,
        )
        store.put(receipt)
        return receipt

    async def replay(self, *, ctx, store, pin, request=None, material=None):
        actor = await self.gateway._actor_for_context(ctx)
        if (
            Path(ctx.workspace_root).resolve() != self.workspace_root
            or not isinstance(store, OntologyBuildStore)
            or store._path.resolve()
            != ontology_build_store_path(self.workspace_root).resolve()
        ):
            raise ValueError("CANONICAL_WORKSPACE_OWNER_MISMATCH")
        receipt = store.get(
            organization_id=actor.organization_id,
            workspace_id=actor.workspace_id,
            artifact_ref=pin.artifact_ref,
            contract_type=CanonicalStructuredExecutionV2,
        )
        if receipt is None or receipt.artifact_hash != pin.artifact_hash:
            raise ValueError("CANONICAL_REPLAY_RECEIPT_MISSING")
        bundle = await self.gateway.billing.export_invocation(
            actor.organization_id, receipt.invocation_id
        )
        return verify_receipt(
            receipt,
            organization_id=actor.organization_id,
            workspace_id=actor.workspace_id,
            actor_id=actor.user_id,
            request=receipt.caller_request if request is None else request,
            material=receipt.material if material is None else material,
            bundle=bundle,
        )
