"""Trusted, embedded-SDK-only inference ASGI entrypoint."""
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, HTTPException

from agents.auth_session import SESSION_SIGNING_KEY_ENV
from agents.webapi import billing_commerce_routes as commerce
from agents.webapi.billing_routes import billing_comparison, billing_prices, billing_state, billing_usage
from agents.webapi.cloud_device_routes import router as cloud_device_router
from agents.webapi.model_gateway_admin_routes import org_router, router as model_admin_router
from agents.webapi.offer_admin_routes import router as offer_admin_router
from agents.model_gateway.runtime import start_gateway, stop_gateway
from agents.scheduled_wingman_dispatch import GATEWAY_PATH
from agents.webapi.model_gateway_routes import (
    cloud_provider_catalog,
    cloud_provider_model_info,
    model_gateway_chat,
    model_gateway_invocation,
    model_gateway_invocation_evidence,
    model_gateway_models,
    model_gateway_issue_credential,
    model_gateway_revoke_credential,
    scheduled_winman_chat,
    prepare_workspace_model_assignment,
    revoke_workspace_model_assignment,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.environ.get("SEMANTIER_MODEL_GATEWAY_EXECUTION_BACKEND") != "embedded_sdk":
        raise RuntimeError("Inference app requires an enabled embedded SDK Gateway")
    if SESSION_SIGNING_KEY_ENV in os.environ:
        raise RuntimeError("Inference must use only the public session verification key")
    # This composition never starts Hermes children. Importing their environment
    # policy would run Hermes provider/plugin discovery inside the trusted process.
    service = await start_gateway(
        app, start_worker=False, protect_hermes_child_env=False, offer_admin_verifier_only=True,
        # The protected platform enrollment owner materializes catalog-only
        # entitlements for canonical personal scopes in every Cloud stage.
        # AccountSync/Billing still gates every paid invocation independently.
        start_personal_virtual_enrollment=True,
    )
    try:
        if service is None:
            raise RuntimeError("Inference app requires an enabled embedded SDK Gateway")
        yield
    finally:
        await stop_gateway(app)


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.model_gateway_native_only = True
    app.state.separate_workspace_filesystem = True
    app.include_router(cloud_device_router)
    app.include_router(model_admin_router)
    app.include_router(org_router)
    app.include_router(offer_admin_router)
    app.add_api_route("/v1/models", model_gateway_models, methods=["GET"])
    app.add_api_route("/v1/chat/completions", model_gateway_chat, methods=["POST"])
    app.add_api_route("/v1" + GATEWAY_PATH, scheduled_winman_chat, methods=["POST"])

    app.add_api_route(
        "/api/model-gateway/invocations/{invocation_id}",
        model_gateway_invocation,
        methods=["GET"],
    )

    app.add_api_route(
        "/api/model-gateway/invocations/{invocation_id}/evidence",
        model_gateway_invocation_evidence,
        methods=["GET"],
    )
    app.add_api_route("/api/cloud-provider/catalog", cloud_provider_catalog, methods=["GET"])
    app.add_api_route("/api/cloud-provider/model-info", cloud_provider_model_info, methods=["GET"])
    app.add_api_route("/api/billing/state", billing_state, methods=["GET"])
    app.add_api_route("/api/billing/usage", billing_usage, methods=["GET"])
    app.add_api_route("/api/billing/comparison", billing_comparison, methods=["GET"])
    app.add_api_route("/api/billing/prices", billing_prices, methods=["GET"])
    for path, handler in (
        ("catalog", commerce.catalog),
        ("model-rates", commerce.published_model_rates),
        ("model-preference", commerce.model_preference),
        ("accounts", commerce.accounts),
        ("self-account", commerce.self_account),
        ("state", commerce.read_state),
        ("orders", commerce.list_orders),
        ("orders/{order_id}", commerce.read_order),
    ):
        app.add_api_route(f"/api/billing/commerce/{path}", handler, methods=["GET"])

    app.add_api_route("/api/model-gateway/credentials", model_gateway_issue_credential, methods=["POST"])
    app.add_api_route(
        "/api/model-gateway/credentials/{token_id}",
        model_gateway_revoke_credential,
        methods=["DELETE"],
    )

    app.add_api_route(
        "/api/internal/model-assignment", prepare_workspace_model_assignment, methods=["POST"],
    )
    app.add_api_route(
        "/api/internal/model-assignment/{token_id}", revoke_workspace_model_assignment, methods=["DELETE"],
    )

    @app.get("/health")
    async def health():
        if not getattr(getattr(app.state, "model_gateway", None), "enabled", False):
            raise HTTPException(503, "model gateway disabled")
        return {"status": "ok"}

    return app
