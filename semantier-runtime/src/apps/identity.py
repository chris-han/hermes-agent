"""ASGI entrypoint for the protected PostgreSQL Identity owner."""
from contextlib import asynccontextmanager
import os

from fastapi import FastAPI

from agents.auth_db import is_postgresql
from agents.auth_session import require_protected_session_signer
from agents.webapi.auth_routes import (
    auth_context,
    auth_logout,
    auth_profile_complete,
    auth_settings_get,
    auth_settings_patch,
    protected_weixin_login_resolve,
    protected_weixin_login_start,
    protected_weixin_login_status,
)
from agents.webapi.billing_commerce_routes import save_protected_model_preference
from agents.webapi.organization_routes import protected_organization_switch
from storage.project_continuity_fence import project_fence_enabled
from agents.webapi.wingman_identity import (
    DESIRED_STATE_PATH, PROFILE_MATERIALIZATION_PATH, SCHEDULED_ARMING_PATH,
    authorize_scheduled_arming, materialize_profile, write_desired_state,
)
from agents.webapi.password_routes import (
    auth_password_login,
    auth_password_register,
    signup_model_recommendations,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if not is_postgresql():
        raise RuntimeError("Identity app requires PostgreSQL")
    require_protected_session_signer()
    from agents.webapi.personal_virtual_checkout import require_personal_virtual_checkout_role

    await require_personal_virtual_checkout_role(_app)
    if os.environ.get("SEMANTIER_OFFER_CATALOG_ENABLED") == "1":
        from starlette.concurrency import run_in_threadpool
        from agents.offer_admin import bind_designated_admin

        await run_in_threadpool(bind_designated_admin, os.environ.get("SEMANTIER_ADMIN_USERNAME"))
    try:
        yield
    finally:
        from agents.auth_db_postgres import close_pool

        close_pool()


def create_app() -> FastAPI:
    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.protected_identity = True
    app.state.separate_workspace_filesystem = (
        os.environ.get("SEMANTIER_IDENTITY_SEPARATE_WORKSPACE_FILESYSTEM") == "1"
    )
    app.add_api_route("/auth/model-preferences", signup_model_recommendations, methods=["GET"])
    app.add_api_route("/auth/password/register", auth_password_register, methods=["POST"])
    app.add_api_route("/auth/password/login", auth_password_login, methods=["POST"])
    app.add_api_route("/auth/context", auth_context, methods=["GET"])
    app.add_api_route("/auth/logout", auth_logout, methods=["POST"])
    app.add_api_route("/auth/profile/complete", auth_profile_complete, methods=["POST"])
    app.add_api_route("/auth/settings", auth_settings_get, methods=["GET"])
    app.add_api_route("/auth/settings", auth_settings_patch, methods=["PATCH"])
    if project_fence_enabled():
        app.add_api_route("/organizations/switch", protected_organization_switch, methods=["POST"])
    app.add_api_route(DESIRED_STATE_PATH, write_desired_state, methods=["PUT"])
    app.add_api_route(PROFILE_MATERIALIZATION_PATH, materialize_profile, methods=["POST"])
    app.add_api_route(SCHEDULED_ARMING_PATH, authorize_scheduled_arming, methods=["POST"])
    app.add_api_route("/api/billing/commerce/model-preference", save_protected_model_preference, methods=["POST"])
    app.add_api_route("/auth/weixin/login/start", protected_weixin_login_start, methods=["POST"])
    app.add_api_route("/auth/weixin/login/resolve", protected_weixin_login_resolve, methods=["POST"])
    app.add_api_route("/auth/weixin/login/status", protected_weixin_login_status, methods=["GET"])

    from agents.webapi.personal_virtual_checkout import install_personal_virtual_checkout

    install_personal_virtual_checkout(app)
    return app
