"""Hermes provider installed only in a private managed task profile."""

import os

import httpx
from openai import OpenAI
from openai.types.chat import ChatCompletion
from providers import register_provider
from providers.base import ProviderProfile


class _ManagedOpenAI(OpenAI):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        completions = self.chat.completions
        create = completions.create
        create_raw = completions.with_raw_response.create

        def complete(**request):
            if not request.get("stream"):
                return create(**request)
            response = create_raw(**request)
            if response.headers.get("content-type", "").partition(";")[0].strip().lower() == "application/json":
                # Managed Cloud may apply the selected model's non-streaming capability.
                # Hermes already accepts a final completion from this call.
                try:
                    return ChatCompletion.model_validate_json(response.http_response.read())
                finally:
                    response.http_response.close()
            return response.parse()

        completions.create = complete


class ManagedModelProfile(ProviderProfile):
    def create_client(self, **kwargs):
        if kwargs["base_url"] != os.environ["SEMANTIER_MANAGED_EXPECTED_BASE_URL"]:
            raise PermissionError("Managed model route changed")
        socket_path = os.environ.get("SEMANTIER_MANAGED_MODEL_SOCKET")
        if socket_path != "/run/semantier/managed-model.sock":
            raise PermissionError("Managed model socket capability is unavailable")
        transport = httpx.HTTPTransport(uds=socket_path)
        kwargs["http_client"] = httpx.Client(transport=transport, trust_env=False)
        kwargs.setdefault("max_retries", 0)
        return _ManagedOpenAI(**kwargs)


register_provider(ManagedModelProfile(name="custom"))
