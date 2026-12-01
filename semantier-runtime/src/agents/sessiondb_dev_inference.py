"""Detached inference for scoped DEVELOPMENT turns."""

import asyncio
import json
import os
from pathlib import Path
import re
import sys

from agents.wingman_review_output import source_span_response_format, tender_mvl_review_output_limit

from agents.task_process_boundary import isolated_command, scoped_runtime_credentials_protected

_PACKET_LIMIT = 2 * 1024 * 1024
_RESPONSE_LIMIT = 16 * 1024


async def run_scoped_inference(route, session_id, payload, history, *, task_context=None, continuation=False, through_wingman_worker=False, isolated_review=False):
    """Send only the admitted conversation and its model grant to the worker."""
    if not scoped_runtime_credentials_protected():
        raise PermissionError("scoped inference requires protected Runtime custody")
    if isolated_review and (continuation or not through_wingman_worker or history):
        raise PermissionError("isolated review requires a history-free Wingman worker request")
    independent = continuation or through_wingman_worker
    wire_route = {name: route[name] for name in ("model", "base_url", "api_key")}
    if independent and os.environ.get("SEMANTIER_HOSTED_CORE_EXECUTION") == "1":
        from agents.model_gateway.device_connections import origin
        from agents.model_gateway.selection import protected_workspace_inference_url

        if wire_route["base_url"].rstrip("/") == protected_workspace_inference_url() + "/v1":
            # The Worker verifies the public route identity and supplies its own private address.
            wire_route["base_url"] = origin(os.environ.get("SEMANTIER_CLOUD_PUBLIC_ORIGIN", "")) + "/v1"
    packet = json.dumps({
        "route": wire_route,
        "cloud_revision": route.get("_semantier_cloud_revision", ""),
        "task_context": task_context,
        "session_id": session_id, "payload": payload, "history": history,
        "continuation": continuation, "interactive_winman": through_wingman_worker and not continuation,
        **({"isolated_review": True} if isolated_review else {}),
    }).encode()
    if len(packet) > _PACKET_LIMIT:
        raise ValueError("scoped inference packet too large")
    if independent:
        from agents.wingman_inference_service import dispatch

        from agents.scheduled_wingman_dispatch import BUSINESS_PREFIX

        scheduled = continuation and (task_context or {}).get("business_object_ref", "").startswith(BUSINESS_PREFIX)
        encoded = await dispatch(packet, **({"scheduled": True} if scheduled else {}))
    else:
        encoded = await run_isolated_worker(packet)
    result = json.loads(encoded)
    response, usage = result["response"], result["usage"]
    if (set(usage) != {"input_tokens", "output_tokens", "total_tokens"}
            or any(type(count) is not int or count < 0 for count in usage.values())):
        raise ValueError("invalid scoped inference response")
    if continuation:
        from agents.wingman_continuation import validate_billing_receipt, validate_selection

        validate_selection(response["selection"])
        validate_billing_receipt(response["billing"])
    elif isolated_review:
        from agents.wingman_continuation import validate_billing_receipt
        from eos.artifact_hashing import content_hash

        response_format = source_span_response_format(payload)
        review_limit = tender_mvl_review_output_limit(payload)
        fields = {"text", "billing", "messages_hash", "model"}
        if response_format:
            fields.add("response_format_hash")
        if review_limit is not None:
            fields.add("max_output_tokens")
        if (not isinstance(response, dict) or set(response) != fields
                or (response_format and response.get("response_format_hash") != content_hash(response_format))
                or (review_limit is not None and response.get("max_output_tokens") != review_limit)
                or response["messages_hash"] != content_hash([{"role": "user", "content": payload}])
                or not isinstance(response["model"], str) or not response["model"].strip()
                or not isinstance(response["text"], str) or not response["text"].strip()):
            raise ValueError("exact isolated Wingman wire receipt required")
        validate_billing_receipt(response["billing"])
    elif not isinstance(response, str) or not response.strip() or len(response) > _RESPONSE_LIMIT:
        raise ValueError("invalid scoped inference text")
    return response, usage


async def run_isolated_worker(packet):
    source = Path(__file__).resolve().parents[2]
    from importlib.util import find_spec

    hermes = find_spec("run_agent")
    if hermes is None or hermes.origin is None:
        raise RuntimeError("native Hermes source unavailable")
    python_paths = (source / "src", Path(hermes.origin).resolve().parent)
    worker_uid = 12345 if os.geteuid() != 12345 else 12346
    command = isolated_command(
        [sys.executable, "-B", "-m", "agents.sessiondb_dev_inference", str(worker_uid)],
        writable=(), readonly=(sys.prefix, *python_paths), cwd="/tmp",
        isolated_uid=worker_uid,
    )
    process = await asyncio.create_subprocess_exec(
        *command, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL, limit=_RESPONSE_LIMIT * 6 + 256,
        env={"HOME": "/tmp", "HERMES_HOME": "/tmp", "PATH": os.defpath,
             "PYTHONPATH": os.pathsep.join(map(str, python_paths))},
    )
    try:
        async with asyncio.timeout(90):
            process.stdin.write(packet)
            await process.stdin.drain()
            process.stdin.close()
            encoded = await process.stdout.readline()
            if await process.wait() != 0:
                raise RuntimeError("scoped inference worker failed")
            return encoded
    finally:
        if process.returncode is None:
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()


def _qualified_wingman_worker(packet):
    """Send one admitted request through the qualified native Billing gateway."""
    import httpx
    from openai.types.chat import ChatCompletion
    from agent.semantier_gateway import GatewaySettings, attribute_request, configure_cloud_request
    from agents.scheduled_wingman_dispatch import BUSINESS_PREFIX, GATEWAY_PATH, MAX_OUTPUT_TOKENS
    from agents.wingman_continuation import TOOL, capture_native_selection, validate_billing_receipt

    continuation = packet["continuation"]
    review = packet.get("isolated_review", False)
    if type(review) is not bool or (review and (continuation or packet["history"])):
        raise ValueError("isolated Wingman review cannot carry history or tools")
    response_format = source_span_response_format(packet["payload"]) if review else None
    review_limit = tender_mvl_review_output_limit(packet["payload"]) if review else None
    scope = packet["task_context"] or {}
    admission_id = scope.get("task_id")
    if (not isinstance(admission_id, str) or not re.fullmatch(r"[0-9a-f]{32}", admission_id)
            or not packet["cloud_revision"]):
        raise PermissionError("native Wingman admission required")
    route = packet["route"]
    settings = GatewaySettings(route["base_url"].rstrip("/"), route["api_key"])
    messages = ([{"role": "system", "content":
                  "Review the admitted responsibility and event. Record one internal decision with a concise rationale stating uncertainty."}]
                if continuation else [])
    for item in packet["history"]:
        if item.get("role") not in {"user", "assistant"} or not isinstance(item.get("content"), str):
            raise ValueError("scoped Wingman requires text-only history")
        messages.append({"role": item["role"], "content": item["content"]})
    messages.append({"role": "user", "content": packet["payload"]})
    business_ref = scope.get("business_object_ref", "")
    scheduled = business_ref.startswith(BUSINESS_PREFIX)
    if scheduled and not continuation:
        raise PermissionError("scheduled Wingman requires a continuation")
    key_prefix = "winman-continuation:" if continuation else "winman-interactive:"
    idempotency_key = business_ref if scheduled else key_prefix + admission_id
    request = attribute_request(
        {"model": route["model"], "messages": messages,
         **({"tools": [TOOL], "tool_choice": "auto"} if continuation else {}),
         "stream": False, "extra_body": {"enable_thinking": False,
             **({"response_format": response_format} if response_format else {})},
         **({"max_tokens": MAX_OUTPUT_TOKENS} if scheduled else
            {"max_tokens": review_limit} if review_limit is not None else {}),
         "extra_headers": {"Idempotency-Key": idempotency_key}},
        base_url=settings.base_url, settings=settings, purpose="chat", session_id=packet["session_id"],
        task_id=admission_id, run_id=admission_id, root_run_id=scope.get("root_run_id", ""),
        business_object_ref=business_ref,
    )
    wire = configure_cloud_request(request, base_url=settings.base_url, settings=settings,
                                   expected_revision=packet["cloud_revision"])
    if continuation and (wire.get("tools") != [TOOL] or wire.get("tool_choice") != "auto"):
        raise ValueError("approved continuation tool required")
    if response_format and (wire.get("response_format") != response_format or wire.get("enable_thinking") is not False):
        raise PermissionError("structured Wingman review requires an approved non-thinking format")
    if review_limit is not None and wire.get("max_tokens") != review_limit:
        raise PermissionError("experimental Tender review requires the exact output allowance")
    if review:
        from eos.artifact_hashing import content_hash

        if wire.get("messages") != [{"role": "user", "content": packet["payload"]}] or wire.get("tools"):
            raise ValueError("isolated Wingman review wire contains unexpected context")
        messages_hash = content_hash(wire["messages"])
    headers = wire.pop("extra_headers")
    headers["Authorization"] = "Bearer " + settings.api_key
    # The bounded review can spend most of its first minute in Gateway admission.
    timeout = httpx.Timeout(60, read=80 if review_limit is not None else 60)
    with httpx.Client(transport=httpx.HTTPTransport(retries=0, trust_env=False), trust_env=False,
                      follow_redirects=False, timeout=timeout) as client:
        path = GATEWAY_PATH if scheduled else "/chat/completions"
        with client.stream("POST", settings.base_url + path, json=wire, headers=headers) as reply:
            reply.raise_for_status()
            billing = {name: reply.headers.get("x-semantier-" + name.replace("_", "-"))
                       for name in ("invocation_id", "attempt_id")}
            validate_billing_receipt(billing)
            raw = bytearray()
            for part in reply.iter_bytes():
                raw.extend(part)
                if len(raw) > _RESPONSE_LIMIT:
                    raise ValueError("invalid scoped inference response")
    completion = ChatCompletion.model_validate_json(bytes(raw))
    expected_finish = "tool_calls" if continuation else "stop"
    if len(completion.choices) != 1 or completion.choices[0].finish_reason != expected_finish or completion.usage is None:
        raise ValueError("one completed native Wingman response with usage required")
    message = completion.choices[0].message
    response = ({"selection": capture_native_selection(message), "billing": billing}
                if continuation else message.content)
    if not continuation and (not isinstance(response, str) or not response.strip() or message.tool_calls):
        raise ValueError("one nonempty text response required")
    if review:
        response = {"text": response, "billing": billing, "messages_hash": messages_hash, "model": completion.model}
        if response_format:
            response["response_format_hash"] = content_hash(wire["response_format"])
        if review_limit is not None:
            response["max_output_tokens"] = review_limit
    usage = completion.usage
    return response, {
        "input_tokens": usage.prompt_tokens, "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


def _text_worker(packet):
    from agent.semantier_gateway import GatewaySettings
    from hermes_cli.plugins_discovery import suppress_plugin_discovery
    from run_agent import AIAgent

    with suppress_plugin_discovery():
        agent = AIAgent(
            **packet["route"], provider="custom", api_mode="chat_completions",
            session_id=packet["session_id"], enabled_toolsets=[], max_iterations=1,
            skip_context_files=True, skip_memory=True, skip_background_review=True,
            session_db=None, quiet_mode=True,
        )
        agent._semantier_cloud_settings = GatewaySettings(agent.base_url.rstrip("/"), agent.api_key)
        agent._semantier_cloud_revision = packet["cloud_revision"]
        agent._semantier_parent_task_context = packet["task_context"]
        agent._semantier_auxiliary_snapshot = {}
        agent._persist_disabled = agent._skip_mcp_refresh = True
        try:
            if agent._session_db is not None or agent.tools:
                raise PermissionError("detached worker must start without host capabilities")
            result = agent.run_conversation(packet["payload"], conversation_history=packet["history"])
            if (agent.tools or result.get("interrupted") or result.get("error")
                    or result.get("tool_calls") or not result.get("final_response")):
                raise RuntimeError("scoped inference did not complete")
            return result["final_response"], {
                "input_tokens": agent.session_prompt_tokens or 0,
                "output_tokens": agent.session_completion_tokens or 0,
                "total_tokens": agent.session_total_tokens or 0,
            }
        finally:
            agent.close()


def _worker():
    from contextlib import redirect_stdout

    if any("DSN" in name or "DATABASE_URL" in name for name in os.environ):
        raise PermissionError("independent inference worker received database configuration")
    if os.getresuid() != (int(sys.argv[1]),) * 3 or int(sys.argv[1]) <= 0:
        raise PermissionError("independent inference worker UID required")
    encoded = sys.stdin.buffer.read(_PACKET_LIMIT + 1)
    if len(encoded) > _PACKET_LIMIT:
        raise ValueError("scoped inference packet too large")
    packet = json.loads(encoded)
    with redirect_stdout(sys.stderr):
        run = (_qualified_wingman_worker if packet.get("continuation") is True
               or packet.get("interactive_winman") is True else _text_worker)
        response, usage = run(packet)
    if len(json.dumps(response).encode()) > _RESPONSE_LIMIT:
        raise ValueError("invalid scoped inference response")
    print(json.dumps({"response": response, "usage": usage}), flush=True)


if __name__ == "__main__":
    _worker()
