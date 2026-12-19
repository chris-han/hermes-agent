"""Noninteractive authenticated CLI client for the actual Semantier Runtime."""

from __future__ import annotations

import argparse
import hashlib
import http.cookiejar
import json
import mimetypes
import os
import re
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPCookieProcessor, Request, build_opener


class RuntimeIncompleteError(RuntimeError):
    """The Runtime durably accepted a turn but Hermes did not finish it."""

    def __init__(self, detail: dict):
        super().__init__(str(detail.get("message") or "Runtime task did not complete"))
        self.detail = detail


class RuntimeRequestTimeoutError(RuntimeError):
    """The client deadline elapsed after a request may already have dispatched."""

    def __init__(self, path: str):
        super().__init__(f"Runtime request response deadline elapsed: {path}")
        self.path = path


class RuntimeHarnessClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.opener = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))

    def request(self, method: str, path: str, *, body=None, headers=None):
        payload, _ = self.request_envelope(method, path, body=body, headers=headers)
        return payload

    def request_envelope(self, method: str, path: str, *, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(
            self.base_url + path,
            data=data,
            method=method,
            headers={"Accept": "application/json", **({"Content-Type": "application/json"} if data else {}), **(headers or {})},
        )
        timeout = 330 if path.startswith("/api/sessions/") and path.endswith("/chat") else 120
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.loads(response.read()), {key.lower(): value for key, value in response.headers.items()}
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            if exc.code == 409:
                try:
                    parsed = json.loads(detail)
                    incomplete = parsed.get("detail") if isinstance(parsed, dict) else None
                except ValueError:
                    incomplete = None
                if (isinstance(incomplete, dict)
                        and incomplete.get("code") == "CHAT_EXECUTION_INCOMPLETE"):
                    raise RuntimeIncompleteError(incomplete) from None
            raise RuntimeError(f"Runtime request failed ({exc.code} {path}): {detail}") from None
        except TimeoutError:
            raise RuntimeRequestTimeoutError(path) from None
        except URLError as exc:
            raise RuntimeError(f"Runtime unavailable at {self.base_url}: {exc.reason}") from None

    def upload(self, path: Path, session_id: str):
        boundary = "----semantier-" + uuid.uuid4().hex
        data = path.read_bytes()
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"session_id\"\r\n\r\n{session_id}\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\nContent-Type: {media_type}\r\n\r\n".encode(),
            data,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
        request = Request(
            self.base_url + "/upload",
            data=b"".join(parts),
            method="POST",
            headers={"Accept": "application/json", "Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        try:
            with self.opener.open(request, timeout=120) as response:
                return json.loads(response.read()), data
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Runtime upload failed ({exc.code}): {detail}") from None


def _credentials(args):
    login = os.environ.get(args.login_env)
    password = os.environ.get(args.password_env)
    if not login or not password:
        raise RuntimeError(
            f"Authenticated CLI requires {args.login_env} and {args.password_env} in the environment"
        )
    return login, password


def _authenticate(client, args):
    login, password = _credentials(args)
    login_result = client.request(
        "POST", "/auth/password/login", body={"login": login, "password": password}
    )
    context = client.request("GET", "/auth/context")
    if not login_result.get("authenticated") or not context.get("authenticated"):
        raise RuntimeError("Runtime did not establish authenticated context")
    return context


def _parser(program_name):
    parser = argparse.ArgumentParser(prog=program_name)
    parser.add_argument("--base-url", default=os.environ.get("SEMANTIER_RUNTIME_URL", "http://127.0.0.1:8899"))
    parser.add_argument("--login-env", default="SEMANTIER_OA1_LOGIN")
    parser.add_argument("--password-env", default="SEMANTIER_OA1_PASSWORD")
    sub = parser.add_subparsers(dest="operation", required=True)
    form = sub.add_parser("form", help="upload a source and persist a semantic-first candidate")
    form.add_argument("--source", type=Path, required=True)
    form.add_argument("--session")
    form.add_argument("--label", default="Knowledge formation CLI")
    form.add_argument("--request-id")
    read = sub.add_parser("read", help="cold-read an exact candidate")
    read.add_argument("--candidate-ref", required=True)
    read.add_argument("--candidate-hash", required=True)
    read.add_argument("--session", required=True)
    task = sub.add_parser("task", help="submit an ordinary model-driven native task")
    task.add_argument("--profile", required=True)
    task.add_argument("--prompt", required=True)
    task.add_argument("--session")
    task.add_argument("--label", default="Knowledge formation CLI")
    task.add_argument("--request-id")
    task.add_argument("--source", type=Path)
    inspect = sub.add_parser("session", help="select or reopen a native profile session without inference")
    inspect.add_argument("--profile", required=True)
    inspect.add_argument("--session")
    inspect.add_argument("--label", default="Knowledge formation CLI")
    comparator = sub.add_parser(
        "comparator", help="submit one frozen OpenAI-compatible request through the native Model Gateway"
    )
    comparator.add_argument("--request", type=Path, required=True)
    comparator.add_argument("--run-id", required=True)
    comparator.add_argument("--purpose", default="skeef-comparator")
    return parser


def _same_origin_headers(base_url: str) -> dict[str, str]:
    parsed = urlsplit(base_url)
    return {
        "Origin": f"{parsed.scheme}://{parsed.netloc}",
        "X-Semantier-CSRF": "1",
    }


def _effective_task_binding(client, session_id: str, requested_profile: str) -> dict:
    detail = client.request("GET", f"/api/sessions/{session_id}")
    effective = detail.get("profile_name")
    if effective != requested_profile:
        raise RuntimeError(
            f"Native session effective profile mismatch: requested={requested_profile!r} effective={effective!r}"
        )
    binding = detail.get("profileBinding")
    if not isinstance(binding, dict) or binding.get("profile") != effective:
        raise RuntimeError("Native session profile binding unavailable")
    if not detail.get("model") or detail.get("modelConfirmed") is not True:
        raise RuntimeError("Native session confirmed effective model unavailable")
    return {"detail": detail, "binding": binding}


def _persisted_candidate_pin(incomplete: dict) -> dict[str, str] | None:
    """Resolve exact candidate pins only from a structured partial model result."""
    response = incomplete.get("response")
    choices = response.get("choices") if isinstance(response, dict) else None
    message = (choices[0].get("message") if isinstance(choices, list) and choices else None)
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        return None
    try:
        payload = json.loads(content)
    except ValueError:
        return None
    refs = payload.get("native_artifact_refs") if isinstance(payload, dict) else None
    if not isinstance(refs, dict) or not isinstance(payload.get("semantic_projection"), dict):
        return None
    candidate_ref = refs.get("persisted_candidate_ref") or refs.get("candidate_ref")
    candidate_hash = refs.get("persisted_candidate_hash") or refs.get("candidate_hash")
    prefix = "semantic-knowledge-candidate:"
    if not isinstance(candidate_ref, str) or not candidate_ref.startswith(prefix):
        return None
    digest = candidate_ref.removeprefix(prefix)
    if not re.fullmatch(r"[0-9a-f]{64}", digest) or candidate_hash != "sha256:" + digest:
        return None
    return {"candidate_ref": candidate_ref, "candidate_hash": candidate_hash}


def run(argv=None, *, program_name="semantier knowledge"):
    args = _parser(program_name).parse_args(argv)
    client = RuntimeHarnessClient(args.base_url)
    context = _authenticate(client, args)
    if args.operation == "comparator":
        try:
            request_bytes = args.request.read_bytes()
            body = json.loads(request_bytes)
        except (OSError, ValueError):
            raise RuntimeError("Comparator request must be a readable JSON object") from None
        if not isinstance(body, dict) or body.get("stream") is True:
            raise RuntimeError("Comparator request must be a non-stream JSON object")
        if not isinstance(body.get("model"), str) or not isinstance(body.get("messages"), list):
            raise RuntimeError("Comparator request requires model and messages")
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        headers = {
            **_same_origin_headers(args.base_url),
            "Idempotency-Key": args.run_id,
            "X-Semantier-Task-Id": args.run_id,
            "X-Semantier-Root-Run-Id": args.run_id,
            "X-Semantier-Run-Id": args.run_id,
            "X-Semantier-Purpose": args.purpose,
        }
        response, response_headers = client.request_envelope(
            "POST", "/v1/chat/completions", body=body, headers=headers
        )
        invocation_id = response_headers.get("x-semantier-invocation-id")
        attempt_id = response_headers.get("x-semantier-attempt-id")
        if not invocation_id or not attempt_id:
            raise RuntimeError("Native Model Gateway receipt correlation unavailable")
        receipt = client.request("GET", f"/api/model-gateway/invocations/{invocation_id}")
        json.dump({
            "schema_version": "semantier_comparator_gateway_result.v1",
            "authenticated": True,
            "user_id": (context.get("user") or {}).get("user_id"),
            "workspace_id": (context.get("user") or {}).get("workspace_id"),
            "organization_id": context.get("organization_id"),
            "run_id": args.run_id,
            "purpose": args.purpose,
            "request_sha256": "sha256:" + hashlib.sha256(canonical).hexdigest(),
            "invocation_id": invocation_id,
            "attempt_id": attempt_id,
            "response": response,
            "receipt": receipt,
        }, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0
    if args.operation in {"task", "session"}:
        if args.session:
            session_id = args.session
        else:
            client.request(
                "POST",
                "/system/skills/agent-profiles/selection",
                body={"name": args.profile},
                headers=_same_origin_headers(args.base_url),
            )
            created = client.request("POST", "/sessions", body={"label": args.label})
            session_id = created["sessionKey"]
        task_binding = _effective_task_binding(client, session_id, args.profile)
        binding = task_binding["binding"]
        detail = task_binding["detail"]
        if args.operation == "session":
            json.dump({
                "schema_version": "semantier_runtime_harness_cli_result.v1",
                "authenticated": True,
                "user_id": (context.get("user") or {}).get("user_id"),
                "workspace_id": (context.get("user") or {}).get("workspace_id"),
                "organization_id": context.get("organization_id"),
                "session_id": session_id,
                "profile": detail["profile_name"],
                "profile_revision": binding.get("revision"),
                "model": detail.get("model"),
                "model_provider": detail.get("modelProvider"),
                "model_route_source": detail.get("modelRouteSource"),
                "model_confirmed": detail.get("modelConfirmed") is True,
                "model_revision": detail.get("modelRevision"),
                "skills": binding.get("skills") or [],
                "tools": binding.get("tools") or [],
                "model_ran": False,
            }, sys.stdout, ensure_ascii=False, indent=2)
            sys.stdout.write("\n")
            return 0
        prompt = args.prompt
        source = None
        if args.source is not None:
            if not args.source.is_file():
                raise RuntimeError(f"Source file not found: {args.source}")
            uploaded, data = client.upload(args.source, session_id)
            source = {
                "upload_ref": uploaded["relative_path"],
                "upload_hash": "sha256:" + hashlib.sha256(data).hexdigest(),
            }
            prompt = (
                prompt
                + "\n\nUse the authenticated session source upload exactly as identified here: "
                + json.dumps(source, ensure_ascii=False, sort_keys=True)
            )
        request_id = args.request_id or "knowledge-task-" + uuid.uuid4().hex
        incomplete = False
        uncertain = False
        recovered = False
        incomplete_detail = None
        try:
            result = client.request(
                "POST",
                f"/api/sessions/{session_id}/chat",
                body={
                    "message": prompt,
                    "requestIdentity": request_id,
                    "model": detail["model"],
                },
            )
        except RuntimeIncompleteError as exc:
            incomplete = True
            incomplete_detail = exc.detail
            result = incomplete_detail
            pin = _persisted_candidate_pin(incomplete_detail)
            if pin is not None:
                recovery_id = "knowledge-read-recovery-" + hashlib.sha256(
                    f"{request_id}:{pin['candidate_ref']}".encode("utf-8")
                ).hexdigest()
                cold_read = client.request(
                    "POST",
                    f"/api/sessions/{session_id}/chat",
                    body={
                        "message": "Read the exact persisted knowledge candidate.",
                        "requestIdentity": recovery_id,
                        "tool_action": {
                            "name": "read_knowledge_candidate",
                            "arguments": pin,
                        },
                    },
                )
                tool_result = cold_read.get("tool_result")
                candidate = (
                    ((tool_result.get("result") or {}).get("candidate"))
                    if isinstance(tool_result, dict) and tool_result.get("ok") is True
                    else None
                )
                if (
                    isinstance(candidate, dict)
                    and candidate.get("candidate_ref") == pin["candidate_ref"]
                    and candidate.get("candidate_hash") == pin["candidate_hash"]
                    and cold_read.get("model_ran") is False
                ):
                    recovered = True
                    incomplete = False
                    result = {
                        "candidate_pin": pin,
                        "model_response": incomplete_detail.get("response"),
                        "cold_read": cold_read,
                    }
        except RuntimeRequestTimeoutError:
            uncertain = True
            result = {
                "code": "CHAT_EXECUTION_UNCERTAIN",
                "message": "Native chat response deadline elapsed; execution outcome is unknown",
                "session_id": session_id,
                "request_id": request_id,
                "retry_safe": False,
            }
        usage = (
            (incomplete_detail.get("response") or {}).get("usage")
            if incomplete_detail is not None
            else result.get("usage")
        )
        binding = task_binding["binding"]
        detail = task_binding["detail"]
        output = {
            "schema_version": "semantier_runtime_harness_cli_result.v1",
            "authenticated": True,
            "user_id": (context.get("user") or {}).get("user_id"),
            "workspace_id": (context.get("user") or {}).get("workspace_id"),
            "organization_id": context.get("organization_id"),
            "session_id": session_id,
            "profile": detail["profile_name"],
            "profile_revision": binding.get("revision"),
            "model": detail.get("model"),
            "model_provider": detail.get("modelProvider"),
            "model_route_source": detail.get("modelRouteSource"),
            "model_confirmed": detail.get("modelConfirmed") is True,
            "model_revision": detail.get("modelRevision"),
            "skills": binding.get("skills") or [],
            "tools": binding.get("tools") or [],
            "model_ran": None if uncertain else (
                isinstance(usage, dict) and int(usage.get("total_tokens") or 0) > 0
            ),
            "usage": usage,
            "source": source,
            "result": result,
        }
        if recovered:
            output.update(
                status="completed",
                completion_mode="deterministic_cold_read_recovery",
                model_turn_status="incomplete",
                retry_safe=False,
            )
        elif incomplete:
            output.update(status="incomplete", retry_safe=False)
        elif uncertain:
            output.update(status="uncertain", retry_safe=False)
        json.dump(output, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 3 if uncertain else (2 if incomplete else 0)
    if args.operation == "form":
        if not args.source.is_file():
            raise RuntimeError(f"Source file not found: {args.source}")
        if args.session:
            session_id = args.session
            client.request("GET", f"/api/sessions/{session_id}")
        else:
            created = client.request("POST", "/sessions", body={"label": args.label})
            session_id = created["sessionKey"]
        uploaded, data = client.upload(args.source, session_id)
        upload_ref = uploaded["relative_path"]
        upload_hash = "sha256:" + hashlib.sha256(data).hexdigest()
        request_id = args.request_id or "knowledge-cli-" + uuid.uuid4().hex
        result = client.request(
            "POST",
            f"/api/sessions/{session_id}/chat",
            body={
                "message": "Form a non-authoritative source-anchored knowledge candidate without graph compilation.",
                "requestIdentity": request_id,
                "tool_action": {
                    "name": "form_knowledge_candidate",
                    "arguments": {"request_id": request_id, "upload_ref": upload_ref, "upload_hash": upload_hash},
                },
            },
        )
    else:
        result = client.request(
            "POST",
            f"/api/sessions/{args.session}/chat",
            body={
                "message": "Read the exact persisted knowledge candidate.",
                "requestIdentity": "knowledge-read-" + uuid.uuid4().hex,
                "tool_action": {
                    "name": "read_knowledge_candidate",
                    "arguments": {"candidate_ref": args.candidate_ref, "candidate_hash": args.candidate_hash},
                },
            },
        )
        session_id = args.session
    tool_result = result.get("tool_result")
    if not isinstance(tool_result, dict) or tool_result.get("ok") is not True:
        raise RuntimeError(
            "Native knowledge tool failed: "
            + json.dumps(tool_result, ensure_ascii=False, sort_keys=True)
        )
    output = {
        "schema_version": "semantier_runtime_harness_cli_result.v1",
        "authenticated": True,
        "user_id": (context.get("user") or {}).get("user_id"),
        "workspace_id": (context.get("user") or {}).get("workspace_id"),
        "organization_id": context.get("organization_id"),
        "session_id": session_id,
        "profile": "knowledge-formation",
        "model_ran": result.get("model_ran", False),
        "result": result,
    }
    json.dump(output, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0
