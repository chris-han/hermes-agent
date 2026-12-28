"""Sanitized Semantier Model Provider profiles. Metadata never grants authority."""
from datetime import datetime, timezone
import json
from copy import deepcopy
from functools import lru_cache
from types import SimpleNamespace
from fastapi import HTTPException
from contracts.model_gateway import (OPENAI_RESPONSES, OPENAI_RESPONSES_USAGE_PINS,
    OPENAI_RESPONSES_ASTRA_MODEL, OPENAI_RESPONSES_ASTRA_USAGE_PINS, canonical_hash)

CAPABILITIES = {'tools':'supports_function_calling', 'vision':'supports_vision',
    'reasoning':'supports_reasoning', 'stream':'supports_streaming',
    'structured_output':'supports_response_schema'}
LIMITS = ('context_window', 'max_output_tokens')
OVERRIDES = frozenset((*LIMITS, *CAPABILITIES, 'reasoning_controls'))


def validate_overrides(value):
    if value is None:
        return
    if not isinstance(value, dict) or set(value)-OVERRIDES:
        raise ValueError('unsupported capability profile fields')
    for key, item in value.items():
        if item is None:
            continue
        if key == 'reasoning_controls':
            if not isinstance(item, list) or any(v != 'enable_thinking' for v in item) or len(item) > 1:
                raise ValueError('unsupported declared reasoning controls')
        elif key in LIMITS:
            if type(item) is not int or not 1 <= item <= 10000000:
                raise ValueError('positive bounded capability limit required')
        elif type(item) is not bool:
            raise ValueError('capabilities must be boolean or null')


def _positive(value):
    return value if type(value) is int and value > 0 else None


def project_profile(deployment, native):
    # Current deployment/physical ownership is checked by admission before this
    # projection. Cache only immutable metadata inputs, never actor authority.
    fields = ('organization_id', 'deployment_id', 'alias', 'provider', 'protocol',
              'capability_profile', 'capabilities', 'revision', 'config_fingerprint',
              'account_id', 'currency', 'funding')
    declared = {key: getattr(deployment, key) for key in fields}
    if getattr(deployment, 'normalizer_version', None) in {OPENAI_RESPONSES_USAGE_PINS[0], OPENAI_RESPONSES_ASTRA_USAGE_PINS[0]}:
        declared['native_protocol'] = OPENAI_RESPONSES
    names = ('context_window', 'max_input_tokens', 'max_output_tokens',
             *CAPABILITIES.values(), 'supported_openai_params')
    info = {key: value for key, value in (native.get('model_info') or {}).items() if key in names}
    return deepcopy(_resolved_profile(json.dumps(declared, sort_keys=True), json.dumps(info, sort_keys=True)))


@lru_cache(maxsize=512)
def _resolved_profile(declared, native_info):
    return _project_profile(SimpleNamespace(**json.loads(declared)), {'model_info': json.loads(native_info)})


def _project_profile(deployment, native):
    info = native.get('model_info') or {}
    override = deployment.capability_profile or {}
    sources = {}
    limits = {}
    for key, native_keys in {'context_window':('context_window',),
                             'max_output_tokens':('max_output_tokens',)}.items():
        candidates = [_positive(info.get(k)) for k in native_keys]
        candidates.append(_positive(override.get(key)))
        limits[key] = (None if key in override and override[key] is None
                       else min((v for v in candidates if v is not None), default=None))
        sources[key] = ('deployment_unknown' if key in override and override[key] is None else
                        'deployment+verified_native' if _positive(override.get(key)) and any(_positive(info.get(k)) for k in native_keys)
                        else 'deployment' if _positive(override.get(key)) else 'verified_native' if limits[key] else 'unknown')
    input_limit = _positive(info.get('max_input_tokens'))
    sources['max_input_tokens'] = 'verified_native' if input_limit else 'unknown'
    caps = {}
    for key, native_key in CAPABILITIES.items():
        value = info.get(native_key)
        if key == 'stream' and value is None and 'stream' in (info.get('supported_openai_params') or []):
            value = True
        value = value if type(value) is bool else None
        approved = override.get(key)
        # The existing deployment capability tuple is an upper bound, never a guessed native ability.
        if key not in deployment.capabilities or approved is False or value is False:
            caps[key] = False
        elif key in override and approved is None:
            caps[key] = None
        else:
            caps[key] = approved if type(approved) is bool else value
        sources[key] = ('deployment' if key not in deployment.capabilities or type(approved) is bool else
                        'deployment_unknown' if key in override else 'verified_native' if value is not None else 'unknown')
    # Optional capabilities not represented by legacy tuples remain unknown, rather than false.
    for key in ('vision','reasoning','structured_output'):
        if key not in deployment.capabilities and key not in override:
            caps[key] = None
            sources[key] = 'unknown'
    core = {'id':deployment.alias, 'label':deployment.alias, 'provider_display':deployment.provider,
        'transport':'semantier-cloud', 'protocol':deployment.protocol,
        'deployment_revision':deployment.revision, **limits, 'max_input_tokens':input_limit, 'capabilities':caps,
        'request_parameters':{'output':'max_tokens', 'reasoning_controls':list(override.get('reasoning_controls') or [])}, 'sources':sources}
    if getattr(deployment, 'native_protocol', None) == OPENAI_RESPONSES:
        core['native_protocol'] = OPENAI_RESPONSES
        if caps['reasoning'] is True:
            core['request_parameters']['reasoning_controls'] = ['reasoning_effort']
    revision = canonical_hash({'profile':core,'binding':deployment.config_fingerprint})
    return {**core, 'account_id':deployment.account_id,'currency':deployment.currency,'funding':deployment.funding, 'revision':revision, 'resolved_at':datetime.now(timezone.utc).isoformat(),
        'access':'authorized', 'configured':True, 'readiness':'checked_at_dispatch',
        'unknown_reason':'metadata_not_declared' if any(v is None for v in (*limits.values(),*caps.values())) else None}


def _prompt_bound(body):
    prompt = {k: body[k] for k in ("messages", "tools", "response_format") if k in body}
    return len(json.dumps(prompt, ensure_ascii=False).encode()) + 64 * len(body["messages"])


def managed_chat_request(body: dict, profile: dict, *, revision: str) -> dict:
    """Fit a worker request to the current gateway offer without changing its assignment."""
    if (profile.get("configured") is False or profile.get("access", "authorized") != "authorized"
            or profile.get("offer_state", "PUBLISHED") != "PUBLISHED"
            or profile.get("protocol", "chat") not in {"chat", "chat_completions", "openai_chat_completions"}
            or not revision or profile.get("revision") != revision):
        raise PermissionError("Managed model offer unavailable or changed")
    for field in LIMITS:
        if not _positive(profile.get(field)):
            raise ValueError("Managed model limits unavailable")
    if profile.get("max_input_tokens") is not None and not _positive(profile["max_input_tokens"]):
        raise ValueError("Invalid managed model input limit")
    caps = profile.get("capabilities", {})
    parameters = profile.get("request_parameters")
    if (not isinstance(caps, dict) or any(v is not None and type(v) is not bool for v in caps.values())
            or not isinstance(parameters, dict) or parameters.get("output") not in {"max_tokens", "max_completion_tokens"}):
        raise ValueError("Invalid managed model capabilities")
    messages = body.get("messages")
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError("Managed model messages required")
    request = dict(body)
    if caps.get("tools") is not True:
        for field in ("tools", "tool_choice", "parallel_tool_calls"):
            request.pop(field, None)
    if caps.get("structured_output") is not True:
        request.pop("response_format", None)
    if caps.get("stream") is not True:
        request["stream"] = False
        request.pop("stream_options", None)
    controls = parameters.get("reasoning_controls", []) if caps.get("reasoning") is True else []
    if not isinstance(controls, list):
        raise ValueError("Invalid reasoning controls")
    if body.get('reasoning_effort') == 'max' and (
            profile.get('id') != OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/')
            or profile.get('native_protocol') != OPENAI_RESPONSES or 'reasoning_effort' not in controls):
        raise ValueError('Astra max must not be silently removed or routed as Chat')
    for field in ("reasoning_effort", "enable_thinking"):
        if field not in controls:
            request.pop(field, None)
    if caps.get("reasoning") is not True:
        request["messages"] = [
            {k: v for k, v in msg.items() if k not in {"reasoning", "reasoning_content", "reasoning_details"}}
            if msg.get("role") == "assistant" else msg for msg in messages
        ]
    cap = request.pop("max_completion_tokens", request.pop("max_tokens", None))
    if cap is not None and not _positive(cap):
        raise ValueError("Invalid managed model output limit")
    available = min(profile["max_output_tokens"], profile["context_window"] - _prompt_bound(request))
    if available < 1:
        raise ValueError("Managed model context exhausted")
    request[parameters["output"]] = min(cap or available, available)
    # Reuse the server's strict validation of capabilities, vision and input limits.
    normalized = {**profile, "capabilities": {key: caps.get(key) for key in CAPABILITIES},
                  "request_parameters": {**parameters, "reasoning_controls": controls}}
    try:
        validate_profile_request(request, normalized, expected_revision=revision)
    except HTTPException as error:
        raise ValueError(error.detail) from None
    return request


def validate_profile_request(body, profile, expected_revision=None):
    if expected_revision is not None and expected_revision != profile['revision']:
        raise HTTPException(409, 'cloud_profile_revision_changed; resolve before a new request')
    strict = expected_revision is not None
    cap = body.get('max_completion_tokens', body.get('max_tokens'))
    output = profile['max_output_tokens']
    if cap > (output if output is not None else 32768):
        raise HTTPException(422, 'output exceeds deployment profile')
    if strict and (output is None or profile['context_window'] is None):
        raise HTTPException(422, 'cloud context/output limits unknown; approved profile required')
    requested = {'tools':bool(body.get('tools') or body.get('tool_choice') or body.get('parallel_tool_calls')),
        'stream':body.get('stream',False), 'reasoning':any(k in body for k in ('reasoning_effort','enable_thinking')),
        'structured_output':'response_format' in body,
        'vision':any(isinstance(m.get('content'),list) and any(isinstance(c,dict) and c.get('type') in {'image_url','input_image'} for c in m['content']) for m in body['messages'] if isinstance(m,dict))}
    for key, used in requested.items():
        state = profile['capabilities'][key]
        if used and (state is False or (strict and state is not True)):
            raise HTTPException(422, 'unsupported or unknown capability: '+key)
    if requested['reasoning'] and strict:
        declared = profile['request_parameters']['reasoning_controls']
        if any(k in body and k not in declared for k in ('reasoning_effort','enable_thinking')):
            raise HTTPException(422, 'reasoning controls not declared for this profile')
    context = profile['context_window']
    if context:
        # Conservative UTF-8 byte upper bound, including tools, framing and output reserve.
        prompt_bound = _prompt_bound(body)
        if profile.get('max_input_tokens') and prompt_bound > profile['max_input_tokens']:
            raise HTTPException(422, 'request exceeds conservative input budget')
        upper_bound = prompt_bound + cap
        if upper_bound > context:
            raise HTTPException(422, 'request exceeds conservative context budget')


def validate_sol_responses_request(body, *, structured_output=False):
    _validate_responses_request(body, structured_output=structured_output, efforts={'low','medium','high','xhigh'},
                                label='GPT-6.1 Sol')


def validate_astra_responses_request(body, *, structured_output=False):
    if (body.get('reasoning_effort') != 'max' or 'max_completion_tokens' not in body
            or set(body) - {'model','messages','max_completion_tokens','stream','reasoning_effort','response_format'}
            or not structured_output or body.get('response_format') is None
            or not isinstance(body.get('messages'), list) or not body['messages']
            or any(not isinstance(m, dict) or set(m) != {'role','content'}
                   or m['role'] not in {'system','developer','user','assistant'} or not m['content'] for m in body['messages'])
            or not messages_have_bounded_text_content(body['messages'])
            or type(body.get('max_completion_tokens')) is not int or body['max_completion_tokens'] <= 0):
        raise HTTPException(422, 'exact Astra max bounded text structured Responses required')
    _validate_responses_request(body, structured_output=True, efforts={'max'}, label='GPT-6.3 Astra')


def _validate_responses_request(body, *, structured_output, efforts, label):
    allowed = {'model', 'messages', 'max_tokens', 'max_completion_tokens', 'stream',
               'tools', 'tool_choice', 'parallel_tool_calls', 'reasoning_effort'}
    response_format = body.get('response_format')
    if structured_output is True and response_format is not None:
        schema = response_format.get('json_schema') if isinstance(response_format, dict) else None
        valid = response_format == {'type': 'json_object'} or (
            isinstance(response_format, dict) and set(response_format) == {'type', 'json_schema'}
            and response_format['type'] == 'json_schema' and isinstance(schema, dict)
            and {'name', 'schema'} <= set(schema) <= {'name', 'schema', 'strict', 'description'}
            and isinstance(schema['name'], str) and 0 < len(schema['name']) <= 64
            and isinstance(schema['schema'], dict)
            and ('strict' not in schema or type(schema['strict']) is bool)
            and ('description' not in schema or isinstance(schema['description'], str))
        )
        temperature = body.get('temperature')
        if not valid or (temperature is not None and (type(temperature) not in (int, float) or temperature != 0)):
            raise HTTPException(422, 'unsupported '+label+' structured Responses request')
        # Structured producers express a zero sampling preference; native reasoning
        # Responses does not accept this parameter. Other temperatures remain invalid.
        allowed |= {'response_format', 'temperature'}
    tools = body.get('tools', [])
    if (any(key not in allowed and value is not None for key, value in body.items())
            or body.get('stream')
            or body.get('reasoning_effort', 'medium') not in efforts
            or not isinstance(tools, list)
            or any(not isinstance(tool, dict) or tool.get('type') != 'function'
                   for tool in tools)):
        raise HTTPException(422, 'unsupported '+label+' Responses request')


def messages_have_bounded_text_content(messages):
    """Preserve old plain-content accounting; recognize strict text-part requests."""
    has_parts = any(isinstance(message, dict) and isinstance(message.get('content'), list)
                    for message in messages)
    if not has_parts:
        return all(isinstance(message, dict)
                   and (message.get('content') is None or isinstance(message.get('content'), str))
                   for message in messages)
    # A list-bearing request is newly eligible only when every message has a
    # known text-only shape. Extra/empty/unknown/other-media attributes keep
    # the prior conservative path, including in a sibling string message.
    for message in messages:
        if (not isinstance(message, dict) or set(message) != {'role', 'content'}
                or message['role'] not in ('system', 'developer', 'user', 'assistant')):
            return False
        content = message['content']
        if isinstance(content, str):
            if not content:
                return False
        elif not (isinstance(content, list) and content and all(
                isinstance(part, dict) and set(part) == {'type', 'text'}
                and part['type'] == 'text'
                and isinstance(part['text'], str) and bool(part['text'])
                for part in content)):
            return False
    return True


def astra_responses_input_bound(body):
    # Native SDK adds a message envelope and input_text labels; the additional
    # per-part and per-request allowance is deliberately conservative.
    parts = sum(len(m['content']) if isinstance(m.get('content'), list) else 1 for m in body['messages'])
    return len(json.dumps(body, ensure_ascii=False).encode()) + 64 * len(body['messages']) + 64 * parts + 512


def task_token_reservation_bound(body,profile):
    """Reuse the existing conservative text framing bound; refuse unknown hard cases."""
    if not profile.get('context_window') or not profile.get('max_output_tokens'):
        return None
    if body.get('reasoning_effort') == 'max':
        if (profile.get('id') != OPENAI_RESPONSES_ASTRA_MODEL.removeprefix('openai/')
                or profile.get('native_protocol') != OPENAI_RESPONSES
                or profile.get('capabilities', {}).get('reasoning') is not True
                or profile.get('request_parameters', {}).get('reasoning_controls') != ['reasoning_effort']
                or not messages_have_bounded_text_content(body['messages'])):
            return None
        cap = body.get('max_completion_tokens')
        if type(cap) is not int or not 0 < cap <= profile['max_output_tokens']:
            return None
        input_bound = astra_responses_input_bound(body)
        if profile.get('max_input_tokens') is not None and input_bound > profile['max_input_tokens']:
            return None
        bound = input_bound + cap
        return bound if bound <= profile['context_window'] else None
    if 'reasoning_effort' in body:
        return None
    reasoning = profile['capabilities']['reasoning']
    if reasoning is False:
        if 'enable_thinking' in body:
            return None
    elif (reasoning is not True or body.get('enable_thinking') is not False
          or 'enable_thinking' not in profile['request_parameters']['reasoning_controls']):
        return None
    if not messages_have_bounded_text_content(body['messages']):
        return None
    cap=body.get('max_completion_tokens',body.get('max_tokens'))
    bound=len(json.dumps(body,ensure_ascii=False).encode())+64*len(body['messages'])+cap
    return bound if bound<=profile['context_window'] else None
