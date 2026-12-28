"""Owner-bound hosted Next-Prompt adapter. Native storage/content code belongs
to the same portable plugin package, not a separate implementation."""
from __future__ import annotations
import asyncio
from contextlib import closing
from hashlib import sha256
import json
import logging

from services.context_aware_next_prompt import native, exact_anchor_ids, related_assertions, MAX_QUOTE_CHARS, MAX_EVIDENCE

PLUGIN_ID=native.PLUGIN_ID
TTL=native.TTL
_logger=logging.getLogger(__name__)
_tasks=set()

profile_state=native.profile_state
_key=native._key
_current_pair=native._current_pair
claim=native.claim
finish=native.finish
validate_request=native.validate_request
local_rows=native.local_rows
model_messages=native.model_messages
classify_completion=native.classify_completion


def enabled(home: Path) -> bool:
    """Reuse native opt-in and additionally require exact shipped hosted bytes."""
    if not native.native_enabled(home):
        return False
    from agents.runtime_inventory import pinned_next_prompt_renderer
    return pinned_next_prompt_renderer(home / "plugins" / PLUGIN_ID) is not None


def read_rows(context, session_id):
    from agents.sessiondb_dev_selector import open_workspace_session_db
    if not context.authenticated or not context.organization_id or context.membership_status != "active":
        raise PermissionError("Current signed Workspace required")
    with open_workspace_session_db(context, read_only=True) as db:
        conversation = db.get_session(session_id)
        if (not conversation or conversation.get("user_id") != context.user_id
                or conversation.get("source") != "api_server" or conversation.get("ended_at") is not None
                or db.development_session_creation_pending(session_id)):
            raise PermissionError("Current owned Workspace conversation required")
        return db.get_messages(session_id, limit=20, latest=True)


def read_or_dismiss(home,session_id,rows,*,dismiss=None,now=None):
    return native.read_or_dismiss(home,session_id,rows,dismiss=dismiss,now=now,enabled_check=enabled)


def graph_packet(context, resolved, task_text, session_id, request_id):
    """Reuse the exact admitted task owner; select related source facts and project again.

    A missing/ambiguous/stale owner yields recent-only, never global memory.
    """
    if resolved is None:
        return None
    from agents.core_decision_context import _exact_admitted_graph, _core_context_task_ref
    from contracts.knowledge_classification import RuntimeContextDTO
    from contracts.semantic_kernel import Evidence
    from services.runtime_context_transition_service import RuntimeAuthorityResolver
    from services.runtime_context_proposal_provider import RuntimeContextProposalProviderRegistry
    from services.working_context_projection_service import WorkingContextProjectionService
    from storage.ontology_build_store import OntologyBuildStore
    from agents.core_decision_context import ontology_build_store_path

    scope = {"organization_id":context.organization_id, "workspace_id":context.workspace_id}
    actor = RuntimeContextDTO(context.organization_id, context.workspace_id, context.user_id)
    wc = resolved.working_context
    if (wc.organization_id != context.organization_id or wc.workspace_id != context.workspace_id
            or wc.responsibility.responsibility_bearer_id != context.user_id
            or wc.responsibility.delegated_operation != "ADVISE_DECISION"
            or wc.task_goal != task_text):
        return None
    with closing(OntologyBuildStore(ontology_build_store_path(context.workspace_root))) as store:
        authority = RuntimeAuthorityResolver(graph_intent_store=None, ontology_build_store=store,
            runtime_context_store=None, authority_store=None, provider_registry=RuntimeContextProposalProviderRegistry(()))
        graph = _exact_admitted_graph(store, scope, actor, authority, wc.context_graph)
        if graph.ontology != wc.ontology:
            return None
        eligible = wc.selected_assertion_ids
        if wc.qualification is not None:
            # A narrower advisory projection may never drop a required effectiveness check.
            from services.runtime_semantica_reasoning_service import RuntimeSemanticaReasoningService

            if wc.qualification.mode != "EFFECTIVE":
                return None
            checked = RuntimeSemanticaReasoningService(
                build_store=store, authority_resolver=authority,
            ).qualified_facts(working_context=wc, actor_context=actor)
            eligible = tuple(row.assertion_id for row in checked.coverage if row.status == "COVERED")
        anchors = exact_anchor_ids(graph, task_text, eligible_node_ids=wc.selected_node_ids)
        chosen = related_assertions(graph, anchor_ids=anchors, eligible_assertion_ids=eligible)
        if not chosen:
            return None
        projection = WorkingContextProjectionService(build_store=store, authority_resolver=authority,
            runtime_actor_id="agent:context-aware-next-prompt").project_for_reasoning(
            actor_context=actor, context=graph.pin(), task_ref=_core_context_task_ref(session_id, request_id),
            task_goal=task_text, selected_assertion_ids=chosen,
            delegated_operation="ADVISE_DECISION", commitment_mode="CONFIRM", formed_at=graph.world.governance_time,
            qualification=wc.qualification.model_copy(update={"assertion_ids": tuple(sorted(chosen))})
            if wc.qualification else None)
        if (not set(projection.selected_node_ids) <= set(wc.selected_node_ids)
                or not set(projection.evidence) <= set(wc.evidence) or len(projection.evidence) > MAX_EVIDENCE):
            return None
        facts = []
        for pin in projection.evidence:
            evidence = store.get(**scope, artifact_ref=pin.artifact_ref, contract_type=Evidence)
            if not evidence or evidence.pin() != pin or not evidence.selector.exact_quote:
                return None
            facts.append({"pin":pin.model_dump(mode="json"), "source_ref":evidence.source_ref,
                          "quote":evidence.selector.exact_quote[:MAX_QUOTE_CHARS]})
        return {"graph":graph.pin().model_dump(mode="json"), "working_context":projection.pin().model_dump(mode="json"),
                "assertions":[{"id":a.assertion_id,"relation":a.predicate,"subject":a.subject_ref,"object":a.object_ref,
                               "evidence":[p.model_dump(mode="json") for p in a.evidence]}
                              for a in graph.assertions if a.assertion_id in chosen],
                "evidence":facts}


async def _advisory_profile(context, request, grant):
    """Read the same owner-approved model/payer/revision as the foreground turn."""
    from agents.model_gateway.runtime import protected_structured_inference_enabled, start_gateway, stop_gateway
    if protected_structured_inference_enabled():
        import hmac
        import httpx
        from agents.auth_session import VT_SESSION_COOKIE
        from agents.model_gateway.selection import protected_workspace_inference_url
        signed = request.cookies.get(VT_SESSION_COOKIE, "")
        if not signed or not context.session_token_hash or not hmac.compare_digest(
            sha256(signed.encode()).hexdigest(),context.session_token_hash):
            raise PermissionError("Current signed model context required")
        origin = protected_workspace_inference_url()
        async with httpx.AsyncClient(base_url=origin,cookies={VT_SESSION_COOKIE:signed},
            trust_env=False,follow_redirects=False,timeout=httpx.Timeout(25,connect=4)) as client:
            response = await client.get("/api/cloud-provider/model-info",
                params={"model":grant["model"],"account_id":grant["account_id"]},
                headers={"X-Semantier-Organization-Id":context.organization_id})
            response.raise_for_status()
            profile = response.json()
    else:
        from types import SimpleNamespace
        owner = SimpleNamespace(state=SimpleNamespace(model_gateway=None))
        try:
            service = await start_gateway(owner,start_worker=False)
            if service is None:
                raise PermissionError("Current model gateway unavailable")
            actor = await service._actor_for_context(context)
            profile = await service.catalog(actor,grant["model"],account_id=grant["account_id"])
        finally:
            await stop_gateway(owner)
    if not isinstance(profile,dict) or (profile.get("id"),profile.get("account_id"),profile.get("revision")) != (
        grant["model"],grant["account_id"],grant["capability_revision"]):
        raise PermissionError("Current model grant changed")
    return profile


def advisory_body(grant,profile,dialogue,graph):
    from agents.model_gateway.capabilities import managed_chat_request
    # This task is a short advisory completion, not reasoning or tool execution.
    # The existing profile normalizer removes unsupported controls and clamps limits.
    return managed_chat_request({"model":grant["model"],"messages":model_messages(dialogue,graph),
        "max_tokens":192,"temperature":0.2,"enable_thinking":False},
        profile,revision=grant["capability_revision"])


async def _generate_hosted(context, request, session_id, generation, dialogue, graph, grant):
    try:
        from agents.model_gateway.runtime import structured_chat
        if not await asyncio.to_thread(enabled, context.hermes_home):
            return
        current = await asyncio.to_thread(read_rows, context, session_id)
        pair = _current_pair(current)
        if not pair or _key(session_id, pair[1]) != generation:
            return
        profile = await _advisory_profile(context,request,grant)
        body = advisory_body(grant,profile,dialogue,graph)
        # Metadata is read-only; revalidate the exact latest row before sending.
        current = await asyncio.to_thread(read_rows,context,session_id)
        pair = _current_pair(current)
        if not pair or _key(session_id,pair[1]) != generation or not await asyncio.to_thread(enabled,context.hermes_home):
            return
        response = await asyncio.wait_for(structured_chat(
            context, body, generation,
            {"session_id":session_id,"task_id":generation}, account_id=grant["account_id"],
            expected_profile_revision=grant["capability_revision"], request=request), timeout=30)
        suggestion,diagnostic = classify_completion(json.loads(response.body))
        _logger.info("Next-Prompt outcome category=%s finish=%s content_chars=%d reasoning_present=%s",
            diagnostic["category"],diagnostic["finish_reason"],diagnostic["content_chars"],diagnostic["reasoning_present"])
        current = await asyncio.to_thread(read_rows, context, session_id)
        pair = _current_pair(current)
        if not pair or _key(session_id, pair[1]) != generation or not await asyncio.to_thread(enabled, context.hermes_home):
            return
        # Only exact references, never graph excerpts or complete dialogue, retained.
        basis = {"kind":"graph", "graph":graph["graph"],"evidence":[item["pin"] for item in graph["evidence"]]} if graph else {"kind":"recent"}
        await asyncio.to_thread(finish, context.hermes_home, generation, suggestion, basis=basis)
    except Exception as exc:
        _logger.info("Next-Prompt auxiliary unavailable category=%s", type(exc).__name__)
        try:
            await asyncio.to_thread(finish, context.hermes_home, generation, None)
        except Exception:
            pass


async def after_hosted_completion(context, request, session_id, request_id, message, result, grant, resolved_context=None):
    """Called by existing signed Runtime owner, only after native committed message."""
    if not isinstance(message, str) or message.lstrip().startswith("/") or not await asyncio.to_thread(enabled, context.hermes_home):
        return
    if not isinstance(result, dict) or not result.get("choices"):
        return
    rows = await asyncio.to_thread(read_rows, context, session_id)
    pair = _current_pair(rows)
    if not pair:
        return
    human, assistant, dialogue = pair
    metadata = human.get("display_metadata") or human.get("metadata") or {}
    if metadata.get("durable_request_id") != request_id or human["content"] != message:
        return
    if result["choices"][0].get("message", {}).get("content") != assistant["content"]:
        return
    generation = await asyncio.to_thread(claim, context.hermes_home, session_id, assistant)
    if generation is None:
        return
    try:
        graph = await asyncio.to_thread(graph_packet, context, resolved_context, message, session_id, request_id)
    except (ValueError, PermissionError, KeyError):
        graph = None
    job = asyncio.create_task(_generate_hosted(context, request, session_id, generation, dialogue, graph,
        {key:grant[key] for key in ("model","account_id","capability_revision")}))
    _tasks.add(job)
    job.add_done_callback(_tasks.discard)
