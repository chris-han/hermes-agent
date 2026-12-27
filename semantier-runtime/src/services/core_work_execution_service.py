"""One explicitly requested managed-work execution through the public connector."""
from __future__ import annotations

from functools import cached_property
import hashlib
import logging

import base64
import json
from datetime import datetime, timezone
from contextlib import ExitStack, contextmanager
from pathlib import Path
import os
import re
import shutil
import threading
import time
import uuid
import httpx
import yaml

from agents import job_store
from agents.corework_execution import worker_storage_context
from agents.hermes_public_connector import PublicHermesConnector
from agents.task_service import baseline, evidence_owner, read_skill, reserve_native, resolve_task_model
from agents.weixin_pc_connection import WEIXIN_LOGIN_PENDING_STATES, WEIXIN_RUN_TIMEOUT_SECONDS
from agents.weixin_pc_native_login import WEIXIN_LOGIN_TERMINAL_STATES
from services.core_work_service import CoreWorkService, lock


# These bundled integrations require public network access. Managed task
# namespaces intentionally expose only the model socket, and their cold plugin
# loads consume the Gateway readiness window without making those integrations
# usable.
_UNAVAILABLE_TASK_PROVIDERS = frozenset({
    "browser/browser_use",
    "image_gen/deepinfra",
    "video_gen/deepinfra",
})


def weixin_artifact_path(path):
    if (not isinstance(path, str) or not 0 < len(path) <= 512
            or any(part in {"", ".", ".."} for part in path.split("/"))
            or any(character in path for character in ("\\", ":", "\x00"))):
        raise ValueError("Exact FileX path required")
    return path


def configure_profile(profile: Path, route: dict, *, scheduled=False, qualification=False, weixin_connect=False) -> Path:
    """Pin both CLI and its inherited gateway to the same keyless local route."""
    path = profile / 'config.yaml'
    if path.is_symlink():
        raise ValueError('executor configuration symlink refused')
    config = yaml.safe_load(path.read_text()) or {}
    if any(key in config for key in ('model', 'custom_providers', 'fallbacks', 'agent', 'kanban')):
        raise ValueError('unexpected pre-existing model configuration')
    config['model'] = {'default': route['model'], 'provider': route['provider'], 'base_url': route['base_url']}
    config['agent'] = {'disabled_toolsets': ['kanban', 'delegation'] + (['cronjob'] if scheduled else [])}
    if qualification:
        config['updates']={'check':False}
        config.setdefault('plugins', {})['auto_update_check_hours']=0
        config['model']['context_length']=65536
        config['agent'].update(api_max_retries=1,auto_recovery_cycles=0)
        config['models_dev']={'url':route['base_url'].removesuffix('/v1')+'/models-dev.json'}
        # Synthetic qualification catalogue through upstream's supported cache surface.
        catalogue={'custom':{'id':'custom','models':{route['model']:{'id':route['model'],'limit':{'context':65536,'output':4096},'tool_call':True,'attachment':False}}}}
        (profile/'models_dev_cache.json').write_text(json.dumps(catalogue,sort_keys=True))
    if weixin_connect:
        plugins = config.setdefault("plugins", {})
        enabled = plugins.setdefault("enabled", [])
        if "weixin_pc" not in enabled:
            enabled.append("weixin_pc")
        config.setdefault("platform_toolsets", {})["api_server"] = ["weixin_pc"]
        config.setdefault("tools", {})["tool_search"] = {"enabled": "off"}
    plugins = config.setdefault("plugins", {})
    disabled = plugins.get("disabled", [])
    if not isinstance(disabled, list) or any(not isinstance(name, str) for name in disabled):
        raise ValueError("executor plugin disable policy must be a list of names")
    plugins["disabled"] = sorted(set(disabled) | _UNAVAILABLE_TASK_PROVIDERS)
    config['kanban'] = {'dispatch_in_gateway': False}
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    verify_profile(path, route, scheduled=scheduled, qualification=qualification, weixin_connect=weixin_connect)
    guard = profile / 'managed-child-guard'
    guard.mkdir()
    shutil.copyfile(Path(__file__).parents[1] / 'agents/managed_child_guard.py', guard / 'sitecustomize.py')
    return path


def verify_profile(path: Path, route: dict, *, scheduled=False, qualification=False, weixin_connect=False) -> None:
    if path.is_symlink():
        raise ValueError('executor configuration symlink refused')
    config = yaml.safe_load(path.read_text()) or {}
    expected_model={'default':route['model'],'provider':route['provider'],'base_url':route['base_url']}
    expected_agent={'disabled_toolsets':['kanban','delegation']+(['cronjob'] if scheduled else [])}
    if qualification:
        expected_plugins = {
            "auto_update_check_hours": 0,
            "disabled": sorted(_UNAVAILABLE_TASK_PROVIDERS),
        }
        if weixin_connect:
            expected_plugins["enabled"] = ["weixin_pc"]
        if config.get('updates') != {'check': False} or config.get('plugins') != expected_plugins:
            raise ValueError('qualification update checks enabled')
        expected_model['context_length']=65536
        expected_agent.update(api_max_retries=1,auto_recovery_cycles=0)
        if config.get('models_dev')!={'url':route['base_url'].removesuffix('/v1')+'/models-dev.json'}:
            raise ValueError('qualification catalogue route changed')
    if weixin_connect and (
        "weixin_pc" not in (config.get("plugins") or {}).get("enabled", [])
        or (config.get("platform_toolsets") or {}).get("api_server") != ["weixin_pc"]
        or (config.get("tools") or {}).get("tool_search") != {"enabled": "off"}
    ):
        raise ValueError("Weixin PC toolset configuration changed")
    if config.get('model') != expected_model:
        raise ValueError('executor route configuration changed')
    plugin_config = config.get('plugins')
    disabled_plugins = plugin_config.get('disabled') if isinstance(plugin_config, dict) else None
    if (not isinstance(disabled_plugins, list)
            or not _UNAVAILABLE_TASK_PROVIDERS.issubset(disabled_plugins)):
        raise ValueError('executor provider plugin policy changed')
    if any(key in config for key in ('custom_providers', 'fallbacks')):
        raise ValueError('executor fallback configuration refused')
    if config.get('agent') != expected_agent or config.get('kanban') != {'dispatch_in_gateway': False}:
        raise ValueError('executor management policy changed')


def _require_current_weixin_proposal(reservation, round_number):
    """Reject a confirmation after the peer's proposed start has passed."""
    from contracts.meeting_delivery import instant

    draft = reservation.get("weixin_text_drafts", {}).get(str(round_number), {})
    ref = draft.get("counterproposal_effect_ref")
    if ref is None:
        offer = draft.get("meeting_offer")
        if offer and instant(offer["slot"]["start_time"]) <= datetime.now(timezone.utc):
            raise ValueError("The Weixin meeting offer has expired")
        return
    proposal = reservation.get("weixin_meeting_replies", {}).get(ref)
    if not proposal or proposal["intent"] != "counterproposal" or proposal["round"] + 1 != round_number:
        raise PermissionError("The retained Weixin counterproposal changed")
    if instant(proposal["slot"]["start_time"]) <= datetime.now(timezone.utc):
        raise ValueError("The Weixin counterproposal has expired")


_WEIXIN_PLUGIN_SOURCE = Path(__file__).resolve().parents[2] / "semantier-skills/plugins/weixin_pc"

class ManagedWorkExecutionService:
    def __init__(self, *, weixin_connector_for_owner=None, weixin_published_reader=None,
                 hermes_for_home=None, hosted_model_for_owner=None):
        self._weixin_connector_for_owner = weixin_connector_for_owner
        self._weixin_published_reader = weixin_published_reader
        self._hermes_for_home = hermes_for_home or PublicHermesConnector.from_environment
        self._hosted_model_for_owner = hosted_model_for_owner
        self.running = {}
        self.lock = threading.Lock()

    @cached_property
    def core(self):
        # The hosted listener starts before any workspace work is admitted.
        return CoreWorkService()

    def weixin_qr(self, context, work_id, *, resolve_context):
        from fastapi import HTTPException
        import httpx

        if self._weixin_connector_for_owner is None:
            raise HTTPException(503, "Hosted Weixin login unavailable")

        def check_authority():
            if self._key(context, work_id) != self._key(resolve_context(), work_id):
                raise PermissionError("Current Weixin owner scope required")

        try:
            check_authority()
            with self._weixin_connector_for_owner(context) as connector:
                return self.core.read_weixin_login_qr(
                    context, work_id, login=connector.login, check_authority=check_authority,
                )
        except (httpx.HTTPError, RuntimeError):
            raise HTTPException(503, "Hosted Weixin login unavailable") from None

    def approve_weixin(self, context, work_id, *, kind, approval, resolve_context):
        """Retain the exact owner-approved delivery without sending on the request path."""
        from agents.effect_outbox import AtomicEffectOutbox
        from agents.weixin_pc_effect import FILE_EFFECT, TEXT_EFFECT, admit_weixin_effect, weixin_work_effect_scope

        if self._weixin_connector_for_owner is None:
            raise PermissionError("Hosted Weixin connector unavailable")
        fields = {"peer_name", "round"}
        if kind == "text":
            fields.add("text")
        elif kind == "file":
            fields.update({"path", "sha256"})
        else:
            raise ValueError("Unsupported Weixin delivery kind")
        if (not isinstance(approval, dict) or set(approval) != fields
                or type(approval["round"]) is not int or not 1 <= approval["round"] <= 32
                or not isinstance(approval["peer_name"], str) or not 0 < len(approval["peer_name"].strip()) <= 200):
            raise ValueError("Exact Weixin recipient and delivery round required")
        if kind == "text":
            if (not isinstance(approval["text"], str) or not approval["text"].strip()
                    or len(approval["text"].encode()) > 4096):
                raise ValueError("Exact Weixin text required")
            content = {"text": approval["text"]}
        else:
            path, digest = weixin_artifact_path(approval["path"]), approval["sha256"]
            if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Exact FileX SHA-256 required")
            content = {"artifact_ref": path, "filename": path.rsplit("/", 1)[-1], "sha256": digest}

        def check_owner():
            if self._key(context, work_id) != self._key(resolve_context(), work_id):
                raise PermissionError("Current Weixin owner scope required")
            row = self.core._load(context, work_id)
            if (row["input"].get("connector") != "weixin_pc"
                    or not row["input"].get("conversation_id")
                    or (row.get("execution_reservation") or {}).get("state") not in {"reserved", "waiting"}):
                raise PermissionError("An active Weixin conversation turn is required")
            reservation = row["execution_reservation"]
            if reservation["state"] == "waiting" and (
                approval["round"] not in job_store.pending_weixin_approval_rounds(reservation)[kind]
            ):
                raise PermissionError("The approval is outside the retained Weixin wait")
            return row

        work = check_owner()
        reservation = work["execution_reservation"]
        with self._weixin_connector_for_owner(context) as connector:
            if connector.peer is None or connector.login.connection_state(read_token=connector.read_token) != "online":
                raise PermissionError("A connected Weixin peer binding is required")
            peer = connector.peer
            peer_scope = weixin_work_effect_scope(context, work_id, peer)
            label = peer.thread().get("displayName")
            if not isinstance(label, str) or label != approval["peer_name"]:
                raise PermissionError("The selected Weixin peer changed")
            if kind == "file":
                reader = getattr(connector, "read_published", None)
                if reader is None:
                    if (os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") != "1"
                            or not work["input"].get("native_origin")):
                        raise PermissionError("An authorized FileX publication reader is required")
                else:
                    published = reader(content["artifact_ref"])
                    if not isinstance(published, bytes) or not published or hashlib.sha256(published).hexdigest() != content["sha256"]:
                        raise ValueError("Published FileX revision is unavailable or changed")
            start_cursor = None
            if kind == "text" and "weixin_reply_start" not in reservation:
                start_cursor = peer.event_tail()
            outbox = AtomicEffectOutbox(job_store._db_path())
            with lock(context, work_id), outbox._connect() as connection:
                current = check_owner()["execution_reservation"]
                if current.get("run_id") != reservation.get("run_id"):
                    raise PermissionError("The Weixin execution reservation changed")
                draft = current.get(f"weixin_{kind}_drafts", {}).get(str(approval["round"]))
                if not draft or draft.get("peer_scope") != peer_scope:
                    raise PermissionError("The retained Weixin proposal belongs to a different peer binding")
                if {key: draft.get(key) for key in fields} != approval:
                    raise ValueError("Weixin approval does not match the retained proposal")
                if kind == "text":
                    _require_current_weixin_proposal(current, approval["round"])
                identity = admit_weixin_effect(
                    connection, workflow_id=peer_scope,
                    semantic_round=approval["round"], effect_type=TEXT_EFFECT if kind == "text" else FILE_EFFECT,
                    payload={"account_id": peer.account_id, "peer_id": peer.peer_id, **content},
                    authorize=lambda effect: True,  # Signed owner and exact peer checked above.
                )
                job_store.retain_weixin_text_approval(
                    connection, context=context, work_id=work_id,
                    run_id=reservation["run_id"], cursor=start_cursor, approval_round=approval["round"], kind=kind,
                )
            if current["state"] == "waiting":
                check_owner()
                self.core.wake_weixin_approval(context, work_id)
                self._start_weixin_approval_resume(context, work_id, resolve_context=resolve_context)
            return {"effect_ref": identity.effect_id}

    def _start_weixin_approval_resume(self, context, work_id, *, resolve_context):
        """Run retained approved effects using the original work, without a model retry."""
        key = self._key(context, work_id)
        run_id = uuid.uuid4().hex
        claim = self.core.reserve_weixin_approval_resume(context, work_id, run_id=run_id)
        if claim is None:
            return
        cancelled = threading.Event()
        thread = threading.Thread(
            target=worker_storage_context().run,
            args=(self._resume_weixin_approval, context, work_id, run_id, claim, cancelled, resolve_context),
            daemon=True,
        )
        with self.lock:
            self.running[key] = (cancelled, thread)
            try:
                thread.start()
            except Exception:
                self.running.pop(key, None)
                raise

    def _resume_weixin_approval(self, context, work_id, run_id, claim, cancelled, resolve_context):
        key = self._key(context, work_id)
        parked = False

        def check_authority():
            if cancelled.is_set() or self._key(resolve_context(), work_id) != key:
                raise PermissionError("Current Weixin owner scope required")

        try:
            check_authority()
            with lock(context, work_id):
                row = self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
                pending = job_store.pending_weixin_approval_rounds(row["execution_reservation"])
            with self.weixin_task_dispatcher(
                context, work_id, claim=claim, run_id=run_id, check_authority=check_authority,
                cancelled=cancelled,
            ) as dispatch:
                effects = dispatch("read", {})["effects"]
                sent = []
                for kind, rounds in pending.items():
                    for proposal_round in rounds:
                        matches = [
                            effect for effect in effects
                            if effect["kind"] == kind and effect["round"] == proposal_round
                        ]
                        if len(matches) != 1:
                            raise PermissionError("Expected one retained approved Weixin proposal")
                        effect_ref = matches[0]["effect_ref"]
                        if dispatch("send_" + kind, {"effect_ref": effect_ref})["state"] != "provider_accepted":
                            return
                        if kind == "text":
                            sent.append(effect_ref)
            check_authority()
            if not sent:
                instruction, route, skill, body, grant = self._execution_inputs(
                    context, row, continuation_prompt="weixin-file-continuation.md",
                )
                parked = True
                self._execute(context, work_id, run_id, claim, instruction, route, skill["skill_id"], body,
                              cancelled, resolve_context, grant=grant)
                return
            self.core.park_weixin_peer(context, work_id, claim=claim, run_id=run_id, sent_effects=sent)
            parked = True
            self._observe_weixin_peer(context, work_id, run_id, cancelled, check_authority, resolve_context)
        except Exception:
            # The retained outbox remains the authority after an interrupted send.
            pass
        finally:
            try:
                if not parked:
                    job_store.mark_managed_execution_stopped(
                        context=context, work_id=work_id, run_id=run_id, epoch=claim.lease_epoch,
                        process_status="weixin_delivery_pending", reaped=True,
                    )
            finally:
                with self.lock:
                    if self.running.get(key, (None,))[0] is cancelled:
                        self.running.pop(key, None)

    def _observe_weixin_peer(self, context, work_id, run_id, cancelled, check_authority, resolve_context):
        """Observe a retained peer wait independently of the app connection."""
        from agents.durable_event_arbitration import DurableEventInbox
        from agents.effect_outbox import AtomicEffectOutbox
        from agents.weixin_pc_effect import correlate_weixin_reply, weixin_work_effect_scope
        from agents.weixin_pc_reply_consumer import consume_weixin_reply_page

        def retained():
            check_authority()
            row = self.core._load(context, work_id)
            reservation = row["execution_reservation"]
            if reservation.get("run_id") != run_id or reservation.get("state") != "waiting_peer":
                raise PermissionError("The Weixin peer wait changed")
            return reservation

        binding = retained()
        start_cursor = binding.get("weixin_reply_start")
        if start_cursor is None:
            return
        wait_id = binding["weixin_peer_wait"]
        with self._weixin_connector_for_owner(context) as connector:
            if connector.peer is None:
                return
            scope = weixin_work_effect_scope(context, work_id, connector.peer)
            outbox = AtomicEffectOutbox(job_store._db_path())
            effects = [outbox.get(effect_ref) for effect_ref in binding["weixin_sent_effects"]]
            if any(effect is None or effect.workflow_id != scope for effect in effects):
                raise PermissionError("The retained Weixin proposal scope changed")
            ensure_daemon = getattr(connector, "ensure_daemon", None)
            if ensure_daemon is not None:
                check_authority()
                ensure_daemon()
            journal = DurableEventInbox(job_store._db_path())

            def authorize(account, peer, work, generation):
                current = retained()
                return (account, peer, work, generation) == (
                    connector.peer.account_id, connector.peer.peer_id, work_id, scope,
                ) and current.get("weixin_peer_wait") == wait_id

            def retain(connection, reply):
                job_store.retain_weixin_task_reply(
                    connection, context=context, work_id=work_id, run_id=run_id,
                    wait_id=wait_id, reply=correlate_weixin_reply(reply, effects, connector.peer),
                )

            from contracts.meeting_delivery import instant

            deadline = time.monotonic() + 120
            while not cancelled.is_set() and time.monotonic() < deadline:
                reservation = retained()
                until = reservation.get("weixin_observe_until")
                if until and instant(until) <= datetime.now(timezone.utc):
                    return
                if (job_store.matching_weixin_peer_reply(reservation) is not None
                        and self.core.wake_weixin_peer(context, work_id)):
                    break
                try:
                    if connector.login.connection_state(read_token=connector.read_token) == "online":
                        consume_weixin_reply_page(
                            connector.peer, journal=journal, work_id=work_id, binding_generation=scope,
                            start_after=start_cursor, authorize=authorize, retain_reply=retain,
                        )
                except httpx.TransportError:
                    # An interrupted acknowledgement can follow a committed inbox transaction.
                    pass
                check_authority()
                if self.core.wake_weixin_peer(context, work_id):
                    break
                cancelled.wait(2)
            else:
                return
        check_authority()
        self._start_execution(context, work_id, resolve_context=resolve_context, after_peer=True)

    @contextmanager
    def weixin_task_dispatcher(self, context, work_id, *, claim, run_id, check_authority, cancelled):
        """Resolve the same private account for task connection and owner QR reads."""
        if self._weixin_connector_for_owner is None:
            raise PermissionError("Hosted Weixin connector unavailable")
        check_authority()
        with self._weixin_connector_for_owner(context) as connector:
            dispatch = self.core.bind_weixin_connection(
                context, work_id, claim=claim, run_id=run_id, check_authority=check_authority,
                ensure_daemon=connector.ensure_daemon, login=connector.login,
                read_token=connector.read_token, wait=cancelled.wait,
            )

            def validate_claim():
                check_authority()
                with lock(context, work_id):
                    return self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)

            def read_published(reference):
                row = validate_claim() or {}
                if self._weixin_published_reader is not None:
                    return self._weixin_published_reader(context, reference)
                if (os.environ.get("SEMANTIER_FILEX_HOSTED_VFS") == "1"
                        and row.get("input", {}).get("native_origin")):
                    from services.filex_mount_control import managed_work_mount, read_mounted_file

                    with managed_work_mount(context, work_id, run_id, claim, cancelled=cancelled) as mount:
                        data = read_mounted_file(mount[0], weixin_artifact_path(reference))
                        validate_claim()
                        return data
                reader = getattr(connector, "read_published", None)
                if reader is None:
                    raise PermissionError("An authorized FileX publication reader is required")
                return reader(reference)

            def dispatch_and_wait(operation, args):
                meeting_offer = None
                if operation == "prepare_meeting":
                    from contracts.meeting_delivery import instant, slot
                    from prompts.loader import load_repo_prompt
                    from zoneinfo import ZoneInfo

                    if (not isinstance(args, dict) or set(args) != {"title", "location", "slot"}
                            or any(not isinstance(value, str) for value in args.values())
                            or any(not 0 < len(args[key].strip()) <= 240
                                   or any(ord(char) < 32 for char in args[key]) for key in ("title", "location"))
                            or not 0 < len(args["slot"]) <= 512):
                        raise ValueError("An exact Weixin meeting purpose, location and slot are required")
                    proposed = slot(json.loads(args["slot"]))
                    start, end = instant(proposed["start_time"]), instant(proposed["end_time"])
                    if start <= datetime.now(timezone.utc):
                        raise ValueError("The Weixin meeting offer has expired")
                    zone = ZoneInfo(proposed["timezone"])
                    meeting_offer = {"title": args["title"], "location": args["location"], "slot": proposed}
                    template = load_repo_prompt("tasks/weixin-initial-offer.md", allowed_namespace="tasks")
                    args = {"round": "1", "text": template.text.format(
                        title=meeting_offer["title"], location=meeting_offer["location"],
                        start=start.astimezone(zone).isoformat(), end=end.astimezone(zone).isoformat(),
                        timezone=proposed["timezone"],
                    ).strip()}
                    operation = "prepare_text"
                if operation in {"prepare_text", "prepare_file"}:
                    from agents.effect_outbox import AtomicEffectOutbox
                    from agents.weixin_pc_effect import FILE_EFFECT, TEXT_EFFECT, weixin_work_effect_scope

                    kind = "file" if operation == "prepare_file" else "text"
                    field = "path" if kind == "file" else "text"
                    if (connector.peer is None or not isinstance(args, dict) or set(args) != {"round", field}
                            or not isinstance(args["round"], str) or not re.fullmatch(r"[1-9]|[12][0-9]|3[0-2]", args["round"])
                            or not isinstance(args[field], str) or not args[field].strip()
                            or len(args[field].encode()) > 4096):
                        raise ValueError("A bounded Weixin proposal and round are required")
                    validate_claim()
                    if connector.login.connection_state(read_token=connector.read_token) != "online":
                        return {"state": "connection_required"}
                    label = connector.peer.thread().get("displayName")
                    if not isinstance(label, str) or not label.strip() or len(label) > 200:
                        raise PermissionError("A confirmed Weixin peer is required")
                    draft = {"round": int(args["round"]), "peer_name": label,
                             "peer_scope": weixin_work_effect_scope(context, work_id, connector.peer)}
                    if kind == "file":
                        path = weixin_artifact_path(args["path"])
                        published = read_published(path)
                        if not isinstance(published, bytes) or not published:
                            raise ValueError("Published FileX revision unavailable")
                        digest = hashlib.sha256(published).hexdigest()
                        draft.update(path=path, sha256=digest)
                        content = {"artifact_ref": path, "filename": path.rsplit("/", 1)[-1], "sha256": digest}
                    else:
                        draft["text"] = args["text"]
                        if meeting_offer is not None:
                            draft["meeting_offer"] = meeting_offer
                        content = {"text": draft["text"]}
                    check_authority()
                    with lock(context, work_id):
                        self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
                        job_store.retain_weixin_text_draft(
                            context=context, work_id=work_id, run_id=run_id, claim=claim, draft=draft,
                            **({"kind": "file"} if kind == "file" else {}),
                        )

                    scope = weixin_work_effect_scope(context, work_id, connector.peer)
                    outbox = AtomicEffectOutbox(job_store._db_path())
                    effect_type = FILE_EFFECT if kind == "file" else TEXT_EFFECT
                    expected = {
                        "account_id": connector.peer.account_id,
                        "peer_id": connector.peer.peer_id, **content,
                    }
                    deadline = time.monotonic() + 45
                    while not cancelled.is_set():
                        validate_claim()
                        matching_round = [
                            item for item in outbox.list_effects(workflow_id=scope, effect_type=effect_type)
                            if item.semantic_round == draft["round"]
                        ]
                        if matching_round:
                            if len(matching_round) != 1 or json.loads(matching_round[0].canonical_payload) != expected:
                                raise PermissionError("Weixin approval differs from the retained draft")
                            result = dispatch_and_wait("send_" + kind, {"effect_ref": matching_round[0].effect_id})
                            return {**result, "round": draft["round"]}
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            return {"state": "awaiting_owner_approval", "round": draft["round"]}
                        cancelled.wait(min(remaining, 0.5))
                    raise PermissionError("Managed execution was cancelled")
                if operation == "record_meeting_reply":
                    from agents.effect_outbox import AtomicEffectOutbox
                    from agents.weixin_pc_effect import TEXT_EFFECT, weixin_work_effect_scope
                    from contracts.meeting_delivery import slot

                    if (connector.peer is None or not isinstance(args, dict)
                            or set(args) != {"effect_ref", "message_id", "interpretation"}
                            or any(not isinstance(value, str) for value in args.values())
                            or not re.fullmatch(r"effect_[0-9a-f]{32}", args["effect_ref"])
                            or not 0 < len(args["message_id"]) <= 256 or len(args["interpretation"]) > 2048):
                        raise ValueError("Exact Weixin meeting reply references required")
                    simple_intents = ("accept", "decline", "clarification", "unavailable")
                    supplied = args["interpretation"]
                    interpretation = {"intent": supplied} if supplied in simple_intents else json.loads(supplied)
                    if not isinstance(interpretation, dict):
                        raise ValueError("A structured Weixin meeting reply is required")
                    intent = interpretation.get("intent")
                    if intent == "counterproposal":
                        if (set(interpretation) != {"intent", "slot", "location", "tentative"}
                                or type(interpretation["tentative"]) is not bool
                                or not isinstance(interpretation["location"], str)
                                or not 0 < len(interpretation["location"].strip()) <= 240
                                or len(interpretation["location"].splitlines()) != 1):
                            raise ValueError("A counterproposal requires an exact slot and location")
                        interpretation = {**interpretation, "slot": slot(interpretation["slot"])}
                    elif (intent not in simple_intents
                          or set(interpretation) != {"intent"}):
                        raise ValueError("Unsupported Weixin meeting reply interpretation")
                    validate_claim()
                    scope = weixin_work_effect_scope(context, work_id, connector.peer)
                    outbox = AtomicEffectOutbox(job_store._db_path())
                    effect = outbox.get(args["effect_ref"])
                    if (effect is None or effect.workflow_id != scope
                            or effect.effect_type != TEXT_EFFECT or effect.state != "COMPLETED"):
                        raise PermissionError("The exact accepted Weixin proposal is required")
                    draft = None
                    next_round = effect.semantic_round + 1
                    if intent == "counterproposal" and next_round <= 32:
                        from prompts.loader import load_repo_prompt
                        from zoneinfo import ZoneInfo
                        from contracts.meeting_delivery import instant

                        proposal = validate_claim()["execution_reservation"].get("weixin_text_drafts", {}).get(
                            str(effect.semantic_round),
                        )
                        if not proposal or proposal.get("peer_scope") != scope:
                            raise PermissionError("The original Weixin proposal is unavailable")
                        proposed = interpretation["slot"]
                        zone = ZoneInfo(proposed["timezone"])
                        start = instant(proposed["start_time"])
                        if start <= datetime.now(timezone.utc):
                            raise ValueError("The Weixin counterproposal has expired")
                        local_start = start.astimezone(zone).isoformat()
                        local_end = instant(proposed["end_time"]).astimezone(zone).isoformat()
                        draft_prompt = load_repo_prompt(
                            "tasks/weixin-counterproposal-confirmation.md", allowed_namespace="tasks",
                        )
                        text = draft_prompt.text.format(
                            start=local_start, end=local_end, timezone=proposed["timezone"],
                            location=interpretation["location"],
                        ).strip()
                        draft = {"round": next_round, "peer_name": proposal["peer_name"],
                                 "peer_scope": scope, "text": text, "counterproposal_review": {
                                     "original_text": json.loads(effect.canonical_payload)["text"],
                                 }}
                    with lock(context, work_id), job_store._connect() as connection:
                        check_authority()
                        self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
                        evidence = job_store.retain_weixin_meeting_reply(
                            connection, context=context, work_id=work_id, claim=claim, run_id=run_id,
                            effect_ref=effect.effect_id, message_id=args["message_id"],
                            interpretation=interpretation, confirmation_draft=draft,
                            accepted_proposal=json.loads(effect.canonical_payload)["text"],
                        )
                    if draft:
                        return {"state": "awaiting_owner_approval", "reply": evidence, "round": next_round}
                    return {"state": "peer_evidence_retained", "reply": evidence}
                if operation == "read":
                    from agents.effect_outbox import AtomicEffectOutbox
                    from agents.weixin_pc_effect import FILE_EFFECT, TEXT_EFFECT, correlate_weixin_reply, weixin_work_effect_scope

                    if args != {} or connector.peer is None:
                        raise PermissionError("A bound Weixin peer is required")
                    validate_claim()
                    scope = weixin_work_effect_scope(context, work_id, connector.peer)
                    outbox = AtomicEffectOutbox(job_store._db_path())
                    effects = [
                        effect for kind in (TEXT_EFFECT, FILE_EFFECT)
                        for effect in outbox.list_effects(workflow_id=scope, effect_type=kind)
                    ]
                    row = validate_claim() or {}
                    reservation = row.get("execution_reservation", {})
                    start_cursor = reservation.get("weixin_reply_start")
                    replies = None
                    completed_text = {
                        effect.effect_id: effect for effect in effects
                        if effect.effect_type == TEXT_EFFECT and effect.state == "COMPLETED"
                    }
                    sent = reservation.get("weixin_sent_effects", [])
                    if sent and sent[-1] not in completed_text:
                        raise PermissionError("The retained Weixin proposal scope changed")
                    current_reply = job_store.matching_weixin_peer_reply(reservation)
                    if current_reply is not None:
                        replies = reservation.get("weixin_replies", [])[-2:]
                    elif start_cursor is not None and completed_text:
                        from agents.durable_event_arbitration import DurableEventInbox
                        from agents.weixin_pc_reply_consumer import consume_weixin_reply_page

                        if connector.login.connection_state(read_token=connector.read_token) != "online":
                            return {"state": "connection_required"}

                        def authorize_reply(account, peer, work, generation):
                            active = validate_claim()["execution_reservation"]
                            return (account, peer, work, generation) == (
                                connector.peer.account_id, connector.peer.peer_id, work_id, scope,
                            ) and active.get("weixin_reply_start") == start_cursor

                        def retain_reply(connection, reply):
                            job_store.retain_weixin_task_reply(
                                connection, context=context, work_id=work_id, claim=claim,
                                run_id=run_id, reply=correlate_weixin_reply(reply, effects, connector.peer),
                            )

                        consume_weixin_reply_page(
                            connector.peer, journal=DurableEventInbox(job_store._db_path()),
                            work_id=work_id, binding_generation=scope, start_after=start_cursor,
                            authorize=authorize_reply, retain_reply=retain_reply,
                        )
                        reservation = validate_claim()["execution_reservation"]
                        replies = reservation.get("weixin_replies", [])[-2:]
                        current_reply = job_store.matching_weixin_peer_reply(reservation)
                    proposal = None
                    if sent:
                        effect = completed_text[sent[-1]]
                        proposal = {
                            "effect_ref": effect.effect_id,
                            "round": effect.semantic_round,
                            "text": json.loads(effect.canonical_payload)["text"],
                        }
                    return {"effects": [
                        {"effect_ref": effect.effect_id, "round": effect.semantic_round, "state": effect.state,
                         "kind": "file" if effect.effect_type == FILE_EFFECT else "text"}
                        for effect in sorted(effects, key=lambda item: item.semantic_round)[:64]
                    ], **({"current_proposal": proposal} if proposal is not None else {}),
                        **({"replies": replies, "current_reply": current_reply} if replies is not None else {})}
                if operation in {"send_text", "send_file", "reconcile"}:
                    from agents.effect_outbox import AtomicEffectOutbox
                    from agents.weixin_pc_effect import (
                        FILE_EFFECT, TEXT_EFFECT, dispatch_weixin_file, dispatch_weixin_text, weixin_work_effect_scope,
                    )

                    if connector.peer is None or not isinstance(args, dict) or set(args) != {"effect_ref"}:
                        raise PermissionError("An approved Weixin delivery effect is required")
                    effect_ref = args["effect_ref"]
                    if not isinstance(effect_ref, str) or not re.fullmatch(r"effect_[0-9a-f]{32}", effect_ref):
                        raise PermissionError("An approved Weixin delivery effect is required")
                    validate_claim()
                    scope = weixin_work_effect_scope(context, work_id, connector.peer)

                    def authorize(effect):
                        if effect.workflow_id != scope:
                            return False
                        row = validate_claim() or {}
                        if (operation == "send_text" and effect.effect_type == TEXT_EFFECT
                                and effect.state == "READY"):
                            _require_current_weixin_proposal(
                                row.get("execution_reservation", {}), effect.semantic_round,
                            )
                        return connector.login.connection_state(read_token=connector.read_token) == "online"

                    outbox = AtomicEffectOutbox(job_store._db_path())
                    effect = outbox.get(effect_ref)
                    if effect is None or effect.workflow_id != scope:
                        raise PermissionError("Current Weixin effect authorization required")
                    use_file = operation == "send_file" or (
                        operation == "reconcile" and effect.effect_type == FILE_EFFECT
                    )
                    dispatch_effect = dispatch_weixin_file if use_file else dispatch_weixin_text
                    effect_args = {"outbox": outbox, "effect_id": effect_ref, "authorize": authorize}
                    if use_file:
                        effect_args["read_published"] = read_published
                    reconcile_only = operation == "reconcile"
                    receipt = dispatch_effect(connector.peer, **effect_args, reconcile_only=reconcile_only)
                    if not reconcile_only:
                        deadline = time.monotonic() + 25
                        while receipt is None and time.monotonic() < deadline and not cancelled.wait(.5):
                            receipt = dispatch_effect(connector.peer, **effect_args, reconcile_only=True)
                    return {"state": receipt.delivery_state if receipt is not None else "pending",
                            "effect_ref": effect_ref}
                if operation == "peer_lookup":
                    if (not isinstance(args, dict) or set(args) != {"name"}
                            or not isinstance(args["name"], str) or not 0 < len(args["name"].strip()) <= 200):
                        raise PermissionError("A bounded Weixin recipient search is required")
                    validate_claim()
                    if connector.login.connection_state(read_token=connector.read_token) != "online":
                        return {"state": "connection_required"}
                    if connector.peer is not None:
                        thread = connector.peer.thread()
                        label = thread.get("displayName")
                        query = args["name"].strip().casefold()
                        if (isinstance(label, str)
                                and (label.strip().casefold() == query or connector.peer.peer_id.casefold() == query)):
                            validate_claim()
                            return {"state": "matched", "display_name": label, "peer_id": connector.peer.peer_id}
                    match = connector.login.find_saved_peer(args["name"], read_token=connector.read_token)
                    validate_claim()
                    if connector.peer is None or match["state"] != "found":
                        return match
                    if match["peer_id"] == connector.peer.peer_id:
                        return {**match, "state": "matched"}
                    return {"state": "selection_required"}
                result = dispatch(operation, args)
                if result["state"] not in WEIXIN_LOGIN_PENDING_STATES:
                    return result
                state = self._await_weixin_login(
                    context, work_id, claim=claim, run_id=run_id,
                    check_authority=check_authority, cancelled=cancelled,
                )
                return result if state is None else {"state": state}

            yield dispatch_and_wait

    def _weixin_pending_delivery(self, context, work_id, *, claim, run_id, check_authority):
        from agents.effect_outbox import AtomicEffectOutbox, COMPLETED
        from agents.weixin_pc_effect import FILE_EFFECT, TEXT_EFFECT, weixin_work_effect_scope

        check_authority()
        with lock(context, work_id):
            row = self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
        reservation = row["execution_reservation"]
        draft_rounds = {draft["round"] for draft in reservation.get("weixin_text_drafts", {}).values()}
        if draft_rounds - set(reservation.get("weixin_approved_text_rounds", [])):
            return "weixin_approval_pending", []
        file_rounds = {draft["round"] for draft in reservation.get("weixin_file_drafts", {}).values()}
        if file_rounds - set(reservation.get("weixin_approved_file_rounds", [])):
            return "weixin_approval_pending", []

        with self._weixin_connector_for_owner(context) as connector:
            if connector.peer is None:
                return None, []
            scope = weixin_work_effect_scope(context, work_id, connector.peer)
            outbox = AtomicEffectOutbox(job_store._db_path())
            effects = [
                effect for kind in (TEXT_EFFECT, FILE_EFFECT)
                for effect in outbox.list_effects(workflow_id=scope, effect_type=kind)
            ]
        if any(effect.state != COMPLETED for effect in effects):
            return "weixin_delivery_pending", []
        sent = [
            effect.effect_id for effect in sorted(effects, key=lambda item: item.semantic_round)
            if effect.effect_type == TEXT_EFFECT
        ]
        if sent and not any(
            reply.get("delivery_effect_ref") == sent[-1]
            for reply in reservation.get("weixin_replies", [])
        ):
            return "weixin_peer_pending", sent
        return None, []

    def _await_weixin_login(self, context, work_id, *, claim, run_id, check_authority, cancelled):
        from agents.weixin_pc_connection import await_task_login

        def current_attempt():
            check_authority()
            with lock(context, work_id):
                row = self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
                return row["execution_reservation"].get("weixin_login_operation")

        operation_id = current_attempt()
        if operation_id is None:
            return None
        with self._weixin_connector_for_owner(context) as connector:
            state = await_task_login(
                current_attempt=current_attempt, login=connector.login,
                read_token=connector.read_token, cancelled=cancelled,
            )

        if state == "online":
            check_authority()
            self.core.retain_weixin_login_attempt(
                context, work_id, claim=claim, run_id=run_id, operation_id=operation_id, online=True,
            )
        return state

    @staticmethod
    def _key(context, work_id):
        return (context.organization_id, context.workspace_id, context.user_id, work_id)

    def submit(self, context, work_id, *, resolve_context, schedule_version=None):
        current = self.core.get(context, work_id)
        if current.get('schedule') and schedule_version is None:
            from agents.durable_responsibility import DurableResponsibilityError
            raise DurableResponsibilityError('use scheduled-work run-now')
        if 'execution' in current:
            if current["execution"].get("state") in {"uncertain", "stopped"}:
                row = self.core._load(context, work_id)
                _, record = self.core._bind(context, row)
                if self.core._recoverable_weixin_reply(row, record):
                    return self._start_execution(context, work_id, resolve_context=resolve_context, after_peer=True)
            if current["execution"].get("state") == "waiting_peer":
                row = self.core._load(context, work_id)
                reservation = row["execution_reservation"]
                if reservation.get("state") == "waiting_peer":
                    if job_store.matching_weixin_peer_reply(reservation) is not None:
                        self.core.wake_weixin_peer(context, work_id)
                        return self._start_execution(context, work_id, resolve_context=resolve_context, after_peer=True)
                    if self._weixin_connector_for_owner is not None:
                        self._restart_weixin_observation(context, work_id, reservation["run_id"], resolve_context)
            return current
        return self._start_execution(
            context, work_id, resolve_context=resolve_context, schedule_version=schedule_version,
        )

    def recover_weixin_waits(self, *, resolve_context, after=""):
        """Reattach bounded parked waits using the worker's live owner context."""
        from agents.corework_execution import scheduler_storage

        context = resolve_context()
        with scheduler_storage(context, workspace=True):
            work_ids = job_store.list_recoverable_weixin_waits(context, after=after)
            for work_id in work_ids:
                try:
                    self.submit(context, work_id, resolve_context=resolve_context)
                except (KeyError, PermissionError, ValueError):
                    continue
        return work_ids[-1] if work_ids else ""

    def _restart_weixin_observation(self, context, work_id, run_id, resolve_context):
        """Reattach a signed retry to the parked wait without launching a model."""
        key = self._key(context, work_id)
        cancelled = threading.Event()

        def check_authority():
            if cancelled.is_set() or self._key(resolve_context(), work_id) != key:
                raise PermissionError("Weixin observation authority changed")

        def observe():
            try:
                self._observe_weixin_peer(context, work_id, run_id, cancelled, check_authority, resolve_context)
            except (PermissionError, KeyError, httpx.TransportError):
                # A stale request or unavailable transport leaves the durable wait intact.
                pass
            finally:
                with self.lock:
                    if self.running.get(key, (None,))[0] is cancelled:
                        self.running.pop(key, None)

        with self.lock:
            if key in self.running:
                return
            thread = threading.Thread(target=worker_storage_context().run, args=(observe,), daemon=True)
            self.running[key] = (cancelled, thread)
            try:
                thread.start()
            except Exception:
                self.running.pop(key, None)
                raise

    def _execution_inputs(self, context, row, *, continuation_prompt=None):
        from agents.managed_model_grant import ordinary_core_chat_work
        from agents.model_gateway.task_authority import split_inference

        work = row["input"]
        weixin = work.get("connector") == "weixin_pc"
        if weixin and self._weixin_connector_for_owner is None:
            raise PermissionError("Hosted Weixin connector unavailable")
        instruction = work.get('instruction')
        if not isinstance(instruction, str) or not instruction.strip() or len(instruction.encode()) > 32768:
            raise ValueError('work input requires instruction (maximum 32768 bytes)')
        if weixin:
            from contracts.meeting_delivery import instant
            from prompts.loader import load_repo_prompt

            anchor = load_repo_prompt("tasks/weixin-time-anchor.md", allowed_namespace="tasks")
            submitted_at = instant(row["created_at"]).isoformat()
            instruction += "\n\n" + anchor.text.format(submitted_at_utc=submitted_at)
        grant = None
        hosted_core_chat = split_inference() and ordinary_core_chat_work(work)
        if hosted_core_chat:
            if self._hosted_model_for_owner is None:
                raise PermissionError("Protected Core Chat model grant unavailable")
            tasks = context.workspace_root / "tasks"
            if (tasks.resolve() != tasks or not tasks.is_dir() or not os.access(tasks, os.W_OK | os.X_OK)):
                raise PermissionError("Current managed task workspace unavailable")
        if self._hosted_model_for_owner is not None and (
            hosted_core_chat or (weixin and os.environ.get("SEMANTIER_MANAGED_PRIVATE_MODEL") == "1")
        ):
            grant = self._hosted_model_for_owner(context, row["id"])
        route = grant.route if grant is not None else resolve_task_model(context)
        model_binding = grant.binding if grant is not None else None
        retained_skill = row["execution_reservation"]["skill"] if continuation_prompt is not None else None
        if grant is not None and weixin:
            skill_pin = "repo:semantier-skills/plugins/weixin_pc/SKILL.md"
            skill_id = "weixin-pc"
            body = (_WEIXIN_PLUGIN_SOURCE / "SKILL.md").read_bytes()
        elif grant is not None:
            skill_pin = "repo:src/prompts/tasks/task-runtime-skill.md"
            skill_id = "task-runtime"
            body = (Path(__file__).parents[1] / "prompts/tasks/task-runtime-skill.md").read_bytes()
        else:
            skill_pin = retained_skill["pin"] if retained_skill is not None else baseline(context)
            skill_id, body = read_skill(context, skill_pin)
        skill = {'pin': skill_pin, 'skill_id': skill_id, 'sha256': hashlib.sha256(body).hexdigest()}
        if continuation_prompt is not None:
            from prompts.loader import load_repo_prompt

            if row["execution_reservation"].get("model_binding") != model_binding:
                raise PermissionError("The retained model assignment changed")
            if retained_skill != skill:
                raise PermissionError("The retained execution skill changed")
            continuation = load_repo_prompt("tasks/" + continuation_prompt, allowed_namespace="tasks")
            instruction = instruction + "\n\n" + continuation.text
        return instruction, route, skill, body, grant

    def _start_execution(self, context, work_id, *, resolve_context, schedule_version=None, after_peer=False):
        row = self.core._load(context, work_id)
        continuation = None
        if after_peer:
            reservation = row["execution_reservation"]
            continuation = "weixin-peer-continuation.md"
            if any(reply.get("agreement") for reply in reservation.get("weixin_meeting_replies", {}).values()):
                continuation = "weixin-tender-pack-resume.md"
        instruction, route, skill, body, grant = self._execution_inputs(
            context, row, continuation_prompt=continuation,
        )
        run_id = uuid.uuid4().hex
        if after_peer:
            claim = self.core.reserve_weixin_approval_resume(context, work_id, run_id=run_id, after_peer=True)
        else:
            claim = self.core.reserve_execution(
                context, work_id, run_id=run_id, schedule_version=schedule_version, skill=skill,
                model_binding=grant.binding if grant is not None else None,
            )
        if claim is None:
            return self.core.get(context, work_id)
        cancelled = threading.Event()
        thread = threading.Thread(
            target=worker_storage_context().run,
            args=(self._execute, context, work_id, run_id, claim, instruction, route,
                  skill["skill_id"], body, cancelled, resolve_context, schedule_version is not None, grant),
            daemon=True,
        )
        key = self._key(context, work_id)
        with self.lock:
            self.running[key] = (cancelled, thread)
        try:
            thread.start()
        except Exception:
            with self.lock:
                if self.running.get(key, (None,))[0] is cancelled:
                    self.running.pop(key, None)
            raise
        return self.core.get(context, work_id)

    def stop(self, context, work_id, *, timeout=6):
        key = self._key(context, work_id)
        with self.lock:
            entry = self.running.get(key)
        if entry:
            entry[0].set()
            entry[1].join(timeout)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            row = self.core._load(context, work_id)
            reservation = row.get('execution_reservation') or {}
            if reservation.get('state') in {'stopped', 'completed'}:
                operation = reservation.get("weixin_login_operation")
                if (reservation["state"] == "stopped" and operation
                        and not reservation.get("weixin_login_online")
                        and row["input"].get("connector") == "weixin_pc"):
                    if self._weixin_connector_for_owner is None:
                        return False
                    try:
                        with self._weixin_connector_for_owner(context) as connector:
                            status = connector.login.cancel(operation)
                    except (httpx.HTTPError, OSError, RuntimeError, ValueError):
                        return False
                    return status.state in WEIXIN_LOGIN_TERMINAL_STATES
                return True
            time.sleep(.05)
        return False

    def shutdown(self):
        with self.lock:
            entries = list(self.running.values())
        for event, _ in entries:
            event.set()
        for _, thread in entries:
            thread.join(6)

    def _execute(self, context, work_id, run_id, claim, instruction, route, skill_id, body, cancelled, resolve_context, scheduled=False, grant=None):
        from services.fact_revalidation import verify_reservation

        finished = threading.Event()
        key = self._key(context, work_id)
        process_status = 'launch_not_confirmed'
        failure_stage = 'scratch'
        reaped = False
        committed = False
        def check_authority():
            if cancelled.is_set():
                raise PermissionError("Managed execution was cancelled")
            current = resolve_context()
            if self._key(current, work_id) != key or (grant is None and resolve_task_model(current) != route):
                raise PermissionError('execution authority or route changed')
            return current
        @contextmanager
        def launch_guard():
            nonlocal failure_stage
            failure_stage = 'launch_authority'
            current = check_authority()
            failure_stage = 'launch_model_grant'
            if grant is not None and self._hosted_model_for_owner(current, work_id) != grant:
                raise PermissionError("Managed model grant changed")
            failure_stage = 'launch_work_claim'
            with lock(context, work_id):
                if cancelled.is_set():
                    raise RuntimeError('execution cancelled before launch')
                verify_profile(config_path, route, scheduled=scheduled, qualification=qualification, weixin_connect=weixin_connect)
                verify_reservation(self.core, context, work_id, claim, run_id)
                failure_stage = 'native_run'
                yield
        def watch():
            while not finished.wait(.1):
                try:
                    check_authority()
                    with lock(context, work_id):
                        self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
                except Exception:
                    cancelled.set()
                    return
        watcher = None
        work = self.core._load(context, work_id)
        work_input = work["input"]
        chat_progress = bool(work_input.get("conversation_id"))
        weixin_connect = work_input.get("connector") == "weixin_pc"
        private_model = grant is not None or os.environ.get("SEMANTIER_MANAGED_PRIVATE_MODEL") == "1"
        scheduled = scheduled or chat_progress
        qualification=chat_progress and bool(os.environ.get('SEMANTIER_CHAT_QUALIFICATION_HTTP_LIMITS'))
        def progress(event):
            if not chat_progress:
                return
            event=dict(event)
            if isinstance(event.get('timestamp'),(int,float)):
                event['source_timestamp_ms']=event['timestamp']
                event['timestamp']=datetime.fromtimestamp(event['timestamp']/1000,timezone.utc).isoformat()
            with lock(context, work_id):
                self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)
                with job_store._connect() as conn:
                    row = conn.execute('SELECT payload_json FROM semantier_jobs WHERE user_id=%s AND workspace_id=%s AND job_id=%s FOR UPDATE',
                        (context.user_id,context.workspace_id,work_id)).fetchone()
                    payload = json.loads(row['payload_json'])
                    events = payload.setdefault('progress_events', [])
                    if len(json.dumps(events).encode()) + len(json.dumps(event).encode()) > 1048576:
                        raise ValueError('conversation progress limit reached')
                    events.append(event)
                    conn.execute('UPDATE semantier_jobs SET payload_json=%s WHERE user_id=%s AND workspace_id=%s AND job_id=%s',
                        (json.dumps(payload,sort_keys=True),context.user_id,context.workspace_id,work_id))
        try:
            root = context.workspace_root / 'tasks' / ('work-' + run_id)
            root.mkdir(parents=True, exist_ok=False)
            workspace = root / 'files'; workspace.mkdir()
            profile = root / 'executor'; profile.mkdir()
            failure_stage = 'profile'
            connector = self._hermes_for_home(home=profile)
            connector.install(plugin_source=Path(__file__).parents[1] / 'plugins/hermes_public_observer', skill_id=skill_id, body=body,
                              observer=os.environ.get('SEMANTIER_TASK_MONITORING', 'on') != 'off', observer_optional=True)
            if weixin_connect:
                shutil.copytree(_WEIXIN_PLUGIN_SOURCE, profile / "plugins/weixin_pc", ignore=shutil.ignore_patterns("__pycache__"))
            if private_model:
                provider = profile / "plugins/model-providers/custom"
                provider.mkdir(parents=True)
                shutil.copyfile(Path(__file__).parents[1] / "agents/managed_model_provider.py", provider / "__init__.py")
            config_path = configure_profile(
                profile, route, scheduled=scheduled, qualification=qualification,
                weixin_connect=weixin_connect,
            )
            timeout = WEIXIN_RUN_TIMEOUT_SECONDS if weixin_connect else 120
            billing_receipts = []
            with ExitStack() as resources:
                failure_stage = 'model_relay'
                if private_model:
                    from agents.managed_model_socket import serve_managed_model_socket

                    def authorize_model():
                        current = check_authority()
                        if grant is not None and self._hosted_model_for_owner(current, work_id) != grant:
                            raise PermissionError("Managed model grant changed")
                        with lock(context, work_id):
                            self.core.validate_execution(context, work_id, claim=claim, run_id=run_id)

                    def retain_model_start():
                        try:
                            authorize_model()
                            with lock(context, work_id):
                                job_store.retain_managed_model_start(
                                    context=context, work_id=work_id, claim=claim, run_id=run_id,
                                )
                        except Exception:
                            # Missing evidence must not turn a running attempt into a
                            # false start receipt or veto its separately verified result.
                            logging.getLogger(__name__).warning(
                                "Bound managed execution start could not be retained",
                            )

                    resources.enter_context(serve_managed_model_socket(
                        profile, route, authorize=authorize_model, storage_context=worker_storage_context(),
                        grant=grant, run_id=run_id, work_id=work_id, receipts=billing_receipts,
                        weixin_connect=weixin_connect, core_chat=chat_progress,
                        on_first_model_acceptance=retain_model_start,
                    ))
                if weixin_connect:
                    failure_stage = 'weixin_connector'
                    from agents.weixin_pc_task_socket import serve_task_connect

                    dispatch = resources.enter_context(self.weixin_task_dispatcher(
                        context, work_id, claim=claim, run_id=run_id,
                        check_authority=check_authority, cancelled=cancelled,
                    ))
                    resources.enter_context(serve_task_connect(
                        profile, dispatch, storage_context=worker_storage_context(),
                        cancelled=cancelled,
                    ))
                synced_files = None
                if weixin_connect and private_model and work_input.get("native_origin"):
                    failure_stage = 'filex_lease'
                    from services.filex_mount_control import managed_work_mount

                    synced_files = resources.enter_context(managed_work_mount(
                        context, work_id, run_id, claim, cancelled=cancelled,
                    ))
                    if synced_files is not None:
                        from prompts.loader import load_repo_prompt

                        files = load_repo_prompt("tasks/weixin-workspace-files.md", allowed_namespace="tasks")
                        instruction += "\n\n" + files.text.format(synced_files=synced_files[1])
                        if job_store.matching_weixin_peer_reply(work.get("execution_reservation", {})) is not None:
                            tender = load_repo_prompt("tasks/weixin-tender-pack.md", allowed_namespace="tasks")
                            instruction += "\n\n" + tender.text
                # The connector drains stdout on its own thread.
                failure_stage = 'native_prelaunch'
                with lock(context, work_id):
                    verify_reservation(self.core, context, work_id, claim, run_id)
                progress_storage = worker_storage_context()
                # FileX checks the claim during setup. Start polling before the native launch.
                authority_watcher = threading.Thread(target=worker_storage_context().run, args=(watch,), daemon=True)
                authority_watcher.start()
                watcher = authority_watcher
                run = connector.run(query=instruction, run_id=run_id, provider_args=('--provider', route['provider'], '--model', route['model'], '--base-url', route['base_url']), timeout=timeout, cancel=cancelled, on_event=(lambda event: progress_storage.run(progress, event)) if chat_progress else None, workspace=workspace, isolate=True, reserve=reserve_native, launch_guard=launch_guard, readonly_overlays=(config_path, profile / 'managed-child-guard/sitecustomize.py'), pinned_route=route, http_limits=json.loads(os.environ['SEMANTIER_CHAT_QUALIFICATION_HTTP_LIMITS']) if chat_progress and os.environ.get('SEMANTIER_CHAT_QUALIFICATION_HTTP_LIMITS') else None, weixin_connect=weixin_connect, private_model=private_model,
                    core_chat=chat_progress, **({"synced_files": synced_files} if synced_files is not None else {}))
            reaped = True
            process_status = run.status
            failure_stage = 'commit'
            if run.status == 'completed':
                if cancelled.is_set():
                    process_status = 'cancelled'
                elif run.returncode != 0:
                    process_status = 'native_exit_nonzero'
                elif run.result is None:
                    process_status = 'native_result_missing'
                if process_status != 'completed':
                    logging.getLogger(__name__).warning(
                        'Managed native run produced no committable result (status=%s, exit_code=%s, elapsed_seconds=%.2f)',
                        process_status, run.returncode, run.elapsed_seconds,
                    )
            if process_status == 'completed':
                result = {'run_id': run_id, 'native_result': run.result, 'returncode': run.returncode,
                          'stdout_base64': base64.b64encode(run.stdout).decode(),
                          'stderr_base64': base64.b64encode(run.stderr).decode(),
                          'gaps': list(run.gaps), 'monitoring': {'status': 'unavailable', 'reason': 'optional observation not part of terminal commit'}}
                if grant is not None:
                    if not billing_receipts:
                        process_status = "managed_model_receipt_unavailable"
                        return
                    result["billing_receipts"] = billing_receipts
                if weixin_connect:
                    login_state = self._await_weixin_login(
                        context, work_id, claim=claim, run_id=run_id,
                        check_authority=check_authority, cancelled=cancelled,
                    )
                    if login_state is not None:
                        if login_state != "online":
                            process_status = "weixin_login_" + login_state
                            return
                        result["weixin_connection"] = login_state
                    pending, sent = self._weixin_pending_delivery(
                        context, work_id, claim=claim, run_id=run_id, check_authority=check_authority,
                    )
                    if pending == "weixin_approval_pending":
                        check_authority()
                        if self.core.park_weixin_approval(context, work_id, claim=claim, run_id=run_id):
                            committed = True
                            return
                        pending, sent = self._weixin_pending_delivery(
                            context, work_id, claim=claim, run_id=run_id, check_authority=check_authority,
                        )
                    if pending == "weixin_peer_pending":
                        check_authority()
                        finished.set()
                        if watcher:
                            watcher.join(2)
                            watcher = None
                        self.core.park_weixin_peer(
                            context, work_id, claim=claim, run_id=run_id, sent_effects=sent,
                        )
                        committed = True
                        self._observe_weixin_peer(context, work_id, run_id, cancelled, check_authority, resolve_context)
                        return
                    if pending is not None:
                        process_status = pending
                        return
                check_authority()
                self.core.finish_execution(context, work_id, claim=claim, run_id=run_id, result=result)
                committed = True
                process_status = 'completed'
                # Optional monitoring is not result authority and cannot veto completion.
                store = None
                try:
                    check_authority()
                    store, evidence = evidence_owner()
                    monitoring = connector.attach(service=evidence, context=context, run=run, profile_id='work-' + run_id)
                    job_store.record_managed_execution_monitoring(context=context, work_id=work_id,
                        run_id=run_id, epoch=claim.lease_epoch, monitoring=monitoring)
                except Exception:
                    pass
                finally:
                    if store: store.close()
        except Exception as exc:
            logging.getLogger(__name__).warning(
                'Managed work ended without a committed result (stage=%s, error=%s)',
                failure_stage, type(exc).__name__,
            )
            process_status = 'uncertain'
        finally:
            finished.set()
            if watcher: watcher.join(2)
            if not committed:
                try:
                    job_store.mark_managed_execution_stopped(context=context, work_id=work_id, run_id=run_id, epoch=claim.lease_epoch, process_status=process_status, reaped=reaped)
                except Exception:
                    pass  # A durable reservation remains; uncertainty never redispatches.
            with self.lock:
                if self.running.get(key, (None,))[0] is cancelled:
                    self.running.pop(key, None)
