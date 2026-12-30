"""Interactive native ticket upgrade and passive availability in one current chat."""
from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import time
from pathlib import Path

from starlette.websockets import WebSocketDisconnect

from gateway.session_authorities import authority_for_profile_id, owner_scope
from gateway.session_contract import SessionRef
from gateway.session_controls import AuthorityConnection
from hermes_state_runtime import RuntimeStoreError

from .assets import MODEL_ID, MODEL_LABEL, model_root
from .authority import Chat
from .service import VoiceService
from .preflight import serve_preflight
from .settings import selection_ready, serve_catalog
from .stream import VoiceStream

log = logging.getLogger(__name__)


def effective_language(locale, preference):
    if preference in ("en", "zh"):
        return preference
    if preference != "follow-ui":
        return None
    language = re.split("[-_]", locale.lower(), maxsplit=1)[0]
    return language if language in ("en", "zh") else None


def _settings():
    from tools.voice_live import LOCAL_DUPLEX_MODE, _voice_section, voice_chat_mode, voice_input_mode

    voice = _voice_section()
    if voice_chat_mode(voice) != LOCAL_DUPLEX_MODE or voice_input_mode(voice) != "conversation":
        raise PermissionError("local voice conversation not selected")
    value = voice.get("local_duplex_language", "follow-ui")
    if value not in ("follow-ui", "zh", "en"):
        raise PermissionError("unknown voice language preference")
    return value


def _message(text):
    if not isinstance(text, str) or not 0 < len(text) <= 2048:
        raise ValueError("invalid control message")
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("invalid control message")
    return value


def _watch(message, authority):
    from hermes_cli.profiles import profile_matches_home

    fields = {"type", "epoch", "profile", "session", "locale"}
    if (set(message) != fields or message["type"] != "voice.watch"
            or not all(isinstance(x, str) and x for x in message.values())
            or not re.fullmatch(r"[0-9a-f-]{36}", message["epoch"])
            or not profile_matches_home(message["profile"], Path(authority.profile_id))):
        raise PermissionError("wrong Desktop scope")
    return {k: message[k] for k in ("profile", "session", "epoch")}


class Availability:
    """Only emit ready after the model and authorized session agree."""

    def __init__(self, stream, locale, instance):
        self.stream = stream
        self.locale = locale
        self.instance = instance
        self.preference = self.language = None
        self.sent = self.next = 0.
        self.last = None
        self.version = None
        self.ending = False
        self.post_task = self.post_capture = None
        self.end_receipt = None
        self.next_post_heartbeat = 0.

    async def refresh(self, *, force=False):
        from hermes_cli.config import get_config_path

        now = time.monotonic()
        if now < self.next and not force:
            return
        self.next = now + .75
        stream = self.stream
        stream.chat.verify()
        stat = get_config_path().stat()
        version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if force or self.version != version:
            self.preference = await asyncio.to_thread(_settings)
            if not stream.epoch:
                stream.voice = await asyncio.to_thread(selection_ready, stream.service.root)
            self.version = version
        language = effective_language(self.locale, self.preference)
        reason = stream.service.status(stream.client)
        model_availability = stream.service.model_availability
        if reason == "ready" and model_availability != "available":
            reason = "unsupported" if model_availability == "unavailable" else "starting"
        if reason == "ready" and not stream.voice:
            reason = "unsupported"
        if not language:
            reason = "language"
        if stream.epoch and (reason != "ready" or self.language != language):
            await stream.stop()
            # No resumption (including audio already queued in the browser)
            # can cross this boundary, even on a same-frame resource recovery.
            await stream.event("ended", reason=reason)
        self.language = language
        preparation = getattr(stream.service, "preparation", None) if reason == "starting" else None
        status = (reason, self.preference, language, model_availability, preparation)
        if force or status != self.last or now - self.sent >= 3:
            await stream.event("status", ready=reason == "ready", reason=reason, model=MODEL_ID,
                               instance=self.instance, preference=self.preference, language=language,
                               modelAvailability=model_availability, preparation=preparation,
                               inputHz=16000, outputHz=48000, displayName=MODEL_LABEL)
            self.sent, self.last = now, status

    async def handle(self, message):
        stream = self.stream
        if message.get("bytes") is not None:
            await stream.audio(message["bytes"])
        else:
            control = _message(message.get("text"))
            if control.get("type") == "voice.start":
                await self.refresh(force=True)
                if self.last[0] != "ready":
                    raise PermissionError("voice unavailable")
            if control.get("type") == "voice.end":
                epoch, started_at = stream.epoch, stream.started_at
                started_tick, policy = stream.started_tick, stream.capture_state
                capture = await stream.control(control, self.language)
                ended_at, ended_tick = stream.ended_at, stream.ended_tick
                if started_at is not None and (not math.isfinite(started_at) or not 0 < started_at <= ended_at):
                    # Wall clock may move backward; preserve actual End time
                    # and monotonic duration without inventing a Start time.
                    started_at = None
                duration_ms = (ended_tick - started_tick) // 1000000 if (
                    started_tick is not None and ended_tick >= started_tick) else None
                self.ending = True
                self.end_receipt = (epoch, ended_at, started_at, duration_ms)
                busy = capture is not None and getattr(stream.service, "_post_capture", None) is not None
                if busy:
                    capture.clear()
                    capture = None
                self.post_capture = capture
                if capture:
                    status = "pending"
                    stream.service._post_capture = capture
                    self.post_task = asyncio.create_task(self.transcribe(capture, ended_at, started_at, duration_ms))
                else:
                    from gateway.session_runtime_workers import tracked_write
                    status = "busy" if busy else "disabled" if policy == "disabled" else "unavailable"
                    result = {"status": status, "segments": [], "partial": status == "unavailable"}
                    await tracked_write(stream.chat.owner, lambda:
                        stream.chat.dialogue_history.save_transcript(epoch, ended_at, result,
                            started_at=started_at, duration_ms=duration_ms))
                await stream.event("ended", reason="user", transcriptionState=status)
                return
            await stream.control(control, self.language)

    async def transcribe(self, capture, ended_at, started_at=None, duration_ms=None):
        """The local voice lease has ended; only a verified scoped text receipt remains."""
        from gateway.session_runtime_workers import tracked_write
        from .post_route import configured
        worker_started = False
        try:
            try:
                _, route = await asyncio.to_thread(configured)
            except (ValueError, OSError, RuntimeError, ImportError):
                route = None
            self.stream.chat.verify()
            if capture.cancelled.is_set():
                return None
            worker_started = True
            worker = asyncio.create_task(asyncio.to_thread(capture.transcribe, route))
            try:
                result = await asyncio.shield(worker)
            except asyncio.CancelledError:
                capture.cancelled.set()
                await asyncio.gather(worker, return_exceptions=True)
                raise
            if capture.cancelled.is_set():
                return None
            return await tracked_write(self.stream.chat.owner, lambda:
                self.stream.chat.dialogue_history.save_transcript(capture.epoch, ended_at, result,
                    started_at=started_at, duration_ms=duration_ms)
                if not capture.cancelled.is_set() else None)
        finally:
            if not worker_started:
                capture.clear()
            if getattr(self.stream.service, "_post_capture", None) is capture:
                self.stream.service._post_capture = None

    async def serve(self):
        ws = self.stream.ws
        reader = None
        try:
            while True:
                if not self.ending:
                    await self.refresh()
                elif not self.post_task:
                    return
                else:
                    self.stream.chat.verify()
                reader = reader or asyncio.create_task(ws.receive())
                # A terminal result must not wait for
                # another 80 ms microphone block. Apply any already received
                # onset, user stop or disconnect first on this same loop.
                self.stream.writer.reap()
                waiting = {reader}
                if self.post_task:
                    waiting.add(self.post_task)
                if self.stream.writer.task:
                    waiting.add(self.stream.writer.task)
                if self.stream.pending:
                    waiting.add(self.stream.pending)
                done, _ = await asyncio.wait(waiting, timeout=.75, return_when=asyncio.FIRST_COMPLETED)
                self.stream.writer.reap()
                if reader not in done:
                    if self.post_task and self.post_task in done:
                        result = self.post_task.result()
                        await self.stream.event("transcriptionComplete", status=result["status"] if result else "cancelled")
                        return
                    if self.ending and time.monotonic() >= self.next_post_heartbeat:
                        self.next_post_heartbeat = time.monotonic() + 3
                        await self.stream.event("transcribing")
                    elif done:
                        await self.stream.flush()
                    continue
                message = reader.result()
                reader = None
                if message["type"] == "websocket.disconnect":
                    return
                if self.ending:
                    raise ValueError("native session already ended")
                await self.handle(message)
        finally:
            if self.post_capture:
                self.post_capture.cancelled.set()
                settled = None
                if self.post_task:
                    if not self.post_task.done():
                        self.post_task.cancel()
                    settled, = await asyncio.gather(self.post_task, return_exceptions=True)
                self.post_capture.clear()
                if getattr(self.stream.service, "_post_capture", None) is self.post_capture:
                    self.stream.service._post_capture = None
                if self.end_receipt and (settled is None or isinstance(settled, asyncio.CancelledError)):
                    # Explicit End succeeded and the live lease is already off.
                    # Keep a status-only record if the ordinary Chat authority
                    # still permits it, never replacing a concurrently saved result.
                    try:
                        from gateway.session_runtime_workers import tracked_write
                        chat = self.stream.chat
                        chat.verify()
                        epoch, ended_at, started_at, duration_ms = self.end_receipt
                        await tracked_write(chat.owner, lambda: chat.dialogue_history.save_transcript(
                            epoch, ended_at, {"status": "cancelled", "segments": [], "partial": True},
                            started_at=started_at, duration_ms=duration_ms, preserve_existing=True))
                    except (PermissionError, RuntimeStoreError, OSError, ValueError) as exc:
                        log.warning("Native voice End receipt unavailable (%s)", type(exc).__name__)
            if reader:
                reader.cancel()
                await asyncio.gather(reader, return_exceptions=True)


async def _serve(runner, ws, connection):
    owner = connection.authority
    hello = _message(await asyncio.wait_for(ws.receive_text(), timeout=8))
    if hello.get("type") == "voice.catalog":
        await serve_catalog(runner, ws, connection, hello)
        return
    if hello.get("type") == "voice.preflight":
        await serve_preflight(runner, ws, connection, hello, _settings, effective_language, native_service)
        return
    scope = _watch(hello, owner)
    client = object()
    service = native_service(runner)
    chat = Chat(connection, SessionRef(owner.profile_id, scope["session"]),
                active=lambda: service.lease is client and service.status(client) == "ready")
    chat.verify()
    await asyncio.to_thread(_settings)
    # _settings already requires explicit local-duplex conversation selection.
    # Never silently fall back to half-duplex terminal text on this route.
    stream = VoiceStream(ws, service, chat, client, scope)
    status = Availability(stream, hello["locale"], owner.instance_id)
    service.watch(client)
    try:
        await status.refresh(force=True)
        await status.serve()
    finally:
        try:
            await stream.stop()
        finally:
            await service.unwatch(client)


def native_service(runner):
    service = getattr(runner, "_native_voice", None)
    if service is None:
        service = runner._native_voice = VoiceService(runner, model_root())
    return service


async def open_desktop(runner, ws, ticket):
    """The loopback and origin checks run before this interactive-only ticket is spent."""
    try:
        grant = runner.session_ticket_store.redeem(ticket, profile_id=None, purpose="interactive")
        authority = authority_for_profile_id(runner, grant["profile_id"])
        if authority is None or authority.instance_id != grant["instance_id"]:
            raise PermissionError("voice authority changed")
        identity = dict(user_id=grant["subject"], provider="local", profile_id=grant["profile_id"],
                        instance_id=grant["instance_id"], capabilities=grant["capabilities"],
                        native_bootstrap=True, profile_scope=grant.get("scope", "profile"))
        with owner_scope(authority):
            await ws.accept(subprotocol="hermes-duplex-v1")
            connection = AuthorityConnection(authority, None, identity, operator=True)
            try:
                await _serve(runner, ws, connection)
            finally:
                await connection.close()
    except WebSocketDisconnect:
        return
    except (PermissionError, RuntimeStoreError):
        await ws.close(code=4403)
    except (ValueError, TimeoutError, KeyError):
        await ws.close(code=4400)
    except Exception as exc:  # health: allow BLE001 -- Close the socket without recording the ticket, transcript or peer data.
        log.warning("Local voice disconnected (%s)", type(exc).__name__)
        await ws.close(code=1011)
