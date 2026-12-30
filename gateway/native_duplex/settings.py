"""One authenticated local Live settings action, without owning a model or Chat."""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from contextlib import ExitStack

from . import voices
from .assets import MODEL_ID, model_root
from .preflight import verify_preflight
from .speech import DEFAULT_RATE, speech_rate


def selected_rate():
    from tools.voice_live import _voice_section

    return speech_rate(_voice_section().get("local_duplex_rate", DEFAULT_RATE))


def _preview(name, language):
    clip = voices.preview(name, language)
    rate = selected_rate()
    if rate == DEFAULT_RATE:
        return clip
    from .tempo import preview_pcm

    return preview_pcm(clip, rate)


def selected():
    from tools.voice_live import _voice_section

    value = _voice_section().get("local_duplex_voice", voices.DEFAULT)
    return value if isinstance(value, str) and value in voices.VOICES else None


def selection_ready(root):
    name = selected()
    if name is None:
        return None
    try:
        voices.condition(root, name)
    except (OSError, ValueError):
        return None
    return name


def _snapshot(root, language):
    options = []
    for name, item in voices.VOICES.items():
        state = voices.state(root, name)
        try:
            clip = voices.preview(name, language)
        except (OSError, ValueError):
            clip = None
        options.append({
            "id": name, "label": item.label, "state": state,
            "style": item.style_zh if language == "zh" else item.style_en,
            "bytes": voices.TENSOR_BYTES, "preview": clip is not None,
        })
    return selected(), options, selected_rate()


async def _download(ws, name, root, epoch, verify, send):
    """A disconnect or owner change before the client commit discards the stage."""
    loop = asyncio.get_running_loop()
    stop = threading.Event()
    updates = asyncio.Queue()

    def notify(count):
        loop.call_soon_threadsafe(updates.put_nowait, count)

    with ExitStack() as stack:
        def copy():
            try:
                return stack.enter_context(voices.stage(root, name, notify, stop))
            finally:
                notify(None)

        worker = asyncio.create_task(asyncio.to_thread(copy))
        try:
            while (count := await updates.get()) is not None:
                await send("voice.progress", received=count, total=voices.TENSOR_BYTES)
            pending = await asyncio.shield(worker)
            await send("voice.staged")
            event = await asyncio.wait_for(ws.receive(), 10.)
            if event["type"] == "websocket.disconnect":
                return
            text = event.get("text")
            if (not isinstance(text, str) or len(text) > 256 or
                    json.loads(text) != {"type": "voice.commit", "epoch": epoch}):
                raise PermissionError("wrong voice transfer")
            verify()
            # The final recheck and local rename are one bounded owner action.
            pending.commit()
            await send("voice.installed")
        finally:
            stop.set()
            await asyncio.gather(worker, return_exceptions=True)


async def serve_catalog(runner, ws, connection, hello):
    owner = connection.authority
    expected = owner.instance_id, owner.epoch
    action, name = hello.get("action"), hello.get("voice")
    scope = {key: value for key, value in hello.items() if key not in ("action", "voice")}

    def verify():
        verify_preflight(connection, scope, expected, kind="voice.catalog")
        if (owner.runner is not runner or action not in ("list", "preview", "download")
                or not isinstance(name, str)
                or (name != "" if action == "list" else name not in voices.VOICES)
                or (action == "download" and "session:control" not in connection.actor.capabilities)):
            raise PermissionError("wrong Live settings scope")

    async def send(kind, **fields):
        verify()
        await ws.send_json({
            "type": kind, "profile": scope["profile"], "epoch": scope["epoch"],
            "instance": expected[0], "model": MODEL_ID, "voice": name, **fields,
        })

    verify()
    language = "zh" if scope["locale"].lower().startswith("zh") else "en"
    if action == "preview":
        clip = await asyncio.to_thread(_preview, name, language)
        await send("voice.preview", size=len(clip), sha256=hashlib.sha256(clip).hexdigest())
        verify()
        await ws.send_bytes(clip)
        # The client releases this observer at playback end. Revocation closes it.
        for _ in range(36):
            try:
                event = await asyncio.wait_for(ws.receive(), .25)
            except TimeoutError:
                verify()
                continue
            if event["type"] == "websocket.disconnect":
                return
            raise PermissionError("preview is read only")
        return

    root = model_root()
    if action == "download":
        await _download(ws, name, root, scope["epoch"], verify, send)
        return
    choice, options, rate = await asyncio.to_thread(_snapshot, root, language)
    service = getattr(runner, "_native_voice", None)
    reason = service.readiness() if service is not None and service.root == root else "idle"
    if not any(v["id"] == choice and v["state"] in ("bundled", "installed") for v in options):
        reason = "unavailable"
    await send("voice.catalog.status", reason=reason, selected=choice, voices=options, rate=rate)
