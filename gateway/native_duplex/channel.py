"""Length-bound messages on an anonymous pipe owned by one Gateway Job Object.

No listener, file transport or credentials. Neither client JSON nor model text
is ever forwarded as a worker command.
"""
from __future__ import annotations

import json
import struct
from dataclasses import asdict
from time import perf_counter_ns

from .speech import FRAME_BYTES, PLAY_BYTES

_HEADER = struct.Struct("<II")
_MAX_WIRE_PCM = max(FRAME_BYTES, PLAY_BYTES)


def send(stream, message: dict, pcm=b""):
    meta = json.dumps(message, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
    if len(meta) > 32768 or len(pcm) > _MAX_WIRE_PCM:
        raise ValueError("native message limit")
    stream.write(_HEADER.pack(len(meta), len(pcm)))
    stream.write(meta)
    if pcm:
        stream.write(pcm)
    stream.flush()


def _read(stream, n):
    value = stream.read(n)
    if len(value) != n:
        raise EOFError("native child disconnected")
    return value


def receive(stream):
    length, count = _HEADER.unpack(_read(stream, _HEADER.size))
    if not 0 < length <= 32768 or count > _MAX_WIRE_PCM:
        raise ValueError("native message limit")
    message = json.loads(_read(stream, length))
    if not isinstance(message, dict):
        raise ValueError("invalid message")
    return message, _read(stream, count) if count else b""


_CONTROLS = {
    "delegate": lambda call, msg: call.take_delegate(msg["origin"], msg["frame"]),
    "interaction_progress": lambda call, msg: call.receive_delegate_progress(msg["origin"]),
    "interaction_result": lambda call, msg: call.receive_delegate_result(msg["origin"], msg["text"], msg.get("status", "done")),
    "presented": lambda call, msg: call.presented(msg["generation"]),
    "drained": lambda call, msg: call.drained(msg["generation"]),
    "abort": lambda call, msg: call.abort(),
}


def exchange_frame(state, request, pcm):
    op, epoch = request.get("op"), request.get("epoch")
    if not isinstance(epoch, str) or not epoch or (pcm and op != "listen"):
        raise ValueError("invalid native epoch")
    call = state.conversation
    if op == "start" and state.epoch is None:
        identity = {key: request[key] for key in ("persona", "backend") if request.get(key)}
        state.select_voice(request["voice"], request["rate"])
        call.start(request["language"], request["history"], **identity)
        state.epoch = epoch
        return {"op": "started", "epoch": epoch}, b""
    if state.epoch != epoch:
        raise ValueError("inactive native epoch")

    if op == "listen":
        started = perf_counter_ns()
        frame = call.ingest(request["frame"], pcm)
        response = {
            "op": "heard", "epoch": epoch, "frame": request["frame"], "onset": frame.onset,
            "interrupted": frame.interrupted, "finished": frame.finished, "echo": frame.echo,
            "processing_us": (perf_counter_ns() - started) // 1000,
        }
        if frame.interaction:
            response["interaction"] = [asdict(event) for event in frame.interaction]
        if frame.started is not None:
            response["started"] = frame.started
            if frame.result_origin is not None:
                response["result_origin"] = frame.result_origin
        if frame.short:
            response["short"] = True
        block = b""
        if frame.complete is not None:
            done = frame.complete
            response["complete"] = [done.start, done.last, done.completed]
        if frame.audio is not None:
            number, index, audio = frame.audio
            if len(audio) != call.play_bytes:
                raise ValueError("invalid native output")
            block = audio
            response["audio"] = [number, index]
            response["synthesis_us"] = round(sum(call.talker.last_timings) * 1000)
        return response, block

    if op == "end":
        call.end()
        state.epoch = None
        return {"op": "ended", "epoch": epoch}, b""
    control = _CONTROLS.get(op) if isinstance(op, str) else None
    if control is None:
        raise ValueError("unknown native command")
    return {"op": op, "epoch": epoch, "accepted": control(call, request)}, b""
