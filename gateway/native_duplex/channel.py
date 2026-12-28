"""Length-bound messages on an anonymous pipe owned by one Gateway Job Object.

No listener, file transport or credentials. Neither client JSON nor model text
is ever forwarded as a worker command.
"""
from __future__ import annotations

import json
import struct
from dataclasses import asdict
from time import perf_counter_ns

from .speech import FRAME_BYTES

_HEADER = struct.Struct("<II")
_MAX_PCM = 750 * FRAME_BYTES


def send(stream, message: dict, pcm=b""):
    meta = json.dumps(message, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()
    if len(meta) > 32768 or len(pcm) > _MAX_PCM:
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
    if not 0 < length <= 32768 or count > _MAX_PCM:
        raise ValueError("native message limit")
    message = json.loads(_read(stream, length))
    if not isinstance(message, dict):
        raise ValueError("invalid message")
    return message, _read(stream, count) if count else b""


_CONTROLS = {
    "resolve": lambda call, msg: call.resolve_candidate(msg["origin"], msg["accepted"]),
    "delegate": lambda call, msg: call.take_delegate(msg["origin"], msg["words"]),
    "interaction_result": lambda call, msg: call.receive_delegate_result(msg["origin"], msg["text"]),
    "answer": lambda call, msg: call.answer(msg["generation"], msg["origin"], msg["text"]),
    "drained": lambda call, msg: call.drained(msg["generation"]),
    "abort": lambda call, msg: call.abort(),
}


def exchange_frame(state, request, pcm):
    op, epoch = request.get("op"), request.get("epoch")
    if not isinstance(epoch, str) or not epoch or (pcm and op != "listen"):
        raise ValueError("invalid native epoch")
    call = state.conversation
    if op == "start" and state.epoch is None:
        call.start(request["language"], request["history"])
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
        block = b""
        done = frame.complete or frame.preview
        if done is not None:
            response["complete" if frame.complete else "preview"] = [
                done.start, done.last, done.completed,
            ]
            block = done.pcm
        if frame.audio is not None:
            if block:
                raise ValueError("ambiguous native output")
            number, index, block = frame.audio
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
