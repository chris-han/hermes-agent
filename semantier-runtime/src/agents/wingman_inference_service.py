"""Private handoff of an admitted Wingman turn to a distinct Linux credential."""
import asyncio
import fcntl
import json
import logging
import os
from pathlib import Path
import signal
import socket
import struct

from agents.sessiondb_dev_inference import _PACKET_LIMIT, _RESPONSE_LIMIT, run_isolated_worker
from agents.scheduled_wingman_dispatch import BUSINESS_PREFIX

_logger = logging.getLogger(__name__)

RUNTIME_UID = 24002
WORKER_UID = 24005
SOCKET_ENV = "SEMANTIER_WINMAN_WORKER_SOCKET"
_SCHEDULED_HELLO = b'{"capability":"scheduled-winman-v1"}\n'
_SCHEDULED_ACK = b"scheduled-winman-v1\n"
WINGMAN_TOOL_TIMEOUT = 120
WINGMAN_TOOL_DISPATCH_TIMEOUT = 122


def worker_turn_timeout(packet):
    """Keep native initialization and bounded cleanup outside the agent run budget."""
    from agents.hosted_core_execution import WINGMAN_TOOL_KIND

    return WINGMAN_TOOL_TIMEOUT if packet.get("kind") == WINGMAN_TOOL_KIND else 90


def _peer_uid(writer):
    peer = writer.get_extra_info("socket")
    return struct.unpack("3i", peer.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))[1]


async def dispatch(packet, *, scheduled=False, on_delta=None, timeout=92, on_tender_action=None):
    path = os.environ.get(SOCKET_ENV)
    if not path:
        raise RuntimeError("independent Wingman worker is unavailable")
    try:
        async with asyncio.timeout(timeout):
            reader, writer = await asyncio.open_unix_connection(path, limit=_RESPONSE_LIMIT * 6 + 256)
            try:
                if _peer_uid(writer) != WORKER_UID or os.geteuid() == WORKER_UID:
                    raise PermissionError("independent Wingman worker UID required")
                if scheduled:
                    writer.write(_SCHEDULED_HELLO)
                    await writer.drain()
                    if await reader.readline() != _SCHEDULED_ACK:
                        raise RuntimeError("scheduled Wingman worker protocol unavailable")
                writer.write(packet + b"\n")
                await writer.drain()
                next_tender_call = 1
                while result := await reader.readline():
                    if on_delta is not None or on_tender_action is not None:
                        frame = json.loads(result)
                        if isinstance(frame, dict) and set(frame) == {"tender_action", "id"}:
                            if (on_tender_action is None or len(result) > 65536
                                    or type(frame["id"]) is not int or frame["id"] != next_tender_call
                                    or not isinstance(frame["tender_action"], dict)):
                                raise ValueError("invalid protected Tender action frame")
                            value = await on_tender_action(frame["tender_action"])
                            reply = json.dumps({"tender_result": value, "id": next_tender_call},
                                               ensure_ascii=False).encode()
                            if len(reply) >= _PACKET_LIMIT:
                                raise ValueError("protected Tender action result is too large")
                            writer.write(reply + b"\n")
                            await writer.drain()
                            next_tender_call += 1
                            continue
                        if on_delta is not None and isinstance(frame, dict) and set(frame) == {"delta"}:
                            if not isinstance(frame["delta"], str) or len(frame["delta"]) > 16384:
                                raise ValueError("invalid hosted Main delta")
                            on_delta(frame["delta"])
                            continue
                    return result
                raise RuntimeError("independent Wingman worker did not complete")
            finally:
                writer.close()
    except PermissionError:
        raise
    except (OSError, TimeoutError):
        raise RuntimeError("independent Wingman worker is unavailable") from None


class _SelectedTenderChannel:
    """A single bounded request at a time on this admitted worker connection."""

    def __init__(self, reader, writer):
        self.reader, self.writer = reader, writer
        self.sequence = 0
        self.pending = None
        self.lock = asyncio.Lock()

    async def invoke(self, arguments):
        async with self.lock:
            self.sequence += 1
            encoded = json.dumps({"tender_action": arguments, "id": self.sequence},
                                 ensure_ascii=False).encode()
            if len(encoded) > 65535:
                return {"error": "SELECTED_TENDER_ACTION_TOO_LARGE"}
            self.pending = asyncio.get_running_loop().create_future()
            try:
                self.writer.write(encoded + b"\n")
                await self.writer.drain()
                return await self.pending
            finally:
                self.pending = None

    async def receive(self):
        try:
            while line := await self.reader.readline():
                if not line.endswith(b"\n") or len(line) > _PACKET_LIMIT:
                    return
                value = json.loads(line)
                if (not isinstance(value, dict) or set(value) != {"tender_result", "id"}
                        or type(value["id"]) is not int or value["id"] != self.sequence
                        or self.pending is None or self.pending.done()
                        or not isinstance(value["tender_result"], dict)):
                    return
                self.pending.set_result(value["tender_result"])
        finally:
            if self.pending is not None and not self.pending.done():
                self.pending.set_exception(ConnectionError("protected Tender owner disconnected"))


async def serve(path, admitted_gateway, private_gateway, *, core_execution=None, recover_weixin=None,
                weixin_connector=None):
    if os.getresuid() != (WORKER_UID,) * 3:
        raise PermissionError("independent Wingman worker launch UID required")
    status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
    if (status["NoNewPrivs"].strip() != "1"
            or any(int(status[name], 16) for name in ("CapEff", "CapPrm", "CapBnd", "CapAmb"))
            or any("DSN" in key or "DATABASE_URL" in key for key in os.environ)):
        raise PermissionError("independent Wingman worker must start without credentials or privileges")
    parent = path.parent.stat()
    if not path.is_absolute() or parent.st_uid != WORKER_UID or parent.st_mode & 0o022:
        raise PermissionError("independent Wingman socket directory must be worker-controlled")

    async def receive(reader, writer):
        phase = "worker_protocol"
        try:
            from agents.weixin_pc_identity_transport import IDENTITY_UID, KIND as PC_IDENTITY_KIND, handle_native_qr

            peer_uid = _peer_uid(writer)
            if peer_uid not in {RUNTIME_UID, IDENTITY_UID}:
                return
            async with asyncio.timeout(90) as deadline:
                frame = await reader.readline()
                scheduled = frame == _SCHEDULED_HELLO
                if scheduled:
                    if peer_uid != RUNTIME_UID:
                        return
                    writer.write(_SCHEDULED_ACK)
                    await writer.drain()
                    frame = await reader.readline()
                if not frame.endswith(b"\n") or len(frame) > _PACKET_LIMIT + 1:
                    return
                packet = json.loads(frame)
                if peer_uid == IDENTITY_UID:
                    if not isinstance(packet, dict) or packet.get("kind") != PC_IDENTITY_KIND or len(frame) > 4096:
                        return
                    result = await asyncio.to_thread(handle_native_qr, packet, weixin_connector)
                    writer.write(json.dumps(result).encode() + b"\n")
                    await writer.drain()
                    return
                if isinstance(packet, dict) and "kind" in packet:
                    from agents.hosted_core_execution import (
                        KIND, MAIN_INFERENCE_KIND, WINGMAN_TOOL_KIND, handle_core_work,
                        handle_main_inference,
                        handle_wingman_tool_turn, main_chat_timeout,
                    )

                    if scheduled or core_execution is None:
                        result = {"status": "denied"}
                    elif packet["kind"] == WINGMAN_TOOL_KIND and len(frame) <= 65536:
                        deadline.reschedule(deadline.when() + worker_turn_timeout(packet) - 90)
                        phase = "wingman_tool_admission"
                        turn = asyncio.create_task(handle_wingman_tool_turn(packet))
                        disconnected = asyncio.create_task(reader.read(1))
                        try:
                            done, _ = await asyncio.wait((turn, disconnected), return_when=asyncio.FIRST_COMPLETED)
                            if disconnected in done:
                                return
                            result = turn.result()
                        finally:
                            turn.cancel()
                            disconnected.cancel()
                            await asyncio.gather(turn, disconnected, return_exceptions=True)
                    elif packet["kind"] == MAIN_INFERENCE_KIND:
                        phase = "main_inference"
                        deadline.reschedule(deadline.when() + main_chat_timeout(packet) - 90)
                        delta_bytes = 0

                        def delta(text):
                            nonlocal delta_bytes
                            delta_bytes += len(text.encode())
                            if len(text) > 16384 or delta_bytes > 65536:
                                return
                            writer.write(json.dumps({"delta": text}).encode() + b"\n")

                        options = packet.get("options")
                        tender_channel = (
                            _SelectedTenderChannel(reader, writer)
                            if isinstance(options, dict) and options.get("selected_tender") is True else None
                        )
                        # One terminal reply for a single, non-streaming text decision.
                        # Runtime owns the native write even if subsequent worker cleanup fails.
                        delivered = False
                        loop = asyncio.get_running_loop()

                        def deliver(text, usage):
                            nonlocal delivered
                            frame = json.dumps(dict(status="completed", response=text, usage=usage),
                                               ensure_ascii=False).encode()
                            if not delivered and not writer.is_closing() and len(frame) < _RESPONSE_LIMIT * 6:
                                writer.write(frame + b"\n")
                                delivered = True

                        def capture(text, usage):
                            loop.call_soon_threadsafe(deliver, text, usage)

                        turn = asyncio.create_task(handle_main_inference(
                            packet, on_delta=delta if packet.get("stream") is True else None,
                            **({"on_tender_action": tender_channel.invoke} if tender_channel else {}),
                            **({"on_text_response": capture} if isinstance(options, dict)
                               and options.get("selected_text") and options.get("max_model_requests") == 1 else {}),
                        ))
                        disconnected = asyncio.create_task(
                            tender_channel.receive() if tender_channel else reader.read(1)
                        )
                        try:
                            done, _ = await asyncio.wait((turn, disconnected), return_when=asyncio.FIRST_COMPLETED)
                            if disconnected in done:
                                return
                            result = turn.result()
                        finally:
                            turn.cancel()
                            disconnected.cancel()
                            await asyncio.gather(turn, disconnected, return_exceptions=True)
                        if delivered:
                            return
                    elif packet["kind"] != KIND or len(frame) > 16384:
                        result = {"status": "denied"}
                    else:
                        phase = "core_work_admission"
                        result = await asyncio.to_thread(handle_core_work, packet, core_execution)
                    writer.write(json.dumps(result).encode() + b"\n")
                    await writer.drain()
                    return
                continuation = packet["continuation"]
                scheduled_context = (packet["task_context"] or {}).get("business_object_ref", "").startswith(BUSINESS_PREFIX)
                if (type(continuation) is not bool
                        or (not continuation and packet.get("interactive_winman") is not True)
                        or packet["route"]["base_url"].rstrip("/") != admitted_gateway
                        or scheduled_context != scheduled or (scheduled and not continuation)):
                    return
                # The model assignment names the public alias of this canonical owner.
                packet["route"]["base_url"] = private_gateway
                private_packet = json.dumps(packet).encode()
                if len(private_packet) > _PACKET_LIMIT:
                    return
                phase = "confined_inference"
                worker = asyncio.create_task(run_isolated_worker(private_packet))
                disconnected = asyncio.create_task(reader.read(1))
                try:
                    done, _ = await asyncio.wait((worker, disconnected), return_when=asyncio.FIRST_COMPLETED)
                    if disconnected not in done:
                        writer.write(worker.result())
                        await writer.drain()
                finally:
                    worker.cancel()
                    disconnected.cancel()
                    await asyncio.gather(worker, disconnected, return_exceptions=True)
        except (OSError, TimeoutError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as error:
            # Report only the failing stage and error class, without request data.
            _logger.warning("Wingman Worker failed phase=%s category=%s", phase, type(error).__name__)
            return
        finally:
            writer.close()

    pending = set()

    def accepted(reader, writer):
        task = asyncio.create_task(receive(reader, writer))
        pending.add(task)
        task.add_done_callback(pending.discard)

    lock = os.open(path.with_suffix(".lock"), os.O_CREAT | os.O_NOFOLLOW | os.O_RDWR, 0o600)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if path.is_socket():
            path.unlink()
        server = await asyncio.start_unix_server(accepted, path, limit=_PACKET_LIMIT + 1)
        recovery = None
        try:
            if recover_weixin is not None:
                from services.core_one_shot_timer_service import bounded_poll

                recovery = asyncio.create_task(bounded_poll(recover_weixin, interval=5), name="weixin-reply-recovery")
            path.chmod(0o666)  # Linux peer credentials restrict the admitted operations.
            stopping = asyncio.Event()
            asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, stopping.set)
            await stopping.wait()
        finally:
            server.close()
            if recovery is not None:
                recovery.cancel()
                await asyncio.gather(recovery, return_exceptions=True)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            await server.wait_closed()
            path.unlink(missing_ok=True)
    finally:
        os.close(lock)


if __name__ == "__main__":
    from agents.model_gateway.selection import protected_workspace_inference_url

    admitted = os.environ["SEMANTIER_CLOUD_PUBLIC_ORIGIN"]
    asyncio.run(serve(Path(os.environ[SOCKET_ENV]), admitted + "/v1",
                      protected_workspace_inference_url() + "/v1"))
