"""Bounded bridge from a managed Hermes profile to its live work owner."""

from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
import socket
from threading import Event, Thread


@contextmanager
def serve_task_connect(directory: Path, dispatch, *, storage_context, cancelled):
    """Expose the admitted run's connection and peer lookup in its mounted profile."""
    name = ".weixin-connect.sock"
    path = directory / name
    stopped = Event()

    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        # Linux socket paths are short even when the managed profile path is long.
        descriptor = os.open(directory, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
        try:
            listener.bind(f"/proc/self/fd/{descriptor}/{name}")
        finally:
            os.close(descriptor)
        try:
            path.chmod(0o600)
            listener.listen(2)
            listener.settimeout(0.2)

            def serve():
                while not stopped.is_set() and not cancelled.is_set():
                    try:
                        peer, _ = listener.accept()
                    except TimeoutError:
                        continue
                    except OSError:
                        return
                    with peer:
                        peer.settimeout(1)
                        try:
                            with peer.makefile("rb") as reader:
                                request = reader.readline(25001)
                            if len(request) > 25000 or not request.endswith(b"\n") or stopped.is_set() or cancelled.is_set():
                                continue
                            try:
                                operation, args = json.loads(request)
                                if not (
                                    (operation in {"connect", "read"} and args == {})
                                    or (operation == "peer_lookup" and isinstance(args, dict)
                                        and set(args) == {"name"} and isinstance(args["name"], str)
                                        and 0 < len(args["name"].strip()) <= 200)
                                    or (operation == "record_meeting_reply" and isinstance(args, dict)
                                        and set(args) == {"effect_ref", "message_id", "interpretation"}
                                        and all(isinstance(value, str) for value in args.values())
                                        and len(args["interpretation"]) <= 2048)
                                    or (operation == "prepare_meeting" and isinstance(args, dict)
                                        and set(args) == {"title", "location", "slot"}
                                        and all(isinstance(value, str) and 0 < len(value) <= 512
                                                for value in args.values()))
                                    or (operation == "prepare_text" and isinstance(args, dict)
                                        and set(args) == {"round", "text"}
                                        and all(isinstance(value, str) for value in args.values())
                                        and len(args["text"].encode()) <= 4096)
                                    or (operation == "prepare_file" and isinstance(args, dict)
                                        and set(args) == {"round", "path"}
                                        and all(isinstance(value, str) for value in args.values())
                                        and len(args["path"]) <= 512)
                                    or (operation in {"send_text", "send_file", "reconcile"} and isinstance(args, dict)
                                        and set(args) == {"effect_ref"} and isinstance(args["effect_ref"], str)
                                        and re.fullmatch(r"effect_[0-9a-f]{32}", args["effect_ref"]))
                                ):
                                    raise PermissionError("Operation not admitted")
                                result = {"ok": True, "result": dispatch(operation, args)}
                            except PermissionError:
                                result = {"ok": False, "error": "task_scope_denied"}
                            except Exception:
                                result = {"ok": False, "error": "connector_unavailable"}
                            peer.sendall(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode() + b"\n")
                        except OSError:
                            continue

            thread = Thread(target=storage_context.run, args=(serve,), daemon=True)
            thread.start()
            try:
                yield name
            finally:
                stopped.set()
                listener.close()
                thread.join(1.5)
        finally:
            path.unlink(missing_ok=True)
