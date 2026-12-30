"""Private Windows worker entry point. Spawn suspended, assign the Job, then resume."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main(pipe):
    if (sys.platform != "win32" or sys.version_info[:2] != (3, 11)
            or not sys.flags.isolated or not sys.flags.no_site or len(sys.argv) != 3):
        raise RuntimeError("isolated voice interpreter required")
    root, sdk = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
    here = Path(__file__).resolve().parent
    sys.path.insert(0, str(here.parent))
    from native_duplex.assets import MODEL_ID, read_catalog
    from native_duplex.channel import exchange_frame, receive, send

    request, data = receive(sys.stdin.buffer)
    if request != {"op": "boot", "model": MODEL_ID, "pid": os.getpid()} or data:
        raise PermissionError("unverified native launch")
    catalog = read_catalog(root)
    runtime = root / "runtime"
    sys.path.insert(0, str(runtime))
    from native_duplex.model import Model

    files = {k: root / rel for k, rel in catalog["files"].items()}
    model = Model(sdk, files, catalog["networks"])
    model.root = root
    model.epoch = None
    try:
        stages = model.warm()
        for name in ("numpy", "onnxruntime"):
            if not Path(sys.modules[name].__file__).resolve().is_relative_to(runtime):
                raise RuntimeError("unqualified import")
        if "torch" in sys.modules:
            raise RuntimeError("unqualified voice backend")
        send(pipe, {"op": "ready", "model": MODEL_ID, "pid": os.getpid(), "stages": stages})
        while True:
            message, block = receive(sys.stdin.buffer)
            if message == {"op": "shutdown"} and not block:
                break
            send(pipe, *exchange_frame(model, message, block))
            del message, block
    finally:
        model.close()
    send(pipe, {"op": "stopped", "pid": os.getpid()})


if __name__ == "__main__":
    import traceback

    # ORT and optional native diagnostics must not write to the binary channel.
    reply_fd = os.dup(1)
    with os.fdopen(reply_fd, "wb") as replies:
        os.dup2(2, 1)
        try:
            main(replies)
        except EOFError:
            pass
        except Exception as exc:  # health: allow BLE001 -- Only class and source location may cross the voice process boundary.
            where = traceback.extract_tb(exc.__traceback__)[-1]
            print(type(exc).__name__, Path(where.filename).name, where.lineno,
                  file=sys.stderr, flush=True)
            raise SystemExit(1) from None
