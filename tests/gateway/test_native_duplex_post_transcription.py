"""Deterministic native entry-point/PCM controls; no installed model or audio device."""
import hashlib
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from gateway.native_duplex.playback import Playback
from gateway.native_duplex.post_transcription import PostCapture
from gateway.native_duplex.speech import FRAME_BYTES, PLAY_BYTES
from gateway.native_duplex.stream import VoiceStream

SCOPE = {"epoch": "synthetic", "profile": "fixture", "session": "fixture"}


def command(op, **fields):
    return {**SCOPE, "type": "voice." + op, **fields}


class Provider:
    name = "fixture.local"

    def __init__(self):
        self.calls = []

    def transcribe_pcm(self, pcm, *, model, language):
        self.calls.append((bytes(pcm), model, language))
        return {"success": True, "transcript": "synthetic text"}


def route(provider):
    return SimpleNamespace(provider=provider, model="fixture-model", language="zh")


class TestPostCapture(unittest.TestCase):
    def test_provider_unavailable_is_private_and_unexpected_errors_clear_pcm(self):
        provider = Provider()
        for failure in (RuntimeError("private content"), AssertionError("provider bug")):
            capture = PostCapture("f" * 32)
            capture.mic(0, struct.pack("<h", 1000) * (FRAME_BYTES // 2))
            with patch.object(provider, "transcribe_pcm", side_effect=failure):
                if isinstance(failure, AssertionError):
                    with self.assertRaises(AssertionError):
                        capture.transcribe(route(provider))
                else:
                    result = capture.transcribe(route(provider))
                    self.assertEqual(result["status"], "failed")
                    self.assertNotIn("private content", str(result))
            self.assertEqual(capture.bytes, 0)
            self.assertFalse(capture.microphone)

    def test_exact_trimmed_play_cursor_no_unplayed_pcm(self):
        capture = PostCapture("a" * 32)
        capture.mic(0, struct.pack("<h", 1024) * (FRAME_BYTES // 2))
        block = struct.pack("<h", 0) * 4000 + struct.pack("<h", 900) * (7680 - 4000)
        capture.output(1, 0, 3, block)
        capture.output(1, 1, 4, struct.pack("<h", 12345) * (PLAY_BYTES // 2))
        playback = Playback(origin=2, generation=1, kind="direct")
        playback.observe(dict(queuedSamples=15360, playedSamples=3000, deviceClock=True,
                              audible=True, state="interrupted"), sent=2, finished=False)
        capture.presentation(playback)
        provider = Provider()
        result = capture.transcribe(route(provider))
        self.assertEqual(result["status"], "completed")
        self.assertEqual([p["channel"] for p in result["segments"]], ["microphone", "assistant_playback"])
        self.assertEqual([p["offset_ms"] for p in result["segments"]], [0, 240])
        # 4000 quiet samples - 2880 retained = 1120 trimmed; observed 3000
        # samples map to 2880 quiet + 120 known voiced samples.
        expected = struct.pack("<h", 0) * 960 + struct.pack("<h", 900) * 40
        self.assertEqual(provider.calls[1][0], expected)
        self.assertEqual(len(provider.calls), 2)
        self.assertEqual(capture.bytes, 0)
        self.assertFalse(capture.microphone)
        self.assertFalse(capture.replies)
        self.assertNotIn(struct.pack("<h", 12345), provider.calls[1][0])

    def test_unknown_playback_cap_and_unavailable_cancel_never_invent_audio(self):
        provider = Provider()
        capture = PostCapture("b" * 32, limit=FRAME_BYTES + PLAY_BYTES)
        capture.mic(0, struct.pack("<h", 1) * (FRAME_BYTES // 2))
        capture.output(1, 0, 0, struct.pack("<h", 900) * (PLAY_BYTES // 2))
        capture.output(1, 1, 1, struct.pack("<h", 900) * (PLAY_BYTES // 2))
        capture.presentation(SimpleNamespace(generation=1, clock=False, played=7000, state="drained"))
        result = capture.transcribe(route(provider))
        self.assertEqual(result["status"], "partial")
        self.assertEqual([p["channel"] for p in result["segments"]], ["microphone"])
        self.assertEqual(len(provider.calls), 1)
        self.assertEqual(capture.bytes, 0)

        for selected, cancel, expected in ((None, False, "unavailable"), (route(provider), True, "cancelled")):
            capture = PostCapture("c" * 32)
            capture.mic(0, struct.pack("<h", 2) * (FRAME_BYTES // 2))
            if cancel:
                capture.cancelled.set()
            self.assertEqual(capture.transcribe(selected)["status"], expected)
            self.assertEqual(capture.bytes, 0)
            self.assertEqual(len(provider.calls), 1)


class TestCaptureSelection(unittest.TestCase):
    def test_nonlocal_or_unsupported_explicit_route_never_captures(self):
        from gateway.native_duplex.post_route import capture_policy
        config_module = ModuleType("hermes_cli.config")
        tools_module = ModuleType("tools.transcription_tools")
        tools_module.is_stt_enabled = lambda cfg: cfg.get("enabled", True)
        with patch.dict(sys.modules, {"hermes_cli.config": config_module,
                                      "tools.transcription_tools": tools_module}):
            for section, expected in (({}, "capture"), ({"provider": "sensevoice"}, "capture"),
                ({"provider": "openai"}, "unavailable"), ({"provider": "local"}, "unavailable"),
                ({"provider": "local_command"}, "unavailable"), ({"provider": ""}, "unavailable"),
                ({"provider": None}, "unavailable"), ({"provider": []}, "unavailable"), ({"post_session": False}, "disabled"),
                ({"enabled": False}, "disabled")):
                config_module.load_config = lambda: {"stt": section}
                self.assertEqual(capture_policy(), expected)


class TestPostOwner(unittest.TestCase):
    def test_exact_restored_or_bundled_owner_and_tamper_denial(self):
        from gateway.native_duplex.post_route import _qualified_owner

        with TemporaryDirectory() as raw:
            root = Path(raw)
            home = root / "profile"
            directory = home / "plugins" / "sensevoice_stt"
            directory.mkdir(parents=True)
            source = directory / "provider.py"
            source.write_bytes(b"synthetic source")
            pins = {"provider.py": hashlib.sha256(source.read_bytes()).hexdigest()}
            manifest = SimpleNamespace(name="sensevoice_stt", source="user", version="0.2.1", path=str(directory))
            handle = SimpleNamespace(active=True, kind="transcription_provider", key="sensevoice",
                                     plugin_key="sensevoice_stt")
            manager = SimpleNamespace(_ownership_ledger={"sensevoice_stt": [handle]},
                _plugins={"sensevoice_stt": SimpleNamespace(enabled=True, manifest=manifest)})
            plugin_module = ModuleType("hermes_cli.plugins")
            plugin_module.get_bundled_plugins_dir = lambda: root / "bundled"
            constants = ModuleType("hermes_constants")
            constants.get_hermes_home = lambda: home
            with patch.dict(sys.modules, {"hermes_cli.plugins": plugin_module, "hermes_constants": constants}), \
                    patch("gateway.native_duplex.post_route.getfile", return_value=str(source)), \
                    patch("gateway.native_duplex.post_route._SENSEVOICE_SOURCE", pins):
                self.assertTrue(_qualified_owner(manager, Provider(), "sensevoice"))
                manifest.source = "project"
                self.assertFalse(_qualified_owner(manager, Provider(), "sensevoice"))
                manifest.source = "user"
                manager._ownership_ledger["other"] = [handle]
                self.assertFalse(_qualified_owner(manager, Provider(), "sensevoice"))
                del manager._ownership_ledger["other"]
                source.write_bytes(b"tampered source")
                self.assertFalse(_qualified_owner(manager, Provider(), "sensevoice"))


class Fixture:
    def __init__(self):
        self.epoch = None
        self.calls = []
        self.requests = []
        self.sent = []

    def status(self, key):
        return "ready"

    def verify(self):
        pass

    def active(self):
        return self.epoch is not None

    def history(self):
        return ""

    def persona(self):
        return ""

    def backend_model(self):
        return ""

    async def project_dialogue(self):
        pass

    async def stage_dialogue(self, *args, **kwargs):
        pass

    def invalidate(self):
        pass

    async def start(self, *args, **kwargs):
        return True

    async def end(self, client):
        self.calls.append("end")

    async def call(self, client, op, *args, **kwargs):
        self.calls.append(op)
        if op == "listen":
            return dict(frame=kwargs["frame"], onset=False, interrupted=None, finished=None,
                        echo=False, processing_us=1), b""
        return {"accepted": True}, b""

    async def send_json(self, value):
        self.sent.append(value)

    async def send_bytes(self, value):
        self.sent.append(value)


class Route:
    def __init__(self, host):
        self.host = host

    def start(self, epoch, language):
        self.host.epoch = epoch

    def end(self):
        self.host.epoch = None

    def __getattr__(self, key):
        return getattr(self.host, key)


class TestEndEntry(unittest.IsolatedAsyncioTestCase):
    async def test_end_only_and_cleanup(self):
        with patch("gateway.native_duplex.post_route.capture_policy", return_value="capture"):
            host = Fixture()
            stream = VoiceStream(host, host, Route(host), object(), SCOPE)
            await stream.control(command("start"), "zh")
            block = struct.pack("<h", 5) * (FRAME_BYTES // 2)
            await stream.audio(struct.pack("<I", 0) + block)
            initial = stream.capture
            self.assertEqual(bytes(initial.microphone), block)
            with self.assertRaises(PermissionError):
                await stream.control(command("end", session="foreign"), "zh")
            await stream.control(command("abort"), "zh")
            self.assertIs(stream.capture, initial)
            self.assertEqual(host.epoch, initial.epoch)
            captured = await stream.control(command("end"), "zh")
            self.assertIs(captured, initial)
            self.assertIsNone(stream.capture)
            self.assertIsNone(host.epoch)
            self.assertEqual(host.calls[-1], "end")
            provider = Provider()
            result = captured.transcribe(route(provider))
            self.assertEqual(result["status"], "completed")
            self.assertEqual(len(provider.calls), 1)
            self.assertFalse(host.requests)
            with self.assertRaises(PermissionError):
                await stream.control(command("end"), "zh")

            host = Fixture()
            stream = VoiceStream(host, host, Route(host), object(), SCOPE)
            await stream.control(command("start"), "zh")
            await stream.audio(struct.pack("<I", 0) + block)
            initial = stream.capture
            await stream.stop()  # transport loss / revocation / teardown, not End
            self.assertIsNone(stream.capture)
            self.assertEqual(initial.bytes, 0)
            self.assertEqual(len(provider.calls), 1)

    async def test_disabled_capture_does_not_gate_start(self):
        with patch("gateway.native_duplex.post_route.capture_policy", return_value="disabled"):
            host = Fixture()
            stream = VoiceStream(host, host, Route(host), object(), SCOPE)
            await stream.control(command("start"), "zh")
            await stream.audio(struct.pack("<I", 0) + bytes(FRAME_BYTES))
            self.assertIsNone(await stream.control(command("end"), "zh"))
            self.assertIn("listen", host.calls)
            self.assertIsNone(host.epoch)


if __name__ == "__main__":
    unittest.main()
