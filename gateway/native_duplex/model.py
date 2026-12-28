"""Single-resident Windows ONNX model. No device capture, persisted dialogue or action API."""
from __future__ import annotations

import importlib.util
import json

import numpy as np

from .acoustic import VoiceDetector
from .device import Device
from .dialog import Thinker
from .engine import Conversation
from .floor import PAD
from .listening import Listener
from .render import Rendering, WaveQueue
from .speech import FRAME_BYTES
from .synthesis import Talker, Vocoder


def _tokenizers(files):
    spec = importlib.util.spec_from_file_location("tokenizers", files["tokenizer_runtime"])
    if not spec or not spec.loader:
        raise ImportError("missing native tokenizer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    load = module.Tokenizer.from_file
    return load(str(files["thinker_tokenizer"])), load(str(files["talker_tokenizer"]))


class Model:
    def __init__(self, sdk, files, networks):
        device = self.device = Device(sdk, files, networks)
        ear = Listener(device)
        vad = VoiceDetector(device)
        language, voice = _tokenizers(files)
        thinker = Thinker(device, language)
        recipe = json.loads(files["recipe"].read_bytes())
        wave = Device(sdk, files, networks)

        def create_decoder():
            with np.load(files["speaker"], allow_pickle=False) as controls:
                return Vocoder(wave, controls)

        try:
            self.wave = WaveQueue(create_decoder, wave.close)
        except BaseException:
            wave.close()
            device.close()
            raise
        try:
            audio = Device(sdk, files, networks)
            try:
                talker = Rendering(lambda: Talker(audio, recipe, self.wave), audio.close)
            except BaseException:
                audio.close()
                raise
        except BaseException:
            self.wave.close()
            device.close()
            raise
        self.conversation = Conversation(
            ear, vad, thinker, talker,
            lambda text: voice.encode(text, add_special_tokens=False).ids,
            direct=True, delegate_enabled=True,
        )

    def warm(self):
        """Capture fixed CUDA graphs with internal silence. Never open an input or output."""
        c = self.conversation
        c.start("zh", "")
        try:
            frame = c.ingest(0, bytes(FRAME_BYTES))
            if frame.complete or frame.audio or frame.onset:
                raise RuntimeError("non-silent initialization")
            # Exercise the dynamic result path without admitting text or producing
            # a turn. All warmup state is discarded before the first real epoch.
            c.thinker._prefill([PAD] * 8)
            self.device.sync()
            c.talker.initialize(self._warm_output)
        finally:
            c.end()

    @staticmethod
    def _warm_output(speaker):
        speaker.flow.reserve()
        speaker._prime(PAD)
        speaker.eos.i["hidden"].copy(speaker.hidden)
        speaker.eos.run()
        speaker.flow.advance(1, speaker.hidden, speaker.feedback.o["history"],
                             np.zeros((1, 4, 128), "<u2"))
        speaker.flow.long.run()
        speaker.vocoder.decode(speaker.feedback.o["audio"]).result()
        speaker.device.sync()
        speaker.cancel()

    def close(self):
        try:
            if self.conversation.active:
                self.conversation.end()
            talker = self.conversation.talker
            del self.conversation
            talker.close()
        finally:
            try:
                self.wave.close()
            finally:
                self.device.close()
