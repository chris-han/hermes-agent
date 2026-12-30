"""Pinned, opt-in SenseVoice adapter for Hermes' existing transcription ABC."""
from __future__ import annotations

import hashlib
import importlib.util
import logging
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from agent.transcription_provider import TranscriptionProvider
from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)
ASSETS = {
    'model.int8.onnx': (239233841, 'c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51'),
    'tokens.txt': (315894, 'f449eb28dc567533d7fa59be34e2abca8784f771850c78a47fb731a31429a1dc'),
}


def _is_cpu_distribution():
    from pm.features import runtime_distribution_extras
    return runtime_distribution_extras() is not None


class SenseVoiceProvider(TranscriptionProvider):
    name = 'sensevoice'
    display_name = 'SenseVoice Small INT8 (CPU)'

    def __init__(self):
        self._lock = threading.RLock()
        self._key = None
        self._model = None

    def list_models(self):
        return [{'id': 'sensevoice-small-int8', 'display': self.display_name}]

    def _asset_dir(self):
        home = get_hermes_home().resolve()
        local = home / 'models' / 'sensevoice'
        if (local.is_symlink() or getattr(local, 'is_junction', lambda: False)()) and not local.exists():
            raise ValueError('SenseVoice local asset override is a dangling link')
        path = local.resolve()
        if not path.is_relative_to(home):
            raise ValueError('SenseVoice assets must remain under the active Hermes home')
        # A present local override remains authoritative, including corrupt/incomplete state.
        if path.exists() or not _is_cpu_distribution():
            return path
        from gateway.execution_boundary import current_execution_boundary
        boundary = current_execution_boundary()
        if boundary is not None:
            shared = os.environ.get('SEMANTIER_LOCAL_STATE_DIR')
            if not shared:
                raise ValueError('managed SenseVoice platform assets are not bootstrapped')
            platform = Path(shared).resolve()
            path = (platform / 'models' / 'sensevoice').resolve()
            if not path.is_relative_to(platform):
                raise ValueError('SenseVoice shared assets escape the governed platform root')
            return path
        # Standalone profiles share immutable shipped assets, without per-profile model copies.
        from hermes_constants import get_default_hermes_root
        owner = get_default_hermes_root().resolve()
        cache_entry = owner / 'models' / 'sensevoice'
        if (cache_entry.is_symlink() or getattr(cache_entry, 'is_junction', lambda: False)()) and not cache_entry.exists():
            raise ValueError('SenseVoice shared asset override is a dangling link')
        cached = cache_entry.resolve()
        if not cached.is_relative_to(owner):
            raise ValueError('SenseVoice shared assets escape the standalone owner')
        if cached.exists():
            return cached
        from pm.paths import repo_root
        package = repo_root().resolve()
        assets = (package / 'semantier-runtime/assets/sensevoice').resolve()
        if not assets.is_relative_to(package):
            raise ValueError('SenseVoice shipped assets escape the package')
        return assets

    def is_available(self):
        try:
            return (all(importlib.util.find_spec(m) is not None for m in ['sherpa_onnx','numpy','soundfile'])
                    and all((self._asset_dir()/name).is_file() for name in ASSETS))
        except (ImportError, ValueError, OSError):
            return False

    def _recognizer(self):
        path = self._asset_dir()
        threads = 4 if _is_cpu_distribution() else 1
        key = (str(path), threads, 'auto', False, tuple((name, (path/name).stat().st_size,
                                (path/name).stat().st_mtime_ns) for name in ASSETS))
        if self._key == key and self._model is not None:
            return self._model
        # Verify before importing/loading the optional runtime. No live download fallback.
        for name, (size, expected) in ASSETS.items():
            p = path/name
            if not p.resolve().is_relative_to(path):
                raise ValueError('SenseVoice asset escapes governed model directory')
            with p.open('rb') as source:
                matches = p.stat().st_size == size and hashlib.file_digest(source, 'sha256').hexdigest() == expected
            if not matches:
                raise ValueError(f'SenseVoice pinned asset integrity mismatch: {name}')
        import sherpa_onnx
        if sherpa_onnx.__version__ != '1.13.8':
            raise ValueError('SenseVoice requires sherpa-onnx 1.13.8')
        rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(path/'model.int8.onnx'), tokens=str(path/'tokens.txt'),
            num_threads=threads, provider='cpu', language='auto', use_itn=False)
        self._model, self._key = rec, key
        return rec

    @staticmethod
    def _read_audio(file_path):
        import soundfile as sf
        try:
            samples, rate = sf.read(file_path, dtype='float32')
            if rate == 16000 and samples.ndim == 1:
                return samples
        except (RuntimeError, ValueError):
            pass
        # Preserve the native local binary search order even for GUI launches.
        search = os.pathsep.join(('/opt/homebrew/bin', '/usr/local/bin', *os.get_exec_path()))
        ffmpeg = shutil.which('ffmpeg', path=search)
        if not ffmpeg:
            raise ValueError('SenseVoice needs ffmpeg for non-16kHz-mono audio')
        # Consume mono float PCM directly. Conversion never leaves an audio copy on disk.
        import numpy as np

        converted = subprocess.run(
            [ffmpeg, '-nostdin', '-v', 'error', '-i', str(file_path),
             '-ar', '16000', '-ac', '1', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1'],
            check=True, capture_output=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
        if not converted.stdout or len(converted.stdout) % 4:
            raise ValueError('SenseVoice audio conversion did not produce mono16kHz')
        return np.frombuffer(converted.stdout, dtype='<f4')

    @property
    def local_pcm_capable(self) -> bool:
        return True

    def transcribe_pcm(self, pcm: bytearray, *, model=None, language=None):
        # The existing verified CPU recognizer can consume samples directly.
        # No temporary recording, command process, or network route is involved.
        try:
            if (model not in (None, '', 'sensevoice-small-int8') or type(pcm) is not bytearray
                    or not 0 < len(pcm) <= 16000 * 15 * 2 or len(pcm) % 2):
                raise ValueError('Invalid or oversized local PCM or SenseVoice model')
            import numpy as np
            samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32) / 32768.0
            try:
                with self._lock:
                    rec = self._recognizer()
                    stream = rec.create_stream()
                    stream.accept_waveform(16000, samples)
                    rec.decode_stream(stream)
                    return {'success': True, 'transcript': stream.result.text, 'provider': self.name}
            finally:
                samples.fill(0)
        except (OSError, RuntimeError, ValueError, ImportError, MemoryError):
            return {'success': False, 'transcript': '', 'provider': self.name,
                    'error': 'Local PCM recognition failed'}

    def transcribe(self, file_path, *, model=None, language=None, **extra):
        started = time.perf_counter()
        try:
            if model not in (None, '', 'sensevoice-small-int8'):
                raise ValueError('SenseVoice provider supports only the pinned small INT8 export')
            # The frozen provider always uses auto language and no text correction/hotwords.
            with self._lock:
                t = time.perf_counter()
                rec = self._recognizer()
                loaded = time.perf_counter()
                samples = self._read_audio(file_path)
                audio_ready = time.perf_counter()
                stream = rec.create_stream()
                stream.accept_waveform(16000, samples)
                rec.decode_stream(stream)
                text = stream.result.text
                completed = time.perf_counter()
                logger.debug('SenseVoice recognition completed', extra={'sensevoice_timing': {
                    'load_seconds': loaded-t, 'audio_prepare_seconds': audio_ready-loaded,
                    'inference_seconds': completed-audio_ready, 'total_seconds': completed-started,
                    'samples': len(samples), 'success': True}})
                return {'success': True, 'transcript': text, 'provider': self.name}
        except Exception as exc:
            logger.debug('SenseVoice recognition failed', extra={'sensevoice_timing': {
                'total_seconds': time.perf_counter()-started, 'success': False}})
            return {'success': False, 'transcript': '', 'provider': self.name, 'error': str(exc)}
