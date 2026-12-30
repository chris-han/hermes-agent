"""Populate sealed build inputs or the optional Windows 4B offline media.

Run from the pinned Agent using python -m scripts.releases.live_voice_assets.
A release source contains <voice>.bf16 and <voice>-{zh,en}.pcm. It must not
be a user profile. The package gets one tensor and previews only. Offline
media never activates an optional pack or changes a user's selection.
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

from gateway.native_duplex import voices
from gateway.native_duplex.assets import Catalog


def inputs(*, offline):
    if voices.DEFAULT not in voices.VOICES:
        raise ValueError("unapproved voice inventory")
    for name, item in voices.VOICES.items():
        if offline == (name != voices.DEFAULT):
            yield name + ".bf16", item.digest + ".bf16", (voices.TENSOR_BYTES, item.digest)
        if not offline:
            for lang, pin in (("zh", item.zh), ("en", item.en)):
                filename = f"{name}-{lang}.pcm"
                yield filename, filename, pin


def prepare(source, *, cache=None, model_root=None):
    if (cache is None) == (model_root is None):
        raise ValueError("choose a single product destination")
    if model_root is not None:
        Catalog.open(voices._directory(model_root))
        target = voices.depot(model_root)
    else:
        target = voices._directory(cache) / "semantier-live-assets"
    directory = target.parent
    if directory.resolve() != directory or source.resolve() != source:
        raise ValueError("invalid offline input location")
    files = list(inputs(offline=model_root is not None))
    if not os.path.lexists(target):
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory, prefix="live-") as work:
            for origin, dest, pin in files:
                (Path(work) / dest).write_bytes(voices._verified(source / origin, *pin))
            Path(work).rename(target)
    if {p.name for p in voices._directory(target).iterdir()} != {dest for _, dest, _ in files}:
        raise ValueError("conflicting existing release")
    for _, dest, pin in files:
        voices._verified(target / dest, *pin)
    return len(files)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cache", type=Path, help="managed build cache, python/runtime")
    group.add_argument("--model-root", type=Path, help="existing verified amphionlive-ort-4b directory")
    args = parser.parse_args()
    count = prepare(args.source, cache=args.cache, model_root=args.model_root)
    print(f"Verified {count} product inputs")


if __name__ == "__main__":
    main()
