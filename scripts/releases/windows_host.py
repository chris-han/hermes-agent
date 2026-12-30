"""Check pinned Windows inputs before reservation and final MSIX bytes after assembly."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

if __name__ == "__main__":
    # Isolated stdlib Python, from the controller at the exact Agent revision.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.bundles import parent_composition as composition
from scripts.releases.live_voice_assets import inputs
from gateway.native_duplex.voices import _verified

AGENT = "app/resources/agent-payload/hermes-agent/"
PARENT = AGENT + "semantier-runtime/"
LIVE = PARENT + "assets/live-voices/"
DIST = "app/resources/app.asar.unpacked/dist/"
_PINNED_INPUTS = (
    "hermes_cli/windows_desktop_directory.py",
    "hermes_cli/config_home.py",
    "gateway/native_duplex/voice_catalog.py",
    "gateway/native_duplex/notices/AmphionLive-LICENSE.txt",
    "gateway/native_duplex/notices/AmphionLive-NOTICE.txt",
)
_ENTRY_POINTS = {"index.html", "src/sdk/plugin-sdk-entry.ts", "src/sdk/react-entry.ts", "src/sdk/react-dom-entry.ts"}
_RETIRED = re.compile(rb"/tender-(?:law-review|case-review|gold-workbench)|tender_journey|semantier:tender-", re.IGNORECASE)
_REQUIRE = re.compile(rb"""\b(?:__)?require\d*\s*\(\s*['"]react(?:-dom)?(?:/[^'"]*)?['"]\s*\)""")


def voice_inputs():
    return {filename: pin for _, filename, pin in inputs(offline=False)}


def _sources(repo: Path):
    parent = repo / "semantier-runtime"
    manifest = composition.verify(parent)
    composition.verify_desktop_sources(parent, manifest)
    for name in _PINNED_INPUTS:
        if not (repo / name).is_file() or not (repo / name).stat().st_size:
            raise ValueError(f"Missing signed Desktop source {name}")
    return {item["path"]: item["sha256"] for item in manifest["files"] if item["path"].startswith("src/")}


def verify_inputs(repo: Path, cache: Path):
    _sources(repo)
    for name, pin in voice_inputs().items():
        _verified(cache / name, *pin)


def _manifest(xml: bytes):
    root = ElementTree.fromstring(xml)
    targets = [(node.get("Name"), node.get("MinVersion")) for node in root.iter() if
               node.tag.rsplit("}", 1)[-1] == "TargetDeviceFamily"]
    if targets != [("Windows.Desktop", "10.0.19045.0")] or "copilot" in ElementTree.tostring(root, encoding="unicode").lower():
        raise ValueError("Expected the Windows 10 22H2 Desktop floor and no Copilot dependency")


def _renderer(package: ZipFile, files: set[str]):
    raw = package.read(DIST + "renderer-manifest.json")
    if b"tender" in raw.lower() or any("tender" in key.lower() for key in files if key.startswith(DIST)):
        raise ValueError("Renderer contains a built-in application")
    manifest = json.loads(raw)
    if not _ENTRY_POINTS.issubset(name for name, item in manifest.items() if item.get("isEntry") is True):
        raise ValueError("Incomplete renderer SDK")
    for item in manifest.values():
        key = DIST + item["file"]
        if key not in files or not package.getinfo(key).file_size:
            raise ValueError("Missing renderer asset " + key)
    for name in ("electron-main.mjs", "electron-preload.js", "preview-guest-preload.js"):
        if DIST + name not in files or not package.getinfo(DIST + name).file_size:
            raise ValueError("Missing desktop program " + name)
    for key in files:
        if not key.startswith(DIST) or not key.endswith((".js", ".mjs", ".cjs")):
            continue
        body = package.read(key)
        if _RETIRED.search(body):
            raise ValueError("Built-in application code in " + key)
        if key.startswith(DIST + "assets/") and _REQUIRE.search(body):
            raise ValueError("CommonJS React in " + key)


def verify_package(repo: Path, path: Path):
    pins = _sources(repo)
    voices = voice_inputs()
    with ZipFile(path) as package:
        names = [entry.filename for entry in package.infolist() if not entry.is_dir()]
        files = set(names)
        if len(names) != len({k.casefold() for k in names}) or any(
            "\\" in k or k.startswith("/") or ".." in k.split("/") for k in names
        ):
            raise ValueError("Ambiguous package paths")
        _manifest(package.read("AppxManifest.xml"))
        _renderer(package, files)
        for prefix, relative in ((PARENT + "src/", {PARENT + k for k in pins}), (LIVE, {LIVE + k for k in voices})):
            if {k for k in files if k.casefold().startswith(prefix)} != relative:
                raise ValueError("Changed package inventory under " + prefix)
        for name in (*_PINNED_INPUTS, "semantier-runtime/composition.json"):
            if AGENT + name not in files or package.read(AGENT + name) != (repo / name).read_bytes():
                raise ValueError("Changed pinned input " + name)
        for key, digest in pins.items():
            if hashlib.sha256(package.read(PARENT + key)).hexdigest() != digest:
                raise ValueError("Changed embedded Runtime source " + key)
        for key, (length, digest) in voices.items():
            if (package.getinfo(LIVE + key).file_size != length or
                    hashlib.sha256(package.read(LIVE + key)).hexdigest() != digest):
                raise ValueError("Changed Live asset " + key)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--inputs", type=Path)
    choice.add_argument("--package", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    if args.inputs:
        verify_inputs(root, args.inputs)
    else:
        verify_package(root, args.package)
    print("Windows host verification passed")
