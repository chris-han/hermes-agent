"""Exercise the final archive independently of the preparer's source check."""
import hashlib
import json
import zipfile

import pytest

from scripts.releases import windows_host as host


def _digest(data):
    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def release(tmp_path, monkeypatch):
    repo = tmp_path / "agent"
    parent = repo / "semantier-runtime"
    source = "src/services/deterministic_rule_evaluator.py"
    row = {"path": source, "sha256": _digest(b"client")}
    spec = json.dumps({"files": [row], "parent_commit": "1"*40}).encode()
    monkeypatch.setattr(host.composition, "DESKTOP_SOURCES", frozenset({source}))
    monkeypatch.setattr(host, "voice_inputs", lambda: {"default.bf16": (3, _digest(b"one"))})
    product = {
        "semantier-runtime/" + source: b"client",
        "semantier-runtime/composition.json": spec,
        "hermes_cli/windows_desktop_directory.py": b"bootstrap",
        "hermes_cli/config_home.py": b"directory owner",
        "gateway/native_duplex/voice_catalog.py": b"catalog",
        "gateway/native_duplex/notices/AmphionLive-LICENSE.txt": b"license",
        "gateway/native_duplex/notices/AmphionLive-NOTICE.txt": b"notice",
    }
    for key, body in product.items():
        (repo / key).parent.mkdir(parents=True, exist_ok=True)
        (repo / key).write_bytes(body)
    inputs = tmp_path / "cache"
    inputs.mkdir()
    (inputs / "default.bf16").write_bytes(b"one")
    assert parent.is_dir()
    files = {host.AGENT + name: body for name, body in product.items()}
    files[host.LIVE + "default.bf16"] = b"one"
    files["AppxManifest.xml"] = (
        b'<Package xmlns="urn:msix"><Dependencies><TargetDeviceFamily Name="Windows.Desktop" '
        b'MinVersion="10.0.19045.0"/></Dependencies></Package>'
    )
    manifest = {}
    for i, name in enumerate(("index.html", "src/sdk/plugin-sdk-entry.ts", "src/sdk/react-entry.ts",
                              "src/sdk/react-dom-entry.ts")):
        manifest[name] = {"isEntry": True, "file": f"assets/entry{i}.js"}
        files[host.DIST + manifest[name]["file"]] = b"export default {}"
    files[host.DIST + "renderer-manifest.json"] = json.dumps(manifest).encode()
    for name in ("electron-main.mjs", "electron-preload.js", "preview-guest-preload.js"):
        files[host.DIST + name] = b"export default {}"
    return repo, inputs, files


def _pack(repo, files):
    package = repo.parent / "local.msix"
    with zipfile.ZipFile(package, "w") as z:
        for key, body in files.items():
            z.writestr(key, body)
    return package


def test_candidate_and_final_archive(release):
    repo, inputs, files = release
    host.verify_inputs(repo, inputs)
    host.verify_package(repo, _pack(repo, files))
    (inputs / "default.bf16").write_bytes(b"two")
    with pytest.raises(ValueError):
        host.verify_inputs(repo, inputs)


_SOURCE = host.AGENT + "semantier-runtime/src/services/deterministic_rule_evaluator.py"
_GRAPH = host.DIST + "renderer-manifest.json"


@pytest.mark.parametrize(("path", "replacement"), [
    pytest.param(host.LIVE + "default.bf16", b"two", id="tamper"),
    pytest.param(_SOURCE, b"edited", id="parent"),
    pytest.param(_SOURCE.replace("deterministic_rule_evaluator", "rogue"), b"extra", id="parent-extra"),
    pytest.param(_SOURCE.upper(), b"shadow", id="shadow"),
    pytest.param(host.LIVE + "another.bf16", b"two", id="voice-extra"),
    pytest.param(host.AGENT + "hermes_cli/windows_desktop_directory.py", None, id="startup"),
    pytest.param(host.AGENT + "hermes_cli/config_home.py", b"changed", id="directory-owner"),
    pytest.param(host.AGENT + "gateway/native_duplex/voice_catalog.py", b"another", id="catalog"),
    pytest.param(host.AGENT + "gateway/native_duplex/notices/AmphionLive-NOTICE.txt", None, id="notice"),
    pytest.param(host.DIST + "electron-main.mjs", b"semantier:tender-review", id="main"),
    pytest.param(host.DIST + "electron-preload.js", b"tender_journey", id="preload"),
    pytest.param(host.DIST + "assets/entry0.js", b"require('react-dom')", id="chunk"),
    pytest.param(host.DIST + "assets/tender-review-worker.js", b"extra", id="worker"),
])
def test_refuse_final_archive_drift(release, path, replacement):
    repo, _, files = release
    if replacement is None:
        del files[path]
    else:
        files[path] = replacement
    with pytest.raises(ValueError):
        host.verify_package(repo, _pack(repo, files))


@pytest.mark.parametrize(("path", "old", "new"), [
    pytest.param("AppxManifest.xml", b"19045", b"22621", id="windows11"),
    pytest.param("AppxManifest.xml", b"<Dependencies>", b"<Dependencies><Copilot/>", id="copilot"),
    pytest.param(_GRAPH, b"entry0", b"tender-case-review", id="renderer"),
    pytest.param(_GRAPH, b"plugin-sdk", b"other", id="sdk"),
])
def test_refuse_changed_dependencies(release, path, old, new):
    repo, _, files = release
    assert old in files[path]
    files[path] = files[path].replace(old, new)
    with pytest.raises(ValueError):
        host.verify_package(repo, _pack(repo, files))
