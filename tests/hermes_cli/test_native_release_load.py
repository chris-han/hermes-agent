"""Actual verified-source import, stale same-size bytecode and tamper controls."""
import importlib.util
import os
import py_compile
import sys

import pytest

from hermes_cli.native_release_load import (
    capture_native_release_load, native_entry_loader, native_source_scope,
)


def make_package(root):
    root.mkdir()
    (root / "plugin.yaml").write_text('name: native_fixture\nversion: "0.1.0"\nkind: standalone\n'
                                      'exact_market_release: true\ndevice_operations: [native.fixture]\n')
    (root / "__init__.py").write_text("from .child import value\n")
    child = root / "child.py"
    child.write_text("value = 'old'\n")
    previous = child.stat()
    py_compile.compile(str(child), doraise=True)
    child.write_text("value = 'new'\n")
    os.utime(child, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    return child


def load(root, witness, name):
    spec = importlib.util.spec_from_file_location(name, root/"__init__.py",
        loader=native_entry_loader(name, witness), submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        with native_source_scope(name, witness):
            spec.loader.exec_module(module)
        return module
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                sys.modules.pop(key, None)


def test_native_source_ignores_stale_bytecode_and_rejects_changed_import(tmp_path):
    root = tmp_path / "native_fixture"
    child = make_package(root)
    witness = capture_native_release_load(root)
    assert witness.entry_sha256 and witness.content_hash.startswith("sha256:")
    assert load(root, witness, "fixture_native_source").value == "new"
    assert capture_native_release_load(root) == witness
    child.write_text("value = 'bad'\n")
    with pytest.raises(ImportError):
        load(root, witness, "fixture_native_tampered")


def test_ordinary_renderer_or_setup_package_no_native_load_witness(tmp_path):
    root = tmp_path / "native_fixture"
    make_package(root)
    manifest = root / "plugin.yaml"
    original = manifest.read_text()
    for extra in ("renderer_module: fixture.js\n", "local_setup: fixture\n", "operations: []\n"):
        manifest.write_text(original + extra)
        assert capture_native_release_load(root) is None


def test_incumbent_hermes_manager_exports_only_current_loaded_native_source(tmp_path):
    from hermes_cli.plugins import PluginManager
    from hermes_cli.plugins_manifest import PluginManifest

    home = tmp_path / "home"
    home.mkdir()
    root = home / "plugins/native_fixture"
    root.parent.mkdir()
    child = make_package(root)
    (root / "__init__.py").write_text("from .child import value\ndef register(ctx): pass\ndef protected_registrations(*args): return value\n")
    witness = capture_native_release_load(root)
    manager = PluginManager(scope_key=str(home))
    manifest = PluginManifest(name="native_fixture", version="0.1.0", source="user", path=str(root))
    manager._load_plugin(manifest)
    module, loaded, factory = manager.native_operation_export(root, witness.content_hash, witness.entry_sha256)
    assert module.value == factory() == "new" and loaded == witness
    child.write_text("value = 'bad'\n")
    with pytest.raises(PermissionError):
        manager.native_operation_export(root, witness.content_hash, witness.entry_sha256)
