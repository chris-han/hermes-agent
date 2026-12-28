"""The native executable, operators and all external ONNX data share one inventory."""
import hashlib

import pytest

from gateway.native_duplex import assets


def digest(value):
    return hashlib.sha256(value).hexdigest()


def test_inventory_is_required_before_opening_any_file(tmp_path):
    base = tmp_path / "models" / "amphionlive-ort-4b"
    base.mkdir(parents=True)
    (base / "inventory.json").write_bytes(b'{"schema":1}')
    with pytest.raises(ValueError, match="inventory"):
        assets.read_catalog(base)
    with pytest.raises(ValueError):
        assets.read_catalog(base / ".." / "missing")


def test_no_unsigned_import_or_outside_asset(tmp_path):
    (tmp_path / "runtime").mkdir()
    (tmp_path / "model").mkdir()
    (tmp_path / "runtime/worker.pyd").write_bytes(b"data")
    qualified = {"runtime/worker.pyd": [4, digest(b"data")]}
    assets.verify_tree(tmp_path, qualified)
    (tmp_path / "runtime/site.py").write_bytes(b"")
    with pytest.raises(ValueError):
        assets.verify_tree(tmp_path, qualified)
    (tmp_path / "runtime/site.py").unlink()
    (tmp_path / "runtime/worker.pyd").write_bytes(b"oops")
    with pytest.raises(ValueError):
        assets.verify_tree(tmp_path, qualified)
    with pytest.raises(ValueError):
        assets.verify_tree(tmp_path, {"../escape": [0, digest(b"")]})


def test_machine_model_lives_under_the_selected_platform_or_profile_owner(tmp_path, monkeypatch):
    import gateway.execution_boundary as boundary
    import hermes_constants
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: tmp_path)
    monkeypatch.setattr(boundary, "current_execution_boundary", lambda: None)
    monkeypatch.setenv("SEMANTIER_LOCAL_STATE_DIR", str(tmp_path / "other"))
    assert assets.model_root() == tmp_path / "models" / "amphionlive-ort-4b"
    monkeypatch.setattr(boundary, "current_execution_boundary", lambda: object())
    assert assets.model_root() == tmp_path / "other" / "models" / "amphionlive-ort-4b"
    monkeypatch.delenv("SEMANTIER_LOCAL_STATE_DIR")
    with pytest.raises(ValueError):
        assets.model_root()
