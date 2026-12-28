"""Merged path admission preserves byte and link verification."""
import pytest

from pm.store import tree_digest
from tests.scripts.native_links import directory_link
from scripts.bundles.native_prepared import _verified_digest


def test_verified_tree_matches_existing_digest_and_reads_current_bytes(tmp_path):
    root = tmp_path / "payload"
    root.mkdir()
    (root / "module.py").write_text("original")
    cache = root / "__pycache__"
    cache.mkdir()
    (cache / "module.pyc").write_bytes(b"baked cache")
    original = tree_digest(root, include_bytecode=True)
    assert original != tree_digest(root)
    assert _verified_digest(root, root) == original
    (root / "module.py").write_text("modified")
    assert _verified_digest(root, root) != original
    assert _verified_digest(root, root) == tree_digest(root, include_bytecode=True)


def test_escaped_links_in_baked_cache_are_rejected(tmp_path):
    root = tmp_path / "payload"
    cache = root / "__pycache__"
    cache.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "code.pyc").write_bytes(b"outside")
    directory_link(cache / "escaped", outside)
    with pytest.raises(ValueError, match="escaped"):
        _verified_digest(root, root)
