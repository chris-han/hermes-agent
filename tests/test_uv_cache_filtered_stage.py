from pathlib import Path

import pytest

from pm.uv_cache_prune import prune_uv_cache_to_lock
from scripts.bundles.native import stage_uv_cache


def _file(path, content=b"fixture"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def _inventory(root):
    return {path.relative_to(root).as_posix(): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("selected", [None, {"Keep-Package"}])
def test_filtered_stage_matches_original_copy_then_prune(tmp_path, selected):
    repo, source = tmp_path / "repo", tmp_path / "cache"
    repo.mkdir()
    (repo / "uv.lock").write_text('[[package]]\nname = "keep-package"\n[[package]]\nname = "other-locked"\n')
    (repo / "pyproject.toml").write_text('[build-system]\nrequires = ["wheel>=0.40"]\n')
    for name in ("keep_package", "other_locked", "wheel", "stale"):
        _file(source / "archive-v0" / name / (name + "-1.0.dist-info") / "METADATA")
        _file(source / "archive-v0" / name / "package.py")
        _file(source / "wheels-v5/pypi" / name / "a.whl")
        _file(source / "sdists-v9/pypi" / name / "revision.http")
        _file(source / "sdists-v9/pypi" / name / "revision/src/source.py")
        _file(source / "sdists-v9/pypi" / name / "revision/a.whl")
    _file(source / "archive-v0/unknown/random-file")
    _file(source / "unrecognized-v1/unknown")
    before = _inventory(source)

    baseline = tmp_path / "baseline"
    stage_uv_cache(source, baseline)
    expected_pruned = prune_uv_cache_to_lock(baseline, repo, selected_packages=selected)
    optimized = tmp_path / "optimized"
    actual_pruned = stage_uv_cache(source, optimized, source_repo=repo, selected_packages=selected)
    assert actual_pruned == expected_pruned
    assert _inventory(optimized) == _inventory(baseline)
    assert _inventory(source) == before
    assert (optimized / "sdists-v9/pypi/keep_package/revision/a.whl").is_file()
    assert not (optimized / "sdists-v9/pypi/keep_package/revision/src").exists()
    assert (optimized / "wheels-v5/pypi/wheel/a.whl").is_file()
    assert (optimized / "archive-v0/unknown/random-file").is_file()


def test_opaque_archive_bucket_changed_to_required_during_copy(tmp_path, monkeypatch):
    import shutil
    repo, source = tmp_path / "repo", tmp_path / "cache"
    repo.mkdir()
    (repo / "uv.lock").write_text('[[package]]\nname = "keep"\n')
    bucket = source / "archive-v0" / "opaque"
    marker = bucket / "stale-1.0.dist-info" / "METADATA"
    _file(marker)
    _file(bucket / "package.py")
    original = shutil.copytree
    changed = False
    def mutate_then_copy(src, dst, *args, **kwargs):
        nonlocal changed
        if Path(src) == source and not changed:
            changed = True
            marker.parent.rename(bucket / "keep-1.0.dist-info")
        return original(src,dst,*args,**kwargs)
    monkeypatch.setattr(shutil,"copytree",mutate_then_copy)
    optimized = tmp_path / "optimized"
    assert stage_uv_cache(source, optimized, source_repo=repo) == 0
    baseline = tmp_path / "baseline"
    stage_uv_cache(source, baseline)
    assert prune_uv_cache_to_lock(baseline, repo) == 0
    assert _inventory(optimized) == _inventory(baseline)
