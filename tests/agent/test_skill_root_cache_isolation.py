from pathlib import Path
from unittest.mock import patch

import pytest

from agent import prompt_builder as pb
from agent.skill_utils import TIER_EXTERNAL
from agent.skill_commands import reload_skills


def make_skill(root: Path, name: str, description: str, conditions: str = '') -> Path:
    path = root / name / 'SKILL.md'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'---\nname: {name}\ndescription: {description}\n{conditions}---\n', encoding='utf-8')
    return path


@pytest.fixture
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)
    yield tmp_path / 'skills', tmp_path / 'external'
    pb.clear_skills_system_prompt_cache(clear_snapshot=True)


def test_app_gated_local_warm_turn_does_not_traverse_external_roots(roots):
    local, external = roots
    make_skill(local, 'local-guide', 'Local guidance', 'requires_apps: [review-app]\n')
    make_skill(external, 'external-guide', 'External guidance')

    def build():
        return pb._build_skills_system_prompt_inner(local, [(TIER_EXTERNAL, external)], {'skill_view'}, None, None)

    assert 'external-guide' in build()
    with (
        patch.object(pb, "_scan_extra_root", side_effect=AssertionError("warm hit traversed an external root")),
        patch.object(pb, "_load_skills_snapshot", side_effect=AssertionError("warm hit read a disk snapshot")),
        patch.object(pb, "_build_skills_manifest", side_effect=AssertionError("warm hit walked a manifest")),
    ):
        assert "external-guide" in build()


def test_external_only_app_gate_rechecks_availability(roots, monkeypatch):
    local, external = roots
    local.mkdir()
    make_skill(external, 'app-guide', 'External app guidance', 'requires_apps: [review-app]\n')
    installed = False
    monkeypatch.setattr(pb, 'skill_matches_apps', lambda fm: installed or not fm.get('requires_apps'))

    def build():
        return pb._build_skills_system_prompt_inner(local, [(TIER_EXTERNAL, external)], {'skill_view'}, None, None)

    assert 'app-guide' not in build()
    with patch.object(pb, "_scan_extra_root", side_effect=AssertionError("app gate rescanned its root")):
        installed = True
        assert 'app-guide' in build()
        installed = False
        assert 'app-guide' not in build()


def test_reload_refreshes_add_remove_and_modify(roots):
    local, external = roots
    gone = make_skill(external, 'gone-guide', 'Will be removed')
    changed = make_skill(external, 'changed-guide', 'Original content')
    local.mkdir()

    def build():
        return pb._build_skills_system_prompt_inner(local, [(TIER_EXTERNAL, external)], {'skill_view'}, None, None)

    assert 'Will be removed' in build()
    assert 'Original content' in build()
    gone.unlink()
    changed.write_text('---\nname: changed-guide\ndescription: Updated content\n---\n', encoding='utf-8')
    make_skill(external, 'new-guide', 'Added content')
    assert 'Original content' in build()
    reload_skills()
    index = build()
    assert 'gone-guide' not in index
    assert 'Updated content' in index
    assert 'Added content' in index


def test_app_gated_cache_keeps_skill_roots_isolated_when_snapshot_is_replaced(roots, monkeypatch):
    local, alternate = roots
    make_skill(local, 'local-guide', 'Local guidance', 'requires_apps: [review-app]\n')
    make_skill(alternate, 'alternate-guide', 'Alternate guidance')
    monkeypatch.setattr(pb, 'skill_matches_apps', lambda fm: True)

    def build(root):
        return pb.build_skills_system_prompt(available_tools={'skill_view'}, skills_dir_override=root)

    assert 'local-guide' in build(local)
    assert 'alternate-guide' in build(alternate)
    result = build(local)
    assert 'local-guide' in result
    assert 'alternate-guide' not in result


def test_cold_snapshot_rejects_another_root_even_with_matching_manifest(roots, monkeypatch):
    local, alternate = roots
    make_skill(local, 'local-guide', 'Local guidance')
    make_skill(alternate, 'alternate-guide', 'Alternate guidance')
    monkeypatch.setattr(pb, '_build_skills_manifest', lambda root: {})

    def build(root):
        return pb.build_skills_system_prompt(available_tools={'skill_view'}, skills_dir_override=root)

    assert 'local-guide' in build(local)
    pb.clear_skills_system_prompt_cache()
    index = build(alternate)
    assert 'alternate-guide' in index
    assert 'local-guide' not in index


@pytest.mark.parametrize('reverse', [False, True])
def test_concurrent_root_aliases_and_profiles(roots, monkeypatch, reverse):
    from concurrent.futures import ThreadPoolExecutor

    local, alternate = roots
    other_profile = local.parent / 'another-profile' / 'skills'
    rows = [(local, 'local-guide'), (alternate, 'alternate-guide'), (other_profile, 'profile-guide')]
    for root, name in rows:
        make_skill(root, name, 'Only this root', 'requires_apps: [review-app]\n')
    alias = local.parent / 'alias'
    alias.symlink_to(local, target_is_directory=True)
    rows += [(alias, 'local-guide')]
    monkeypatch.setattr(pb, 'skill_matches_apps', lambda fm: True)
    if reverse:
        rows.reverse()

    def check(row):
        root, name = row
        index = pb.build_skills_system_prompt(available_tools={'skill_view'}, skills_dir_override=root)
        assert name in index
        assert all(other not in index for _, other in rows if other != name)

    for row in rows:
        check(row)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(check, rows * 8))


def test_reload_cannot_republish_an_inflight_stale_build(roots, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    local, _ = roots
    make_skill(local, 'guide', 'Old content')
    monkeypatch.setattr(pb, '_build_skills_manifest', lambda root: {})
    old_entry_parsed = Event()
    finish_old_build = Event()
    parse = pb._parse_skill_file

    def hold_old_build(path, **kwargs):
        result = parse(path, **kwargs)
        if result[2] == 'Old content':
            old_entry_parsed.set()
            assert finish_old_build.wait(10)
        return result

    monkeypatch.setattr(pb, '_parse_skill_file', hold_old_build)

    def build():
        return pb.build_skills_system_prompt(available_tools={'skill_view'}, skills_dir_override=local)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(build)
        try:
            assert old_entry_parsed.wait(10)
            make_skill(local, 'guide', 'New content')
            reload_skills()
        finally:
            finish_old_build.set()
        assert 'Old content' in pending.result(timeout=10)

    assert 'New content' in build()
    pb.clear_skills_system_prompt_cache()
    assert 'New content' in build()


def test_managed_generation_replaces_warm_rows(roots, monkeypatch):
    from tools import skill_review_capture

    local, external = roots
    make_skill(local, 'guide', 'Bundled content')
    managed_file = make_skill(external, 'guide', 'Managed first')
    revision = 1
    monkeypatch.setattr(skill_review_capture, 'managed_skill_index', lambda: {'guide': managed_file.parent})
    monkeypatch.setattr(skill_review_capture, 'generation', lambda: {'guide': revision})

    def build():
        return pb.build_skills_system_prompt(available_tools={'skill_view'}, skills_dir_override=local)

    assert 'Managed first' in build()
    assert 'Bundled content' not in build()
    make_skill(external, 'guide', 'Managed second')
    revision = 2
    index = build()
    assert 'Managed second' in index
    assert 'Managed first' not in index
