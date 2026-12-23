"""Tests for the per-profile Projects store (hermes_cli/projects_db)."""

from __future__ import annotations

import os

import pytest

from hermes_cli import projects_db as pdb


@pytest.fixture
def conn(tmp_path):
    c = pdb.connect(db_path=tmp_path / "projects.db")
    try:
        yield c
    finally:
        c.close()






def test_discovery_policy_change_clears_only_discovered_rows(conn):
    project_id = pdb.create_project(conn, name="Explicit", folders=["/www/explicit"])
    pdb.record_discovered_repos(
        conn, [("/www/scanned", "scanned")], policy_key="policy-a"
    )

    assert pdb.reconcile_discovered_repos_policy(conn, "policy-b") is True
    assert pdb.list_discovered_repos(conn) == []
    assert pdb.get_project(conn, project_id) is not None
    assert pdb.get_discovery_policy_key(conn) == "policy-b"






def test_create_get_list(conn):
    pid = pdb.create_project(conn, name="Hermes Agent", folders=["/tmp/hermes"])
    proj = pdb.get_project(conn, pid)

    assert proj is not None
    assert proj.slug == "hermes-agent"
    assert proj.name == "Hermes Agent"
    # First folder becomes primary.
    assert proj.primary_path == os.path.abspath("/tmp/hermes")
    assert [f.path for f in proj.folders] == [os.path.abspath("/tmp/hermes")]
    assert proj.folders[0].is_primary is True

    # Lookup by slug too.
    assert pdb.get_project(conn, "hermes-agent").id == pid
    assert len(pdb.list_projects(conn)) == 1












def test_project_for_path_skips_archived(conn):
    pid = pdb.create_project(conn, name="P", folders=["/www/app"])
    pdb.archive_project(conn, pid)

    assert pdb.project_for_path(conn, "/www/app/src") is None
    # Archived hidden from the default list but visible with include_archived.
    assert pdb.list_projects(conn) == []
    assert len(pdb.list_projects(conn, include_archived=True)) == 1

    pdb.restore_project(conn, pid)
    assert pdb.project_for_path(conn, "/www/app/src").id == pid


def test_create_dedups_by_primary_path(conn):
    pid = pdb.create_project(conn, name="GeoTrace", folders=["/www/geotrace"])

    # Same folder again (any name): refused, existing project named in error.
    with pytest.raises(ValueError, match="already belongs to project 'geotrace'"):
        pdb.create_project(conn, name="GeoTrace", folders=["/www/geotrace"])
    with pytest.raises(ValueError, match="already belongs"):
        pdb.create_project(conn, name="Other Name", primary_path="/www/geotrace")

    # Trailing-separator spelling of the same folder is still a duplicate.
    with pytest.raises(ValueError, match="already belongs"):
        pdb.create_project(conn, name="GeoTrace", primary_path="/www/geotrace/")

    # Deliberate duplicates stay possible.
    dup = pdb.create_project(
        conn, name="GeoTrace", folders=["/www/geotrace"], allow_duplicate_path=True
    )
    assert dup != pid
    assert len(pdb.list_projects(conn)) == 2


def test_create_dedup_ignores_archived_and_other_paths(conn):
    pid = pdb.create_project(conn, name="App", folders=["/www/app"])
    pdb.archive_project(conn, pid)

    # Archived project no longer blocks the path.
    fresh = pdb.create_project(conn, name="App", folders=["/www/app"])
    assert fresh != pid

    # Different folder is never a collision; folder-less projects don't match.
    pdb.create_project(conn, name="Elsewhere", folders=["/www/other"])
    pdb.create_project(conn, name="No Folder")


def test_find_by_primary_path(conn):
    pid = pdb.create_project(conn, name="App", folders=["/www/app"])

    assert pdb.find_by_primary_path(conn, "/www/app").id == pid
    assert pdb.find_by_primary_path(conn, "/www/app/").id == pid
    assert pdb.find_by_primary_path(conn, "/www/nope") is None
    assert pdb.find_by_primary_path(conn, "") is None






def test_per_profile_isolation(tmp_path):
    # Two distinct DB paths stand in for two profiles' HERMES_HOME.
    a = pdb.connect(db_path=tmp_path / "a" / "projects.db")
    b = pdb.connect(db_path=tmp_path / "b" / "projects.db")
    try:
        pdb.create_project(a, name="Only In A", folders=["/a"])
        pdb.record_discovered_repos(a, [("/a/scanned", "scanned")])

        assert [p.slug for p in pdb.list_projects(a)] == ["only-in-a"]
        assert pdb.list_projects(b) == []
        assert [row["root"] for row in pdb.list_discovered_repos(a)] == [
            os.path.abspath("/a/scanned")
        ]
        assert pdb.list_discovered_repos(b) == []
    finally:
        a.close()
        b.close()



def test_host_link_is_explicit_correlated_and_revision_fenced(tmp_path):
    from hermes_cli import projects_db as pdb
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    with pdb.connect_closing(tmp_path / 'projects.db') as conn:
        a_id = pdb.create_project(conn, name='Same name', folders=[str(a)])
        b_id = pdb.create_project(conn, name='Same name', folders=[str(b)])
        link = dict(issuer='https://example.test', organization_id='org-a',
                    workspace_id='ws-a', actor_id='actor-a', remote_project_id='p_remote_a',
                    remote_binding_revision='rev-a')
        assert pdb.get_host_link(conn, a_id) == {'revision': 0, 'link': None}
        expected = {'revision': 1, 'link': link}
        assert pdb.set_host_link(conn, a_id, expected_revision=0, link=link) == expected
        assert pdb.get_host_link(conn, a_id) == expected
        with pytest.raises(ValueError):
            pdb.set_host_link(conn, b_id, expected_revision=0, link=link)
        with pytest.raises(ValueError):
            pdb.set_host_link(conn, a_id, expected_revision=0, link=None)
        with pytest.raises(ValueError):
            pdb.set_host_link(conn, b_id, expected_revision=0, link={**link, 'root': '/private/root'})
        assert pdb.set_host_link(conn, a_id, expected_revision=1, link=None) == {'revision': 2, 'link': None}
        with pytest.raises(ValueError):
            pdb.set_host_link(conn, a_id, expected_revision=0, link=link)
        assert pdb.get_host_link(conn, b_id) == {'revision': 0, 'link': None}
        assert pdb.get_project(conn, a_id).primary_path == str(a)
        assert pdb.get_project(conn, b_id).primary_path == str(b)
        pdb.archive_project(conn, b_id)
        with pytest.raises(ValueError):
            pdb.set_host_link(conn, b_id, expected_revision=0, link=link)

def test_hosted_root_binding_is_explicit_versioned_and_noncopying(tmp_path):
    from hermes_cli import projects_db as pdb
    a, b = tmp_path / 'a', tmp_path / 'b'
    a.mkdir()
    b.mkdir()
    (a / 'same.txt').write_text('a')
    (b / 'same.txt').write_text('b')
    with pdb.connect_closing(tmp_path / 'projects.db') as conn:
        ai = pdb.create_project(conn, name='Same', folders=[str(a)])
        bi = pdb.create_project(conn, name='Same')
        assert pdb.get_project_root_binding(conn, ai) == {'revision': 0, 'root': None}
        assert pdb.set_project_root_binding(conn, ai, expected_revision=0, root=str(a)) == {'revision': 1, 'root': str(a)}
        with pytest.raises(ValueError):
            pdb.set_project_root_binding(conn, bi, expected_revision=0, root=str(a))
        assert pdb.set_project_root_binding(conn, bi, expected_revision=0, root=str(b)) == {'revision': 1, 'root': str(b)}
        assert pdb.get_project(conn, bi).primary_path == str(b)
        with pytest.raises(ValueError):
            pdb.set_project_root_binding(conn, ai, expected_revision=0, root=None)
        assert pdb.set_project_root_binding(conn, ai, expected_revision=1, root=None) == {'revision': 2, 'root': None}
        assert (a / 'same.txt').read_text() == 'a'
        assert (b / 'same.txt').read_text() == 'b'
        pdb.archive_project(conn, bi)
        with pytest.raises(ValueError):
            pdb.get_project_root_binding(conn, bi)

def test_hosted_project_owner_claim_and_task_are_scope_fenced(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    owner = {'organization_id': 'a', 'workspace_id': 'w', 'actor_id': 'u'}
    foreign = {**owner, 'organization_id': 'b'}
    with pdb.connect_closing(tmp_path / 'projects.db') as conn:
        legacy = pdb.create_project(conn,name='Existing')
        a = pdb.create_project(conn,name='A',hosted_owner=owner)
        b = pdb.create_project(conn,name='B',hosted_owner=owner)
        assert [p.id for p in pdb.list_hosted_projects(conn,owner=foreign)] == []
        assert {p.id for p in pdb.list_hosted_projects(conn,owner=owner)} == {a,b}
        with pytest.raises(ValueError):
            pdb.get_hosted_project(conn,legacy,owner=owner)
        with pytest.raises(ValueError):
            pdb.get_hosted_project(conn,a,owner=foreign)
        pdb.set_project_root_binding(conn,a,expected_revision=0,root=str(root))
        expected={'revision':1,'project_binding_revision':1}
        assert pdb.set_hosted_project_task(conn,a,'existing-session',owner=owner,
            expected_revision=0,project_binding_revision=1)==expected
        assert pdb.get_hosted_project_task(conn,a,'existing-session',owner=owner)==expected
        with pytest.raises(ValueError):
            pdb.get_hosted_project_task(conn,a,'existing-session',owner=foreign)
        pdb.set_project_root_binding(conn,a,expected_revision=1,root=None)
        with pytest.raises(ValueError):
            pdb.get_hosted_project_task(conn,a,'existing-session',owner=owner)
        pdb.set_project_root_binding(conn,a,expected_revision=2,root=str(root))
        with pytest.raises(ValueError):
            pdb.get_hosted_project_task(conn,a,'existing-session',owner=owner)
        assert pdb.set_hosted_project_task(conn,a,'existing-session',owner=owner,
            expected_revision=1,project_binding_revision=3)=={'revision':2,'project_binding_revision':3}
