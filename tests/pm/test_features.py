"""pm.features: the frozen bundle feature set (enabled-features.json).

Lazy installs OFF = the bundle's feature list is FROZEN to the file the
bundle wrote (the EXACT extras that installed on that target); pm sync
never deviates and never installs a plugin member.
"""

from __future__ import annotations

import pytest

import pm.features as feats


@pytest.fixture
def rooted(tmp_path, monkeypatch):
    """Point features_path at a temp runtime dir (store_root().parent)."""
    store = tmp_path / "tools"
    store.mkdir()
    monkeypatch.setattr("pm.paths.store_root", lambda: store)
    return tmp_path


def test_write_then_read_roundtrip(rooted):
    assert feats.read_features() is None
    path = feats.write_features(["web", "acp", "web"])
    assert path.is_file()
    got = feats.read_features()
    assert got == ["acp", "web"]  # sorted, deduped
    path.write_text("{ not json", encoding="utf-8")
    assert feats.read_features() is None




def test_features_path_in_bundle_uses_payload_root(rooted):
    payload = rooted / "payload"
    payload.mkdir()
    assert feats.features_path(payload) == payload / "enabled-features.json"


def test_sync_venv_refuses_outside_frozen_extras(rooted, monkeypatch):
    feats.write_features(["web", "acp"])


    import pm.install as ensure_mod
    from pm.package import InstallError

    monkeypatch.setattr(ensure_mod, "lazy_installs_allowed", lambda: False)
    with pytest.raises(InstallError) as exc:
        ensure_mod.sync_venv(["slack"], explicit=True)
    assert "frozen" in str(exc.value) or "outside" in str(exc.value)
    from pm import receipt
    saved = receipt.latest()
    assert saved["refusal"]["code"] == "lazy-install"
    assert saved["outcome"] == "failed" and saved["exit_code"] != 0
    assert saved["steps"][-1]["ok"] is False
    assert "slack" in saved["steps"][-1]["detail"]
    assert "hermes pm install" in saved["steps"][-1]["detail"]


def test_sync_venv_allows_frozen_extras_when_lazy_off(rooted, monkeypatch):
    feats.write_features(["web"])

    from pm import paths
    from pm.lock import Facts
    from pm.environments import install_state_dir, runtime_facts_path

    import pm.install as ensure_mod

    # Matching stamp alone cannot certify a vanished environment. Reuse only
    # the recorded selection while retaining the disabled acquisition policy.
    repo = rooted / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    environment = install_state_dir(repo) / "environments" / "frozen" / "venv"
    environment.mkdir(parents=True)
    (environment / "pyvenv.cfg").write_text("home = fixture\n")
    Facts(runtime_facts_path(repo)).record_state("venv", "stamp", ["web"], environment=environment)
    monkeypatch.setattr(ensure_mod, "lazy_installs_allowed", lambda: False)
    venv_pkg = ensure_mod.get_package("venv")
    monkeypatch.setattr(
        venv_pkg, "expected_stamp", lambda extras: "stamp"
    )
    monkeypatch.setattr(venv_pkg, "apply", lambda *args, **kwargs: pytest.fail("current frozen environment rebuilt"))
    ensure_mod.sync_venv(["web"])
    (environment / "pyvenv.cfg").unlink()
    from pm.package import InstallError
    with pytest.raises(InstallError, match="lazy installs are disabled"):
        ensure_mod.sync_venv(["web"])


@pytest.mark.parametrize("member", [False, True])
@pytest.mark.parametrize("immutable_host", [False, True])
def test_frozen_baked_selection_admits_only_unchanged_dependencies(rooted, monkeypatch, member, immutable_host):
    """The native explicit Marketplace publication must not download a new member."""
    from pm import install, paths, receipt
    from pm.lock import Facts
    from pm.package import InstallError
    from pm.plugin_inputs import Selection

    home = rooted / "home"
    plugin = home / "plugins" / "candidate"
    plugin.mkdir(parents=True)
    config = home / "config.yaml"
    config.write_text("{}\n", encoding="utf-8")
    manifest = "name: candidate\n"
    if member:
        manifest += "python_dependencies: [new-required-package==1.0]\n"
    (plugin / "plugin.yaml").write_text(manifest, encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    repo = rooted / "repo"
    (repo / "venv").mkdir(parents=True)
    (repo / "venv" / "pyvenv.cfg").write_text("home = fixture\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname="base"\nversion="1"\n[project.optional-dependencies]\nfeishu=[]\n', encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    feats.write_features(["feishu"])
    if immutable_host:
        (repo / "install-stamp.json").write_text('{"distribution":"docker","dependencyEnvironment":"immutable-host"}', encoding="utf-8")
    package = install.get_package("venv")
    fact_path = paths.facts_path()
    Facts(fact_path).record_state("venv", package.expected_stamp(["feishu"], plugin_dirs=[]), ["feishu"])
    before = fact_path.read_bytes()
    monkeypatch.setattr(install, "lazy_installs_allowed", lambda: immutable_host)
    monkeypatch.setattr(package, "apply", lambda *args, **kwargs: pytest.fail("frozen admission attempted a build"))
    selection = Selection({"home": str(home), "enabled": ["candidate"], "disabled": [], "extra_dirs": []})
    if member:
        with pytest.raises(InstallError, match="frozen"):
            install.sync_venv(explicit=True, plugins=selection)
        assert config.read_text() == "{}\n"
        assert receipt.latest()["outcome"] == "failed"
    else:
        install.sync_venv(explicit=True, plugins=selection)
        assert "candidate" in config.read_text()
        assert receipt.latest()["outcome"] == "ok"
        assert not receipt.latest()["venv_rebuild"]["ok"]
    assert fact_path.read_bytes() == before


def test_immutable_host_refuses_missing_base_and_explicit_repair(rooted, monkeypatch):
    from pm import install, paths
    from pm.package import InstallError

    repo = rooted / "repo"
    repo.mkdir()
    (repo / "install-stamp.json").write_text('{"distribution":"docker","dependencyEnvironment":"immutable-host"}', encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname="base"\nversion="1"\n[project.optional-dependencies]\nfeishu=[]\n', encoding="utf-8")
    (repo / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    monkeypatch.setattr(install, "lazy_installs_allowed", lambda: True)
    package = install.get_package("venv")
    monkeypatch.setattr(package, "apply", lambda *args, **kwargs: pytest.fail("immutable host attempted a build"))
    with pytest.raises(InstallError, match="immutable"):
        install.sync_venv(explicit=True)
    feats.write_features(["feishu"])
    with pytest.raises(InstallError, match="immutable"):
        install.sync_venv(explicit=True)
    with pytest.raises(InstallError, match="immutable"):
        install.sync_venv(explicit=True, repair=True)


def test_immutable_host_preserves_scoped_writable_tool_fallback(rooted, monkeypatch):
    from pm import paths

    repo = rooted / "repo"
    repo.mkdir()
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    assert paths.writable_store_root() == paths.store_root()
    (repo / "install-stamp.json").write_text('{"distribution":"docker","dependencyEnvironment":"immutable-host"}', encoding="utf-8")
    first, second = rooted / "owner-a", rooted / "owner-b"
    for home in (first, second):
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        assert paths.writable_store_root() == home / "tools"
        assert paths.store_root() == rooted / "tools"
    assert not (first / "tools").exists() and not (second / "tools").exists()


def test_immutable_host_sync_worker_never_bootstraps(rooted, monkeypatch):
    from pm import client, paths
    from pm.worker_operations import OPERATIONS

    repo = rooted / "repo"
    repo.mkdir()
    (repo / "install-stamp.json").write_text('{"distribution":"docker","dependencyEnvironment":"immutable-host"}', encoding="utf-8")
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    calls = []
    def command(worker, **kwargs):
        calls.append(kwargs)
        return ["resident-worker"]
    monkeypatch.setattr(client, "runtime_command", command)
    env = {}
    assert client._worker_command(OPERATIONS["sync_venv"], {"explicit": True}, repo, env)==["resident-worker"]
    assert calls[-1]["bootstrap"] is False
    assert "HERMES_DISABLE_LAZY_INSTALLS" not in env
    client._worker_command(OPERATIONS["build_environment"], {"explicit": True}, repo, env)
    assert "bootstrap" not in calls[-1]  # unrelated tool/staging policy unchanged


def test_lazy_sync_never_creates_the_first_selection_for_a_foreign_interpreter(rooted, monkeypatch):
    """A process running from an environment PM did not select (a build_environment test venv,
    a dev venv, nix) imports an adapter whose extra is missing. Letting that lazy sync commit
    the install's FIRST selection strands every later process: they boot into a generation
    that lacks whatever the foreign interpreter carried (the CI "anthropic/aiohttp vanished"
    class). Only an explicit install may create it. Exercised at the client seam every
    ensure_import caller goes through, in the in-process (is_runtime) shape."""
    from pm import client
    import pm.install as ensure_mod
    from pm import paths
    from pm.package import InstallError
    from pm.environments import runtime_facts_path

    repo = rooted / "repo"
    repo.mkdir()
    (repo / "venv").mkdir()  # the install's own base venv, which this pytest process is NOT running from
    monkeypatch.setattr(paths, "repo_root", lambda: repo)
    monkeypatch.setattr(client, "is_runtime", lambda: True)
    monkeypatch.setattr(ensure_mod, "lazy_installs_allowed", lambda: True)
    venv_pkg = ensure_mod.get_package("venv")
    monkeypatch.setattr(venv_pkg, "expected_stamp", lambda extras, **kwargs: "stamp")
    monkeypatch.setattr(
        venv_pkg, "apply", lambda *args, **kwargs: pytest.fail("lazy sync built a generation for a foreign interpreter"))

    assert not runtime_facts_path(repo).exists()
    with pytest.raises(InstallError, match="not running from the install's dependency environment"):
        client.sync_venv(["bedrock"])
    assert not runtime_facts_path(repo).exists(), "a refused sync must not commit a selection"

    # The remedy the refusal names still works: an explicit install creates the selection.
    monkeypatch.setattr(venv_pkg, "apply", lambda *args, **kwargs: {})
    client.sync_venv(["bedrock"], explicit=True)
    assert runtime_facts_path(repo).is_file()
