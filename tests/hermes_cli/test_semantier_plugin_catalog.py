import hashlib
import io
import json

import pytest

from hermes_cli import semantier_plugin_catalog as catalog


def test_selected_release_survives_lookup_and_tree_check(monkeypatch, tmp_path):
    data = b"name: tutor\nversion: 0.1.0\n"
    row = dict(name="tutor", type="plugin", path="plugins/tutor", source="custom-marketplace",
               repo=f"https://github.com/{catalog.REPO}", id=f"{catalog.REPO}/plugins/tutor",
               version="0.1.0", package_ref="b" * 40,
               content_hash="sha256:" + hashlib.sha256(b"plugin.yaml\0" + data + b"\0").hexdigest())
    monkeypatch.setattr(catalog, "urlopen", lambda *a, **k: io.BytesIO(json.dumps({"skills": [row]}).encode()))
    entry = catalog.load_semantier_plugin_catalog()["tutor"]
    identifier = f"{catalog.REPO}#plugins/tutor"
    release = catalog.resolve_selected_release(entry["release"], identifier, entry["sha"])
    with pytest.raises(ValueError):
        catalog.resolve_selected_release(release, "other/repo#plugins/tutor", entry["sha"])
    manifest = {"name": "tutor", "version": "0.1.0"}
    tmp_path = tmp_path / "package"
    tmp_path.mkdir()
    (tmp_path / "plugin.yaml").write_bytes(data)
    catalog.verify_release_tree(release, manifest, tmp_path)
    (tmp_path / "plugin.yaml").write_bytes(data + b" ")
    with pytest.raises(ValueError):
        catalog.verify_release_tree(release, manifest, tmp_path)


def test_connected_progress_requires_exact_installed_provider(monkeypatch):
    from hermes_cli import plugins_cmd_git
    release = {"id": f"{catalog.REPO}/plugins/tutor", "package_ref": "a"*40}
    monkeypatch.setattr(plugins_cmd_git, "_read_install_metadata", lambda: {
        "tutor": {"pinned": True, "revision": release["package_ref"], "catalog": {"name": "tutor"}}
    })
    with pytest.raises(ValueError, match="matching Semantier Tutor"):
        catalog.project_installed_tutor_progress(release, "project", "plan", [])


def test_only_current_first_party_application_alternates_can_be_selected(monkeypatch):
    path = "plugins/example"
    old = dict(id=f"{catalog.REPO}/{path}", source="custom-marketplace", path=path,
               version="1.0.0", package_ref="1"*40, content_hash="sha256:"+"a"*64)
    row = dict(old, type="plugin", name="example", repo=f"https://github.com/{catalog.REPO}",
               version="1.0.1", package_ref="2"*40, content_hash="sha256:"+"b"*64,
               application={"routes":["/example"], "roles":["owner"], "operations":[]}, approved_releases=[old])
    monkeypatch.setattr(catalog, "urlopen", lambda *a, **k: io.BytesIO(json.dumps({"skills":[row]}).encode()))
    identifier = f"{catalog.REPO}#{path}"
    assert catalog.resolve_selected_release(old,identifier,old["package_ref"]) == old
    for invalid in [dict(version="1.0.1"),dict(package_ref="2"*40),dict(path="plugins/another"),
                    dict(content_hash="unverified"),dict(source="unknown"),dict(url="extra")]:
        row["approved_releases"] = [dict(old,**invalid)]
        with pytest.raises(ValueError):
            catalog.load_semantier_plugin_catalog()
    row["approved_releases"] = []
    with pytest.raises(ValueError):
        catalog.resolve_selected_release(old,identifier,old["package_ref"])


def test_device_operations_are_exact_release_declarations(monkeypatch):
    path = "plugins/example"
    old = dict(id=f"{catalog.REPO}/{path}", source="custom-marketplace", path=path,
               version="1.0.0", package_ref="1"*40, content_hash="sha256:"+"a"*64)
    new = dict(old, version="2.0.0", package_ref="2"*40, content_hash="sha256:"+"b"*64)
    ops = ["example.capture", "example.inspect"]
    rule = dict(release=new, operations=ops)
    policy = dict(routes=["/example"], roles=["owner"], operations=["example.read"],
                  device_operations=[rule])
    row = dict(new, type="plugin", name="example", repo=f"https://github.com/{catalog.REPO}",
               application=policy, approved_releases=[old])
    monkeypatch.setattr(catalog, "urlopen", lambda *a, **k: io.BytesIO(json.dumps({"skills":[row]}).encode()))
    identifier = f"{catalog.REPO}#{path}"
    assert catalog.resolve_selected_release(new, identifier, new["package_ref"], with_operations=True) == (new, tuple(ops))
    assert catalog.resolve_selected_release(old, identifier, old["package_ref"], with_operations=True) == (old, ())
    for invalid in [None, [], [rule, rule], [dict(rule, extra=True)],
                    *([dict(rule, operations=v)] for v in ([], None, [""], [1], ["a", "a"], ["*"], ["example.read"])),
                    *([dict(rule, release=dict(new, **{k: v}))] for k, v in old.items() if new[k] != v)]:
        policy["device_operations"] = invalid
        with pytest.raises(ValueError):
            catalog.load_semantier_plugin_catalog()


def test_device_manifest_requires_exact_catalog_and_bytes(tmp_path):
    tmp_path = tmp_path / "package"
    tmp_path.mkdir()
    ops = ("example.capture", "example.inspect")
    manifest = dict(name="example", version="2.0.0", exact_market_release=True,
                    device_operations=list(ops))
    raw = json.dumps(manifest).encode()
    path = tmp_path / "plugin.yaml"
    path.write_bytes(raw)
    release = dict(path="plugins/example", version="2.0.0",
                   content_hash="sha256:" + hashlib.sha256(b"plugin.yaml\0" + raw + b"\0").hexdigest())
    catalog.verify_release_tree(release, manifest, tmp_path, device_operations=ops)
    for expected in [(), ops[:1], ops[::-1]]:
        with pytest.raises(ValueError):
            catalog.verify_release_tree(release, manifest, tmp_path, device_operations=expected)
    for missing in [{}, {"device_operations": []}, {"device_operations": None}]:
        with pytest.raises(ValueError):
            catalog.verify_release_tree(release, dict(name="example", version="2.0.0",
                                        exact_market_release=True, **missing), tmp_path, device_operations=ops)
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="content hash"):
        catalog.verify_release_tree(release, manifest, tmp_path, device_operations=ops)


def test_duplicate_catalog_keys_fail_closed(monkeypatch):
    data = b'{"skills": [], "skills": []}'
    monkeypatch.setattr(catalog, "urlopen", lambda *a, **k: io.BytesIO(data))
    with pytest.raises(ValueError, match="Duplicate catalog key"):
        catalog.load_semantier_plugin_catalog()


def test_duplicate_device_manifest_keys_fail_closed(tmp_path):
    tmp_path = tmp_path / "package"
    tmp_path.mkdir()
    raw = (b"name: example\nversion: 2.0.0\nexact_market_release: true\n"
           b"device_operations: [example.write]\ndevice_operations: [example.read]\n")
    (tmp_path / "plugin.yaml").write_bytes(raw)
    release = dict(path="plugins/example", version="2.0.0",
                   content_hash="sha256:" + hashlib.sha256(b"plugin.yaml\0" + raw + b"\0").hexdigest())
    manifest = dict(name="example", version="2.0.0", exact_market_release=True,
                    device_operations=["example.read"])
    with pytest.raises(ValueError):
        catalog.verify_release_tree(release, manifest, tmp_path, device_operations=("example.read",))


def test_local_setup_is_bound_to_only_one_exact_release(tmp_path, monkeypatch):
    path = "plugins/test_setup"
    operation = "publishing.wechat_official.setup"
    data = b"name: test_setup\nversion: '2'\nkind: standalone\nexact_market_release: true\nlocal_setup: publishing.wechat_official.setup\n"
    (tmp_path/"plugin.yaml").write_bytes(data)
    primary = dict(id=f"{catalog.REPO}/{path}", source="custom-marketplace", path=path,
                   version="2", package_ref="a"*40,
                   content_hash="sha256:"+hashlib.sha256(b"plugin.yaml\0"+data+b"\0").hexdigest())
    old = dict(primary, version="1", package_ref="b"*40, content_hash="sha256:"+"c"*64)
    rule = dict(release=primary, operation=operation)
    row = dict(**primary, name="test_setup", type="plugin", repo=f"https://github.com/{catalog.REPO}",
               approved_releases=[old], local_setup=[rule])
    def index(*args, **kwargs):
        return io.BytesIO(json.dumps({"skills": [row]}).encode())

    monkeypatch.setattr(catalog, "urlopen", index)
    for release in (old, primary, old):
        assert catalog.resolve_selected_release(
            release, f"{catalog.REPO}#{path}", release["package_ref"], with_operations=True
        ) == (release, ())
    with pytest.raises(ValueError):
        catalog.resolve_selected_release(primary, f"{catalog.REPO}#{path}", old["package_ref"])
    assert catalog.setup_operation(row, old) is None
    assert catalog.setup_operation(row, primary)==operation
    assert catalog.verify_setup_tree(row, primary, tmp_path)==operation
    for bad in [[], [rule,rule],[dict(rule,release=old)],[dict(rule,operation="publishing.send")],
                [dict(rule,release=dict(primary,version="1"))],[dict(rule,extra="grant")]]:
        with pytest.raises(ValueError):
            catalog.verify_setup_tree(dict(row,local_setup=bad),primary,tmp_path)
    for diff in (dict(version="3"),dict(content_hash=old["content_hash"]),dict(package_ref=old["package_ref"])):
        with pytest.raises(ValueError):
            catalog.setup_operation(row,dict(primary,**diff))
    for extra in (b"local_setup: publishing.wechat_official.setup\n",b"renderer_module: {}\n",b"operations: [publish]\n"):
        changed=data+extra
        (tmp_path/"plugin.yaml").write_bytes(changed)
        release=dict(primary,content_hash="sha256:"+hashlib.sha256(b"plugin.yaml\0"+changed+b"\0").hexdigest())
        claim=dict(row,**release,local_setup=[dict(rule,release=release)])
        with pytest.raises(ValueError):
            catalog.verify_setup_tree(claim,release,tmp_path)


@pytest.mark.parametrize("redirect", [".", "desktop", "__pycache__"])
def test_release_tree_rejects_redirected_directories_with_unchanged_bytes(tmp_path, redirect):
    import os

    root = tmp_path / "package"
    (root / "desktop").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    (root / "desktop" / "plugin.js").write_bytes(b"export {}")
    digest = hashlib.sha256(b"desktop/plugin.js\0export {}\0").hexdigest()
    release = dict(path="plugins/example", version="1.0.0", content_hash="sha256:" + digest)
    manifest = dict(name="example", version="1.0.0")
    catalog.verify_release_tree(release, manifest, root)
    location, original = root / redirect, tmp_path / "original"
    location.rename(original)
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(original), str(location))
    else:
        location.symlink_to(original, target_is_directory=True)
    try:
        assert (root / "desktop" / "plugin.js").read_bytes() == b"export {}"
        with pytest.raises(ValueError, match="symbolic link|junction"):
            catalog.verify_release_tree(release, manifest, root)
    finally:
        if os.name == "nt":
            location.rmdir()
        else:
            location.unlink()
