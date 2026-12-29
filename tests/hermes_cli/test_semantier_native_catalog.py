"""Native-only immutable metadata; no device admission or effect permission."""
from hashlib import sha256
from io import BytesIO
import json

import pytest

from hermes_cli import semantier_plugin_catalog as catalog


OPS = ["native.fixture.effect", "native.fixture.read"]
NAME = "native_fixture"


@pytest.fixture
def package_root(tmp_path):
    # The per-test home and other private fixtures are siblings of the release.
    root = tmp_path / NAME
    root.mkdir()
    return root


def make_row(root):
    manifest = (f'name: {NAME}\nversion: "0.1.0"\nkind: standalone\nexact_market_release: true\n'
                + 'device_operations: [' + ', '.join(OPS) + ']\n')
    (root / "plugin.yaml").write_text(manifest)
    (root / "__init__.py").write_text("def register(ctx):\n    pass\n")
    digest = sha256()
    for p in sorted(root.rglob("*")):
        digest.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    release = {"id": f"{catalog.REPO}/plugins/{NAME}", "source": "custom-marketplace",
               "path": f"plugins/{NAME}", "version": "0.1.0", "package_ref": "1"*40,
               "content_hash": "sha256:" + digest.hexdigest()}
    row = {**release, "name": NAME, "repo": f"https://github.com/{catalog.REPO}", "type": "plugin",
           "native": {"roles": ["owner", "admin"], "device_operations": [{"release": release, "operations": OPS}]}}
    return row, release


def test_native_release_uses_real_immutable_manifest_without_renderer(package_root, monkeypatch):
    row, release = make_row(package_root)
    result = catalog.verify_native_release(row, release, package_root)
    assert result == {"release": release, "operations": tuple(OPS), "roles": ("owner", "admin"),
                      "entry_sha256": sha256((package_root / "__init__.py").read_bytes()).hexdigest()}
    monkeypatch.setattr(catalog, "urlopen", lambda *_args, **_kwargs: BytesIO(json.dumps({"skills": [row]}).encode()))
    ident = f"{catalog.REPO}#plugins/{NAME}"
    assert catalog.resolve_selected_release(release, ident, release["package_ref"], with_operations=True) == (release, tuple(OPS))
    assert catalog.resolve_native_selected_release(release, ident, release["package_ref"]) == (release, tuple(OPS), ("owner", "admin"))
    (package_root / "__init__.py").write_text("changed")
    with pytest.raises(ValueError):
        catalog.verify_native_release(row, release, package_root)


@pytest.mark.parametrize(("path", "invalid"), [
    (("application",), {"routes": ["/fake"], "roles": ["owner"], "operations": []}),
    (("local_setup",), []),
    (("native", "roles"), ["owner", "owner"]),
    (("native", "device_operations", 0, "operations"), OPS + OPS),
], ids=["renderer", "local_setup", "roles", "duplicate-op"])
def test_native_policy_does_not_mix_renderer_settings(package_root, path, invalid):
    row, _ = make_row(package_root)
    target = row
    for field in path[:-1]:
        target = target[field]
    target[path[-1]] = invalid
    with pytest.raises(ValueError):
        catalog.approved_native_releases(row, with_operations=True)


@pytest.mark.parametrize("approved", [False, True], ids=["foreign-release", "missing-primary"])
def test_native_policy_requires_the_primary_release(package_root, approved):
    row, release = make_row(package_root)
    other = {**release, "package_ref": "2" * 40}
    if approved:
        other["version"] = "0.0.9"
        row["approved_releases"] = [other]
    row["native"]["device_operations"][0]["release"] = other
    with pytest.raises(ValueError):
        catalog.approved_native_releases(row, with_operations=True)


def test_native_historical_release_does_not_inherit_current_ops(package_root):
    row, release = make_row(package_root)
    old = {**release, "version": "0.0.9", "package_ref": "2"*40}
    row["approved_releases"] = [old]
    releases, declarations = catalog.approved_native_releases(row, with_operations=True)
    assert releases == [release, old] and old["package_ref"] not in declarations
    with pytest.raises(ValueError):
        catalog.verify_native_release(row, old, package_root)
    # A native policy cannot become the existing renderer or setup-only owner.
    with pytest.raises(ValueError):
        catalog.approved_application_releases(row)
    with pytest.raises(ValueError):
        catalog.setup_operation(row, release)


def test_explicit_null_device_operations_remains_rejected_in_legacy_application(package_root):
    row, _ = make_row(package_root)
    del row["native"]
    row["application"] = {"routes": ["/fixture"], "roles": ["owner"], "operations": [], "device_operations": None}
    with pytest.raises(ValueError):
        catalog.approved_application_releases(row, with_operations=True)


def test_native_release_rejects_a_redirected_package_root(package_root):
    import os

    row, release = make_row(package_root)
    alias = package_root.parent / "alias"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(package_root), str(alias))
    else:
        alias.symlink_to(package_root, target_is_directory=True)
    try:
        with pytest.raises(ValueError, match="Unsafe native package"):
            catalog.verify_native_release(row, release, alias)
    finally:
        if os.name == "nt":
            alias.rmdir()
        else:
            alias.unlink()
