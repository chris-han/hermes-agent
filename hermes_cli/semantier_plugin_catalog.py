"""Resolve pinned Semantier plugin releases from the provider's public index."""
import json
import re
from urllib.request import Request, urlopen

from pm.filesystem import is_junction


REPO = "chris-han/semantier-skills"
INDEX = f"https://api.github.com/repos/{REPO}/contents/marketplace/index.json?ref=main"


def unique_catalog_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate catalog key")
    return result


def _release_set(row):
    keys = ("id", "source", "path", "version", "package_ref", "content_hash")
    primary = {k: row[k] for k in keys}
    history = row.get("approved_releases", [])
    if not isinstance(history, list):
        raise ValueError("Invalid release list")
    versions, refs = set(), set()
    for release in [primary, *history]:
        if (not isinstance(release, dict) or set(release) != set(keys)
                or any(release[k] != primary[k] for k in keys[:3])
                or not all(isinstance(release[k], str) and release[k] for k in keys)
                or not re.fullmatch("[a-f0-9]{40}", release["package_ref"])
                or not re.fullmatch("sha256:[a-f0-9]{64}", release["content_hash"])
                or release["version"] in versions or release["package_ref"] in refs):
            raise ValueError("Invalid application release")
        versions.add(release["version"])
        refs.add(release["package_ref"])
    return [primary, *history]


def setup_operation(row, selection):
    """A local Settings descriptor only. No registration, invocation or grant."""
    name = row.get("name")
    if (not isinstance(name, str) or not re.fullmatch("[a-z0-9][a-z0-9_-]*", name)
            or row.get("id") != f"{REPO}/plugins/{name}" or row.get("path") != f"plugins/{name}"
            or row.get("repo") != f"https://github.com/{REPO}" or row.get("type") != "plugin"
            or row.get("source") != "custom-marketplace" or "application" in row or "native" in row):
        raise ValueError("Invalid setup owner")
    releases = _release_set(row)
    rules = row.get("local_setup")
    if selection not in releases or not isinstance(rules, list) or not rules:
        raise ValueError("Invalid setup selection")
    declared = {}
    for rule in rules:
        if (not isinstance(rule, dict) or set(rule) != {"release", "operation"}
                or rule["release"] not in releases
                or rule["operation"] != "publishing.wechat_official.setup"
                or rule["release"]["package_ref"] in declared):
            raise ValueError("Invalid local setup declaration")
        declared[rule["release"]["package_ref"]] = rule["operation"]
    return declared.get(selection["package_ref"])


def verify_setup_tree(row, selection, root):
    import hermes_yaml
    operation = setup_operation(row, selection)
    path = root / "plugin.yaml"
    if root.is_symlink() or is_junction(root) or path.is_symlink() or is_junction(path):
        raise ValueError("Unsafe setup package")
    try:
        manifest = hermes_yaml.safe_load(path.read_bytes())
    except hermes_yaml.YAMLError as exc:
        raise ValueError("Invalid setup manifest") from exc
    if (not isinstance(manifest, dict) or manifest.get("exact_market_release") is not True
            or manifest.get("kind") != "standalone"
            or any(key in manifest for key in ("renderer_module", "device_operations", "operations"))
            or ("local_setup" in manifest) != bool(operation)
            or manifest.get("local_setup") != operation):
        raise ValueError("Setup differs from the selected release")
    verify_release_tree(selection, manifest, root, strict_manifest=True)
    return operation


def approved_application_releases(row, *, with_operations=False):
    """Only immutable alternates for the same first-party application are eligible."""
    policy = row.get("application")
    if (not isinstance(policy, dict) or not isinstance(policy.get("routes"), list)
            or not policy["routes"] or not isinstance(policy.get("roles"), list)
            or not policy["roles"] or not isinstance(policy.get("operations"), list)
            or "local_setup" in row or "native" in row):
        raise ValueError("Invalid application publication")
    releases = _release_set(row)
    # Device declarations are not SDK request permissions. Never merge with
    # renderer operations or inherit the primary release's declaration.
    declarations = (_device_operation_declarations(policy["device_operations"], releases, policy["operations"], required=False)
                    if "device_operations" in policy else {})
    return (releases, declarations) if with_operations else releases


def _device_operation_declarations(rules, releases, renderer_operations, *, required):
    if not isinstance(rules, list) or not rules:
        raise ValueError("Invalid device operation declarations")
    by_ref = {}
    for rule in rules:
        if (not isinstance(rule, dict) or set(rule) != {"release", "operations"}
                or rule["release"] not in releases):
            raise ValueError("Unapproved device operation release")
        ref = rule["release"]["package_ref"]
        ops = rule["operations"]
        if (ref in by_ref or not isinstance(ops, list) or not ops
                or any(not isinstance(op, str) or not re.fullmatch(r"[a-z][a-z0-9_.-]*", op)
                       or op in renderer_operations for op in ops)
                or len(set(ops)) != len(ops)):
            raise ValueError("Invalid device operation declaration")
        by_ref[ref] = tuple(ops)
    if required and releases[0]["package_ref"] not in by_ref:
        raise ValueError("Primary native release has no device operations")
    return by_ref


def approved_native_releases(row, *, with_operations=False):
    """Exact native-only package declarations, not a renderer route or effect grant."""
    name = row.get("name")
    policy = row.get("native")
    if (not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name)
            or row.get("id") != f"{REPO}/plugins/{name}" or row.get("path") != f"plugins/{name}"
            or row.get("repo") != f"https://github.com/{REPO}" or row.get("type") != "plugin"
            or row.get("source") != "custom-marketplace" or "application" in row or "local_setup" in row
            or not isinstance(policy, dict) or set(policy) != {"roles", "device_operations"}
            or not isinstance(policy["roles"], list) or not policy["roles"]
            or any(not isinstance(role, str) or not re.fullmatch(r"[a-z][a-z0-9_-]*", role) for role in policy["roles"])
            or len(set(policy["roles"])) != len(policy["roles"])):
        raise ValueError("Invalid native-only release policy")
    releases = _release_set(row)
    declarations = _device_operation_declarations(policy["device_operations"], releases, (), required=True)
    return (releases, declarations) if with_operations else releases


def verify_native_release(row, selection, root):
    """Verify the same immutable release bytes; result is only a declaration."""
    import hermes_yaml
    releases, declarations = approved_native_releases(row, with_operations=True)
    if selection not in releases or selection["package_ref"] not in declarations:
        raise ValueError("Native operation release unavailable")
    path = root / "plugin.yaml"
    if root.is_symlink() or is_junction(root) or path.is_symlink() or is_junction(path):
        raise ValueError("Unsafe native package")
    try:
        manifest = hermes_yaml.safe_load(path.read_bytes())
    except hermes_yaml.YAMLError as exc:
        raise ValueError("Invalid native manifest") from exc
    if (not isinstance(manifest, dict) or manifest.get("kind") != "standalone"
            or manifest.get("exact_market_release") is not True
            or any(key in manifest for key in ("renderer_module", "operations", "local_setup"))):
        raise ValueError("Native-only manifest differs from selected release")
    ops = declarations[selection["package_ref"]]
    entry = verify_release_tree(selection, manifest, root, device_operations=ops, strict_manifest=True)
    if not entry:
        raise ValueError("Native package has no verified entry")
    return {"release": dict(selection), "operations": ops, "roles": tuple(row["native"]["roles"]),
            "entry_sha256": entry}


def load_semantier_plugin_catalog():
    with urlopen(Request(INDEX, headers={"Accept": "application/vnd.github.raw+json"}), timeout=10) as response:
        document = json.load(response, object_pairs_hook=unique_catalog_object)
    rows = {}
    for row in document["skills"]:
        if row.get("type") != "plugin" or "package_ref" not in row:
            continue
        name = row["name"]
        path = f"plugins/{name}"
        if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", name)
                or row["repo"] != f"https://github.com/{REPO}"
                or row["source"] != "custom-marketplace"
                or row["path"] != path or row["id"] != f"{REPO}/{path}"
                or not re.fullmatch(r"[a-f0-9]{40}", row["package_ref"])
                or not re.fullmatch(r"sha256:[a-f0-9]{64}", row["content_hash"])
                or not isinstance(row["version"], str) or not row["version"] or name in rows):
            raise ValueError("Invalid pinned Semantier plugin release")
        release = {key: row[key] for key in ("id", "source", "path", "version", "package_ref", "content_hash")}
        rows[name] = {"name": name, "repo": REPO, "sha": row["package_ref"], "subdir": path,
                      "provider": "semantier", "release": release, "description": row.get("description", "")}
        if "local_setup" in row:
            # Native CLI may select eligible historical bytes, never a Vault operation.
            setup_operation(row, release)
            rows[name]["approved_releases"] = _release_set(row)[1:]
        if "application" in row:
            releases, declarations = approved_application_releases(row, with_operations=True)
            rows[name]["approved_releases"] = releases[1:]
            if declarations:
                rows[name]["device_operations"] = declarations
        if "native" in row:
            releases, declarations = approved_native_releases(row, with_operations=True)
            rows[name]["approved_releases"] = releases[1:]
            rows[name]["device_operations"] = declarations
            rows[name]["native_roles"] = tuple(row["native"]["roles"])
    return rows


def _selected_release_row(selection, identifier, ref):
    if not isinstance(selection, dict):
        raise ValueError("Invalid Semantier selection")
    rows = load_semantier_plugin_catalog()
    row = next((r for r in rows.values() if r["release"] == selection or selection in r.get("approved_releases", [])), None)
    if not row or identifier != f"{REPO}#{row['subdir']}" or ref != selection["package_ref"]:
        raise ValueError("Selected Semantier release is unavailable")
    return row


def resolve_selected_release(selection, identifier, ref, *, with_operations=False):
    row = _selected_release_row(selection, identifier, ref)
    operations = row.get("device_operations", {}).get(ref, ())
    return (dict(selection), operations) if with_operations else dict(selection)


def resolve_native_selected_release(selection, identifier, ref):
    """Original installer lookup; only immutable native-only metadata is returned."""
    row = _selected_release_row(selection, identifier, ref)
    operations = row.get("device_operations", {}).get(ref, ())
    roles = row.get("native_roles")
    if not operations or not roles:
        raise ValueError("Selected native-only release is unavailable")
    return dict(selection), operations, roles


def _release_files(path):
    # Check before descending. Even a byte-identical redirected tree is mutable
    # outside the installed package. Windows junctions are not symlinks.
    if path.is_symlink() or is_junction(path):
        raise ValueError("Semantier package contains a symbolic link or junction")
    if path.is_dir():
        for entry in sorted(path.iterdir(), key=lambda entry: entry.name):
            yield from _release_files(entry)
    elif path.is_file():
        yield path


def verify_release_tree(release, manifest, root, *, device_operations=(), strict_manifest=False):
    import hashlib
    if (manifest.get("name") != release["path"].split("/")[-1]
            or str(manifest.get("version")) != release["version"]):
        raise ValueError("Semantier manifest differs from the selected release")
    if device_operations or "device_operations" in manifest:
        if (not device_operations or manifest.get("device_operations") != list(device_operations)
                or manifest.get("exact_market_release") is not True):
            raise ValueError("Device operations differ from the selected release")
    digest = hashlib.sha256()
    pinned_manifest = None
    entry_digest = None
    for file in _release_files(root):
        relative = file.relative_to(root)
        if "__pycache__" not in relative.parts:
            raw = file.read_bytes()
            if strict_manifest and relative.as_posix() == "__init__.py":
                entry_digest = hashlib.sha256(raw).hexdigest()
            if (device_operations or strict_manifest) and relative.as_posix() == "plugin.yaml":
                pinned_manifest = raw
            digest.update(relative.as_posix().encode() + b"\0" + raw + b"\0")
    if "sha256:" + digest.hexdigest() != release["content_hash"]:
        raise ValueError("Semantier package differs from the selected content hash")
    if device_operations or strict_manifest:
        # Check the exact hashed bytes with the native duplicate-rejecting loader.
        # Hosts can otherwise disagree on which declaration a YAML mapping means.
        import hermes_yaml
        try:
            if not pinned_manifest or hermes_yaml.safe_load(pinned_manifest) != manifest:
                raise ValueError("Ambiguous device operation manifest")
        except hermes_yaml.YAMLError as exc:
            raise ValueError("Invalid device operation manifest") from exc
    return entry_digest


def project_installed_tutor_progress(release, project_ref, plan_ref, objectives):
    """Use installed Tutor to project grades supplied by the connected Workspace."""
    import inspect
    from pathlib import Path

    from hermes_cli.plugins import discover_plugins, get_plugin_manager
    from hermes_cli.plugins_cmd_git import _read_install_metadata
    from hermes_cli.plugins_cmd_install import _read_manifest_for_install
    from tools.registry import registry

    record = _read_install_metadata().get("tutor", {})
    if (not isinstance(release, dict) or release.get("id") != f"{REPO}/plugins/tutor"
            or record.get("semantier_release") != release or record.get("revision") != release.get("package_ref")
            or record.get("pinned") is not True):
        raise ValueError("Install the matching Semantier Tutor release in this profile")
    manager = get_plugin_manager()
    installed = manager.home_path / "plugins" / "tutor"
    verify_release_tree(release, _read_manifest_for_install(installed), installed)
    discover_plugins()
    entry = registry.snapshot_registration("tutor_progress", scope=manager.scope_key)
    if not entry or entry.toolset != "tutor" or not any(
            row["name"] == "tutor" and row["enabled"] and row["version"] == release["version"]
            for row in manager.list_plugins()):
        raise ValueError("Enable the installed Tutor toolset")
    origin = inspect.getsourcefile(entry.handler)
    if not origin or not Path(origin).resolve().is_relative_to(installed.resolve()):
        raise ValueError("Tutor handler origin mismatch")
    args = {"project_ref": project_ref, "plan_ref": plan_ref}

    def progress(name, arguments):
        if name != "tutor_progress" or arguments != args:
            raise ValueError("Invalid Tutor operation")
        return {"objectives": objectives}

    result = json.loads(registry.dispatch("tutor_progress", args, scope=manager.scope_key, tutor_core=progress))
    return {"mastery": [objective["mastery"] for objective in result["objectives"]], "release": release}
