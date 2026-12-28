"""Child-scoped desktop build tools, independent of the invoking Hermes install.

This module is stdlib-only until preparation runs inside the isolated child.
"""
from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tomllib
import uuid


_INSTALL_ENV = {
    "HERMES_INSTALL_ROOT", "HERMES_PAYLOAD_ROOT", "HERMES_PAYLOAD_TAG", "HERMES_BUILD_COMMIT",
    "HERMES_SITE", "HERMES_PYTHON", "HERMES_NODE", "HERMES_PROFILE", "HERMES_REAL_HOME",
    "HERMES_DATA_DIR_SUFFIX", "HERMES_BUNDLED_SKILLS", "HERMES_OPTIONAL_SKILLS",
    "HERMES_BUNDLED_PLUGINS", "HERMES_BUNDLED_LOCALES", "HERMES_OPTIONAL_MCPS",
    "PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX",
}


def bootstrap_environment(source: Path, work: Path, cache: Path,
                          env: Mapping[str, str]) -> dict[str, str]:
    """Return launch state; never import PM, mutate the process, or write files."""
    source, work, cache = source.resolve(), work.resolve(), cache.resolve()
    owned = {"HOME", "USERPROFILE", "LOCALAPPDATA", "APPDATA", "HERMES_HOME", "HERMES_RUNTIME_DIR",
             "HERMES_PYTHON_SRC_ROOT", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
             "UV_CACHE_DIR", "UV_LINK_MODE", "NPM_CONFIG_CACHE", "NPM_EXECPATH", "NPM_NODE_EXECPATH",
             "NPM_CONFIG_USERCONFIG", "NPM_CONFIG_GLOBALCONFIG", "NPM_CONFIG_PREFIX",
             "PYTHONUTF8", "PYTHONDONTWRITEBYTECODE", "CARGO_HOME", "RUSTUP_HOME"}
    result = {key: value for key, value in env.items() if key.upper() not in _INSTALL_ENV | owned}
    canonical = {key.upper(): value for key, value in env.items()}
    # Rustup must still find the runner's installed toolchain after HOME moves.
    home_key = "USERPROFILE" if os.name == "nt" else "HOME"
    original_home = Path(canonical.get("HERMES_REAL_HOME") or canonical.get(home_key) or Path.home())
    for key, directory in (("CARGO_HOME", ".cargo"), ("RUSTUP_HOME", ".rustup")):
        result[key] = canonical.get(key) or str(original_home / directory)
    home = work / "home"
    result.update({
        "HOME": str(home), "USERPROFILE": str(home),
        "LOCALAPPDATA": str(cache / "home/AppData/Local"),
        "APPDATA": str(home / "AppData/Roaming"),
        "HERMES_HOME": str(work / "hermes-home"),
        "HERMES_RUNTIME_DIR": str(cache / "tools"),
        "HERMES_PYTHON_SRC_ROOT": str(source),
        "XDG_CONFIG_HOME": str(home / "config"), "XDG_CACHE_HOME": str(home / "cache"),
        "XDG_DATA_HOME": str(home / "data"), "XDG_STATE_HOME": str(home / "state"),
        "UV_CACHE_DIR": str(cache / "python/runtime"),
        "UV_LINK_MODE": "copy",
        "npm_config_cache": str(cache / "npm"),
        "npm_config_userconfig": os.devnull,
        "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1",
    })
    return result


def run_preparation(source: Path, work: Path, cache: Path, request_file: Path,
                    *, revision: str | None = None, worker: Path | None = None) -> int:
    """Bootstrap PM after process isolation, then run the preparation worker.

    Product callers supply the pinned revision so the isolated launcher can
    verify its archive before bootstrapping PM. The request contains paths and
    selection only; credentials stay in the inherited child environment.
    """
    source, work, cache = source.resolve(), work.resolve(), cache.resolve()
    environment = bootstrap_environment(source, work, cache, os.environ)
    Path(environment["HOME"]).mkdir(parents=True, exist_ok=True)
    launcher = (
        "import subprocess, sys; from pathlib import Path; "
        "source, cache, request, entry, worker = map(Path, sys.argv[1:6]); "
        "sys.path.insert(0, str(source)); "
        + ("from pm import current_target; "
           "from scripts.bundles.parent_composition import preflight_snapshot; "
           "preflight_snapshot(source, sys.argv[6], target=current_target()); " if revision else "")
        + "from pm.runtime import runtime_command; command = runtime_command(entry, "
        "[str(worker), '--request', str(request), '--worker'], "
        "cache=cache / 'python/runtime'); "
        "sys.exit(subprocess.run(command, stdin=subprocess.DEVNULL).returncode)"
    )
    return subprocess.run(
        [sys.executable, "-I", "-S", "-B", "-c", launcher,
         str(source), str(cache), str(request_file.resolve()), str(Path(__file__).resolve()),
         str(worker or source / "scripts/bundles/desktop_prepare.py"), revision or ""],
        cwd=source, env=environment, stdin=subprocess.DEVNULL,
        check=False,
    ).returncode


def prepare_tools(source: Path, work: Path, cache: Path,
                  env: Mapping[str, str]) -> tuple[Path, Path, dict[str, str]]:
    """Run only in the bootstrapped worker; return native Python, Node and env.

    PM owns pin selection and verification. The caller passes the resulting env
    to every build child, including its explicit native-wheel UV_CACHE_DIR.
    """
    import pm
    from pm.paths import store_root

    source, work, cache = source.resolve(), work.resolve(), cache.resolve()
    if store_root() != cache / "tools":
        raise ValueError("desktop tools require the isolated preparation worker")
    prepared = dict(env)
    if pm.current_target() == "win32-arm64":
        from pm.native_build import prepare_windows_environment

        prepared = prepare_windows_environment(source=source, state=cache / "native/prerequisites", env=prepared)
    if pm.current_target().startswith("darwin"):
        # python-build-standalone's sysconfig names its absent build-host tools.
        prepared.setdefault("AR", "/usr/bin/ar")
        prepared.setdefault("CC", "clang")
    for name in ("uv", "npm"):
        pm.ensure(name, explicit=True)
    binaries = {}
    for name in ("python", "node"):
        installed = pm.installed_package(name)
        if installed is None or installed.binary is None or not installed.binary.is_file():
            raise FileNotFoundError(f"PM did not prepare a native {name} executable")
        binaries[name] = installed.binary
    prepared = pm.env_for("python", "npm", base_env=prepared)
    prepared["HERMES_PYTHON"] = str(binaries["python"])
    node_native = native_cache_path(cache, prepared, family="node")
    python_state = {}
    native = native_cache_path(cache, prepared, diagnostic=python_state)
    prepared.update({"HERMES_PYTHON": str(binaries["python"]), "HERMES_NODE": str(binaries["node"]),
                     "HERMES_DESKTOP_NATIVE_TOOLCHAIN": node_native.name,
                     "UV_CACHE_DIR": str(reusable_wheel_cache(cache, prepared, toolchain=native.name if python_state["complete"] else None) or native)})
    return binaries["python"], binaries["node"], prepared


def native_cache_path(cache: Path, env: Mapping[str, str], *, family: str = "python",
                      diagnostic: dict | None = None) -> Path:
    """Partition built wheels by observed native inputs, not just the OS label.

    Missing tool/SDK identity deliberately gets a fresh partition. No inherited
    environment or credential-bearing Cargo configuration is written to cache.
    """
    from pm.store import current_target

    target = current_target()
    if family not in {"node", "python"}:
        raise ValueError("unknown native cache family")
    canonical = {key.upper(): value for key, value in env.items()}
    missing = []
    keys = {"CC", "CXX", "AR", "CFLAGS", "CXXFLAGS", "LDFLAGS", "RUSTFLAGS", "RUSTUP_TOOLCHAIN",
            "SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "WindowsSDKVersion", "VCToolsVersion",
            "WindowsSdkDir", "INCLUDE", "LIB", "LIBPATH", "OPENSSL_DIR", "OPENSSL_LIB_DIR",
            "OPENSSL_INCLUDE_DIR", "OPENSSL_STATIC", "CL", "_CL_", "LINK", "_LINK_", "ARCHFLAGS", "VSCMD_ARG_TGT_ARCH", "VCPKG_ROOT", "VCPKG_DEFAULT_TRIPLET"}
    keys = {key.upper() for key in keys}
    if family == "node":
        keys -= {"RUSTFLAGS", "RUSTUP_TOOLCHAIN", "OPENSSL_DIR", "OPENSSL_LIB_DIR", "OPENSSL_INCLUDE_DIR", "OPENSSL_STATIC", "VCPKG_ROOT", "VCPKG_DEFAULT_TRIPLET"}
    selected = {key: value for key, value in canonical.items()
                if key in keys or key.startswith(("CC_", "CXX_"))
                or (family == "python" and key.startswith(("CARGO_BUILD_", "CARGO_TARGET_")))}
    identity = {"recipe": 2, "family": family, "target": target, "host": platform.platform(),
                "libc": platform.libc_ver(), "inputs": selected, "probes": [], "openssl": {}}
    if family == "python" and canonical.get("CARGO_HOME"):
        cargo = Path(canonical["CARGO_HOME"])
        configuration = {}
        for name in ("config", "config.toml"):
            path = cargo / name
            if path.is_file():
                with path.open("rb") as stream:
                    configuration[str(path.resolve())] = hashlib.file_digest(stream, "sha256").hexdigest()
        if configuration:
            identity["cargoConfig"] = configuration
    commands = [["rustc", "-vV"]] if family == "python" else []
    if target.startswith("win32"):
        commands.append(["cl", "/Bv"])
        for key in ("WINDOWSSDKVERSION", "VCTOOLSVERSION"):
            if not canonical.get(key):
                missing.append("missing environment " + key)
        compiler_target = canonical.get("VSCMD_ARG_TGT_ARCH")
        if compiler_target and compiler_target != target.removeprefix("win32-"):
            missing.append("compiler target mismatch")
        complete = not missing
    else:
        commands.extend([[env.get("CC") or "cc", "--version"], [env.get("CXX") or "c++", "--version"]])
        complete = True
    commands.extend([[value, "--version"] for key, value in selected.items() if key.startswith(("CC_", "CXX_"))])
    if target.startswith("darwin"):
        commands.extend([["xcrun", "--show-sdk-path"], ["xcrun", "--show-sdk-build-version"]])
    openssl = canonical.get("OPENSSL_DIR")
    if family == "python" and (openssl or canonical.get("OPENSSL_LIB_DIR") or canonical.get("OPENSSL_INCLUDE_DIR")):
        roots = {"include": Path(canonical["OPENSSL_INCLUDE_DIR"]) if canonical.get("OPENSSL_INCLUDE_DIR")
                 else Path(openssl or "") / "include",
                 "lib": Path(canonical["OPENSSL_LIB_DIR"]) if canonical.get("OPENSSL_LIB_DIR")
                 else Path(openssl or "") / "lib"}
        for kind, root in roots.items():
            files = sorted(path for path in root.rglob("*") if path.is_file()) if root.is_dir() else []
            complete = complete and bool(files)
            if not files:
                missing.append("missing OpenSSL " + kind)
            for path in files:
                with path.open("rb") as stream:
                    identity["openssl"][f"{kind}/{path.relative_to(root).as_posix()}"] = hashlib.file_digest(stream, "sha256").hexdigest()
    elif family == "python" and target == "win32-x64" and canonical.get("HERMES_PYTHON"):
        try:
            probe = Path(__file__).with_name("windows_ssl_probe.py")
            result = subprocess.run([canonical["HERMES_PYTHON"], "-I", str(probe)], env=dict(env),
                                    capture_output=True, text=True, encoding="utf-8", timeout=30, check=True)
            observed = json.loads(result.stdout)
            if not observed.get("modules") or not observed.get("abi") or not observed.get("version"):
                raise ValueError("incomplete linked SSL identity")
            identity["openssl"] = observed
            identity["probes"].append([["python", "loaded-ssl"], observed["version"]])
            vcpkg = Path(canonical.get("VCPKG_ROOT", "")) / "installed"
            external_openssl = any(vcpkg.glob("*/include/openssl")) if canonical.get("VCPKG_ROOT") else False
            if external_openssl or any(key.startswith(("PKG_CONFIG", "OPENSSL")) for key in canonical):
                complete = False
                missing.append("external SSL build provider requires explicit include/lib identity")
        except (OSError, ValueError, subprocess.SubprocessError):
            complete = False
            missing.append("pinned Python loaded SSL identity unavailable")
    elif family == "python":
        commands.append(["openssl", "version", "-a"])
        if target == "win32-arm64":
            complete = False  # The provider must identify the linked static libraries.
            missing.append("OpenSSL linked-library identity unavailable")
    for command in commands:
        try:
            executable = shutil.which(command[0], path=canonical.get("PATH")) if os.name == "nt" else command[0]
            if executable is None:
                raise FileNotFoundError(command[0])
            result = subprocess.run([executable, *command[1:]], env=dict(env), capture_output=True, text=True, encoding="utf-8",
                                    errors="replace", timeout=30, stdin=subprocess.DEVNULL, check=False)
            output = result.stdout + result.stderr
            # cl /Bv reports its identity and exits 2 when no source is supplied.
            valid = result.returncode in ((0, 2) if command == ["cl", "/Bv"] else (0,)) and bool(output.strip())
            identity["probes"].append([command, output])
            complete = complete and valid
            if not valid:
                missing.append("failed probe " + command[0])
        except (OSError, subprocess.TimeoutExpired):
            complete = False
            missing.append("unavailable probe " + command[0])
    # Build-owned locations move across runners; their bytes and relative layout
    # identify them. Keep external compiler/SDK paths significant.
    encoded = json.dumps(identity, sort_keys=True)
    owned = str(cache.resolve())
    encoded = encoded.replace(json.dumps(owned)[1:-1], "<build-cache>")
    # uv builds sdists below this root. Keep the partition compact so compiler
    # outputs fit Windows MAX_PATH; the target is already part of the identity.
    digest = hashlib.sha256(encoded.encode()).hexdigest()[:32] if complete else uuid.uuid4().hex
    record = {"producedAt": datetime.now(UTC).isoformat(),
              "family": family, "target": target, "complete": complete, "key": digest,
              "missing": missing, "inputHashes": {key: hashlib.sha256(value.encode()).hexdigest() for key, value in selected.items()},
              "tools": [{"command": probe[0][0], "version": next((line for line in probe[1].splitlines()
                         if any(word in line.lower() for word in ("version", "rustc", "openssl", "clang", "gcc"))), "")[:240]}
                        for probe in identity["probes"]]}
    if family == "python" and identity["openssl"].get("modules"):
        record["sslRuntime"] = {"version": identity["openssl"]["version"], "abi": identity["openssl"]["abi"],
                                "moduleHashes": {Path(name).name: value for name, value in identity["openssl"]["modules"].items()}}
    if diagnostic is not None:
        diagnostic.update(record)
    log = cache / "diagnostics/toolchains.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
    return cache.resolve() / ("native/node-toolchains" if family == "node" else "python/runtime") / digest


def _wheel_cache_target() -> str:
    from pm.store import current_target

    return current_target()


def reusable_wheel_cache(cache: Path, env: Mapping[str, str], *, toolchain: str | None = None) -> Path | None:
    """Reuse downloads only inside the distribution controller's serial workspace.

    Without complete compiler identity, evict source builds through uv's public
    CLI before reuse. Never delete uv internals. The pinned uv's known PyPI/local
    source-cache layout is inspected read-only; other layouts stay private.
    """
    cache = cache.resolve()
    if (env.get("HERMES_DESKTOP_SERIAL_CACHE") != str(cache)
            or not Path(str(cache.parents[1]) + ".distribution.lock").is_file()):
        return None
    if toolchain is not None and not re.fullmatch(r"[a-f0-9]{32}", toolchain):
        raise ValueError("observed Python toolchain key required")
    target = _wheel_cache_target()
    shared = cache / "python/runtime" / ("prebuilt-" + target)
    qualification = cache / "native/python-wheel-cache.json"
    if qualification.is_symlink():
        raise ValueError("linked wheel cache qualification")
    if toolchain is None:
        qualification.unlink(missing_ok=True)
    names = set()
    for bucket in shared.glob("sdists-v*"):
        if bucket.name != "sdists-v9" or any(
            child.name not in {"pypi", "editable", ".git", ".gitignore"} for child in bucket.iterdir()
        ):
            qualification.unlink(missing_ok=True)
            return None
        if (bucket / "pypi").is_dir():
            names.update(child.name for child in (bucket / "pypi").iterdir() if child.is_dir())
    expected = {"schema": 1, "target": target, "toolchain": toolchain}
    if toolchain is not None:
        try:
            if json.loads(qualification.read_text(encoding="utf-8-sig")) == expected and shared.is_dir():
                print(f"Reusing qualified wheel cache: {shared}", flush=True)
                return shared
        except (OSError, ValueError):
            pass
    # A changed/incomplete identity must never leave an old qualification live
    # when UV cleans or rebuilds source wheels in this shared serial cache.
    qualification.unlink(missing_ok=True)
    lock = Path(env["HERMES_PYTHON_SRC_ROOT"]) / "uv.lock"
    packages = tomllib.loads(lock.read_text(encoding="utf-8-sig"))["package"]
    names.update(package["name"] for package in packages if "registry" not in package["source"])
    if names:
        import pm

        pm.prune_cache(shared, packages=sorted(names))
    if toolchain is not None:
        from pm.lock import _write
        shared.mkdir(parents=True, exist_ok=True)
        _write(qualification, expected)
    print(f"Reusing prebuilt wheel cache: {shared}; source builds invalidated", flush=True)
    return shared


if __name__ == "__main__":
    import runpy
    import truststore

    # Like pm/launch.py: initialize platform trust before PM creates HTTPS clients.
    truststore.inject_into_ssl()
    sys.argv = sys.argv[1:]
    runpy.run_path(sys.argv[0], run_name="__main__")
