"""Native whole-script publication; POSIX setup/install lives in the fresh E2E."""
import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest

from hermes_platform.host.facts import native_arch
from pm.environments import install_state_dir, site_packages
from pm.lock import Lockfile
from tests.hermes_cli.test_source_launcher_publication import fixture_tree

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("shell", ["powershell", "pwsh"])
def test_powershell_stage_publishes_without_a_checkout_venv(tmp_path, monkeypatch, shell):
    repo, home, interpreter = fixture_tree(tmp_path, monkeypatch)
    # Exercise the real pin reader, including the nested artifact objects.
    # fixture_tree already populated pm/ with the boot modules.
    shutil.copy2(ROOT / 'pm/lock.json', repo / 'pm/lock.json')
    pin = Lockfile(repo / 'pm/lock.json').version('python')
    assert pin
    py_version = '.'.join(pin.split('+')[0].split('.')[:2])
    # The request names the machine's architecture: a bare version lets uv
    # pick an emulated x86_64 build on Windows-on-ARM.
    py_request = f"cpython-{py_version}-windows-{'aarch64' if native_arch() == 'arm64' else 'x86_64'}-none"
    calls = home / 'uv-calls'
    selected = install_state_dir(repo) / 'environments/ready/venv'
    site = site_packages(selected)
    site.mkdir(parents=True)
    (selected / 'pyvenv.cfg').write_text('home = fixture\n', encoding='utf-8')
    (site / 'selected_probe.py').write_text('VALUE = 11\n', encoding='utf-8')
    (install_state_dir(repo) / 'facts.json').write_text(
        json.dumps({'packages': {'venv': {'environment': str(selected)}}}), encoding='utf-8')
    wrapper = tmp_path / 'stage.ps1'
    wrapper.write_text('''$ErrorActionPreference = 'Stop'
. $env:PROBE_INSTALLER -InstallDir $env:PROBE_REPO -HermesHome $env:PROBE_HOME
Initialize-ResolvedPaths
# Replace acquisition only; Get-BootstrapPython and Publish-UserCommand stay real.
function Get-Uv { return 'Invoke-FixtureUv' }
function Invoke-FixtureUv {
    $call = $args -join ' '
    Add-Content -LiteralPath $env:PROBE_UV_CALLS -Encoding UTF8 -Value $call
    switch -Exact ($call) {
        "python install --no-bin --no-registry $env:PROBE_PY_REQUEST" {
            if (-not (Test-Path -LiteralPath $env:PROBE_PYTHON -PathType Leaf)) { throw 'missing fixture Python' }
        }
        "python find --managed-python --no-project $env:PROBE_PY_REQUEST" {
            Write-Output $env:PROBE_PYTHON
        }
        default { throw "unexpected bootstrap uv call: $call" }
    }
    $global:LASTEXITCODE = 0
}
function Invoke-WebRequest { throw 'unexpected bootstrap download' }
Publish-UserCommand
Publish-UserCommand
$command = Get-Command hermes -CommandType Application
if ((Split-Path -Parent $command.Source) -ne (Join-Path $HermesHome 'bin')) {
    throw "temporary launch resolved $($command.Source) with home $HermesHome, PATH=$env:Path"
}
exit 0
''', encoding='utf-8-sig')
    powershell = (Path(os.environ['SystemRoot']) / 'System32/WindowsPowerShell/v1.0/powershell.exe'
                  if shell == 'powershell' else Path(shutil.which('pwsh') or pytest.fail('native lane requires PowerShell 7')))
    env = dict(os.environ, PROBE_INSTALLER=str(ROOT / 'scripts/install.ps1'),
               PROBE_REPO=str(repo), PROBE_HOME=str(home), PROBE_PYTHON=str(interpreter),
               HERMES_HOME=str(tmp_path / 'other-home'),
               PROBE_PY_REQUEST=py_request, PROBE_UV_CALLS=str(calls),
               UV_OFFLINE='1', UV_PYTHON_DOWNLOADS='never')
    env['PATH'] = os.pathsep.join([str(powershell.parent), str(Path(os.environ['SystemRoot']) / 'System32')])
    env['PATHEXT'] = '.COM;.EXE;.BAT;.CMD'
    env.pop('UV_PYTHON_INSTALL_DIR', None)
    before = _persistent_path()
    result = subprocess.run([str(powershell), '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', str(wrapper)],
                            cwd=tmp_path, env=env, capture_output=True, timeout=90, check=False)
    assert _persistent_path() == before
    assert result.returncode == 0, (result.stdout + result.stderr).decode("utf-8", errors="replace")
    assert calls.read_text(encoding='utf-8-sig').splitlines() == [
        f'python find --managed-python --no-project {py_request}',
    ]
    for name in ('hermes', 'hermes-acp'):
        command = home / 'bin' / (name + ('.exe' if (home / 'bin' / (name + '.exe')).is_file() else '.cmd'))
        child_env = dict(env)
        child_env.pop('HERMES_HOME', None)
        child = subprocess.run([str(command), 'from-powershell'], cwd=tmp_path, env=child_env,
                               capture_output=True, text=True, encoding='utf-8', timeout=30, check=False)
        assert child.returncode == 7, child.stdout + child.stderr
        witness = json.loads(child.stdout)
        assert witness['value'] == 11 and witness['argv'] == ['from-powershell']
        assert Path(witness['home']) == home and Path(witness['exe']).samefile(interpreter)
    assert not (repo / 'venv').exists()
    assert _persistent_path() == before



def _persistent_path():
    import winreg

    result = []
    for hive, subkey in (
        (winreg.HKEY_CURRENT_USER, "Environment"),
        (winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"),
    ):
        with winreg.OpenKey(hive, subkey) as key:
            try:
                result.append(winreg.QueryValueEx(key, "Path"))
            except FileNotFoundError:
                result.append(None)
    return tuple(result)


@pytest.mark.platforms("windows")
def test_temporary_windows_repair_and_update_preserve_persistent_path(tmp_path, monkeypatch):
    from hermes_cli._install_repair import migrate_windows_bin_path
    from hermes_cli._launchers import expose_cli

    home = tmp_path / "private-profile"
    root = home / "hermes-agent"
    root.mkdir(parents=True)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_RUNTIME_DIR", raising=False)
    # Staged/non-path installs also leave a bootstrap receipt.
    (root / ".hermes-bootstrap-complete").write_text(
        '{"schemaVersion":1,"windowsCliPath":null}', encoding="utf-8-sig"
    )
    before = _persistent_path()
    assert expose_cli(root, create=False)["skipped"] == "no-windows-path-owner"
    assert _persistent_path() == before
    assert expose_cli(root)["skipped"] == "no-windows-path-owner"
    assert _persistent_path() == before
    assert not migrate_windows_bin_path(root)
    assert _persistent_path() == before
    assert not (home / "bin").exists()


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("kind", ["String", "ExpandString"])
def test_powershell_permanent_registration_is_exact_and_idempotent(tmp_path, kind):
    wrapper = tmp_path / "registry.ps1"
    wrapper.write_text(r"""
$ErrorActionPreference = 'Stop'
. $env:PROBE_INSTALLER -HermesHome $env:PROBE_HOME -RegisterUserPath
Initialize-ResolvedPaths
$consent = Get-WindowsCliPathConsent
if ($consent.checkout -ne $InstallDir -or $consent.bin -ne (Join-Path $HermesHome 'bin')) {
    throw 'explicit permanent install lost PATH consent'
}
$name = 'Software\Hermes-Test-' + [Guid]::NewGuid().ToString()
$key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey($name)
try {
    $bin = $consent.bin
    $raw = "%SYSTEMROOT%\System32;;${bin}-extra;"
    $kind = [Microsoft.Win32.RegistryValueKind]$env:PROBE_VALUE_KIND
    $key.SetValue('Path', $raw, $kind)
    if (-not (Add-LauncherPathEntry $key $bin)) { throw 'first registration did not add an exact entry' }
    if (Add-LauncherPathEntry $key ($bin.ToUpperInvariant() + '/')) { throw 'second registration duplicated the entry' }
    $value = $key.GetValue('Path', $null, [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    if ($value -cne "$bin;$raw" -or $key.GetValueKind('Path') -ne $kind) {
        throw 'registration changed unrelated entries or the registry value type'
    }
} finally {
    $key.Dispose()
    [Microsoft.Win32.Registry]::CurrentUser.DeleteSubKey($name)
}
""", encoding="utf-8-sig")
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    env = dict(os.environ, PROBE_INSTALLER=str(ROOT / "scripts/install.ps1"),
               PROBE_HOME=str(tmp_path / "durable"), PROBE_VALUE_KIND=kind)
    env.pop("HERMES_RUNTIME_DIR", None)
    before = _persistent_path()
    result = subprocess.run(
        [str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(wrapper)],
        cwd=tmp_path, env=env, capture_output=True, timeout=30, check=False,
    )
    assert _persistent_path() == before
    assert result.returncode == 0, result.stdout + result.stderr
