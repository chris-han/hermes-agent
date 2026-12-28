"""Reuse sealed runtime bytes without relabelling changed backend inputs."""
import json
import shutil
import subprocess
from pathlib import Path
import pytest
from scripts.bundles.runtime_cache import runtime_key, publish_cache, restore_cache
from tests.scripts.native_links import directory_link


def git(repo, *args):
    return subprocess.check_output(['git','-C',str(repo),*args], text=True).strip()


def test_key_reuses_ui_and_invalidates_backend_recipe_toolchain(tmp_path):
    git(tmp_path,'init'); git(tmp_path,'config','user.name','Fixture'); git(tmp_path,'config','user.email','fixture@example.invalid')
    for name in ['entry.py','uv.lock','apps/desktop/view.tsx','scripts/bundles/native.py']:
        p=tmp_path/name; p.parent.mkdir(parents=True,exist_ok=True); p.write_text('one')
    def key(toolchain='observed'):
        git(tmp_path,'add','.'); git(tmp_path,'commit','--allow-empty','-m','fixture')
        return runtime_key(tmp_path,git(tmp_path,'rev-parse','HEAD'),toolchain,'win32-x64')
    first=key(); (tmp_path/'apps/desktop/view.tsx').write_text('UI/logo/version')
    assert key()==first
    helpers = tmp_path / 'ui-tui/scripts'
    helpers.mkdir(parents=True)
    for name in ('gateway_bootstrap.py', 'clipboard_image.py'):
        before = key()
        (helpers / name).write_text('runtime helper')
        assert key() != before
    (tmp_path/'entry.py').write_text('backend change'); second=key(); assert second!=first
    assert key('new compiler')!=second
    (tmp_path/'scripts/bundles/native.py').write_text('new recipe'); assert key()!=second


def payload(tmp_path, location=None):
    from scripts.build.inputs import AgentInputs, RESOURCE_ENV
    from scripts.bundles.native_prepared import publish_prepared
    from pm.store import current_target
    out=location or tmp_path/'cold'; out.mkdir(parents=True); code=out/'hermes-agent'; code.mkdir()
    (code/'pyproject.toml').write_text('[project]\nname="fixture"\nversion="1.0"\n')
    (code/'entry.py').write_text('unchanged backend')
    for name in RESOURCE_ENV: (code/name).mkdir()
    python=out/'tools/python/python.exe'; python.parent.mkdir(parents=True); python.write_bytes(b'native fixture')
    site=out/'venv/Lib/site-packages'; site.mkdir(parents=True)
    pm=out/'pm-runtime'; pm.mkdir(); (pm/'site').mkdir()
    (pm/'pm-runtime.json').write_text(json.dumps({'python':'../tools/python/python.exe','sitePackages':'site'}))
    (out/'enabled-features.json').write_text('[]'); (out/'uv-cache').mkdir()
    inputs=AgentInputs(project=code/'pyproject.toml',code=code,repo='hermes-agent',placement='contained',
        target=current_target(),python=python,tools=out/'tools',environment=out/'venv',site_packages=site,
        pm_runtime=pm,features=out/'enabled-features.json',resources={n:code/n for n in RESOURCE_ENV},ref='a'*40)
    return out,publish_prepared(out,tmp_path,'a'*40,inputs)


def test_two_warm_preparations_and_corrupt_archive(tmp_path):
    from scripts.bundles.native_prepared import load_prepared
    out,prepared=payload(tmp_path); cache=tmp_path/'native/runtime/key'; publish_cache(cache,'key',out,prepared)
    for name in ['warm-one','warm-two']:
        shutil.rmtree(out)
        target=out; restored=restore_cache(cache,'key',target,tmp_path,'b'*40)
        inputs=load_prepared(restored)
        assert inputs.python==target/'tools/python/python.exe' and inputs.ref=='b'*40
        assert (inputs.code/'entry.py').read_text()=='unchanged backend'
    (cache/'runtime.tar').write_bytes(b'corrupt'); shutil.rmtree(out); target=out; target.mkdir()
    assert restore_cache(cache,'key',target,tmp_path,'b'*40) is None
    assert not list(target.iterdir())


def test_wrong_key_and_nonempty_output_are_preserved(tmp_path):
    out,prepared=payload(tmp_path); cache=tmp_path/'native/runtime/key'; publish_cache(cache,'key',out,prepared)
    assert restore_cache(cache,'wrong',tmp_path/'new',tmp_path,'b'*40) is None
    target=tmp_path/'dirty'; target.mkdir(); (target/'user.txt').write_text('preserve')
    assert restore_cache(cache,'key',target,tmp_path,'b'*40) is None
    assert (target/'user.txt').read_text()=='preserve'


def test_archive_paths_are_checked_even_with_a_matching_checksum(tmp_path):
    import hashlib
    import io
    import tarfile
    import pytest
    out,prepared=payload(tmp_path); cache=tmp_path/'native/runtime/key'
    publish_cache(cache,'key',out,prepared)
    archive=cache/'runtime.tar'
    # A correctly hashed but invalid archive must not write outside the output.
    with tarfile.open(archive,'a') as bundle:
        member=tarfile.TarInfo('../escaped.txt'); member.size=1
        bundle.addfile(member,io.BytesIO(b'x'))
    receipt=json.loads((cache/'receipt.json').read_text())
    receipt['archiveSha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    (cache/'receipt.json').write_text(json.dumps(receipt))
    shutil.rmtree(out); target=out; target.mkdir()
    with pytest.raises(tarfile.FilterError):restore_cache(cache,'key',target,tmp_path,'b'*40)
    assert not (tmp_path/'escaped.txt').exists()


def test_cached_metadata_is_inside_the_hashed_archive(tmp_path):
    out,prepared=payload(tmp_path); cache=tmp_path/'native/runtime/key'
    publish_cache(cache,'key',out,prepared)
    receipt=json.loads((cache/'receipt.json').read_text())
    assert 'prepared' not in receipt


def test_failed_extraction_cannot_become_a_partial_cache_miss(tmp_path):
    import hashlib
    import tarfile
    import pytest
    out,prepared=payload(tmp_path);cache=tmp_path/'native/runtime/key';publish_cache(cache,'key',out,prepared)
    archive=cache/'runtime.tar'
    with tarfile.open(archive,'a') as bundle:
        member=tarfile.TarInfo('missing-link');member.type=tarfile.LNKTYPE;member.linkname='missing-target'
        bundle.addfile(member)
    receipt=json.loads((cache/'receipt.json').read_text());receipt['archiveSha256']=hashlib.sha256(archive.read_bytes()).hexdigest()
    (cache/'receipt.json').write_text(json.dumps(receipt))
    shutil.rmtree(out)
    with pytest.raises((ValueError,tarfile.TarError,KeyError)):
        restore_cache(cache,'key',out,tmp_path,'b'*40)


def test_native_environment_is_not_silently_relocated(tmp_path):
    out,prepared=payload(tmp_path);cache=tmp_path/'native/runtime/key';publish_cache(cache,'key',out,prepared)
    assert restore_cache(cache,'key',tmp_path/'different-location',tmp_path,'b'*40) is None
    assert not (tmp_path/'different-location').exists()


def test_retained_output_is_bound_to_seal_and_validated_before_use(tmp_path, monkeypatch):
    import tarfile
    from scripts.bundles.native_prepared import load_prepared
    out,prepared=payload(tmp_path);cache=tmp_path/'native/runtime/key';publish_cache(cache,'key',out,prepared)
    from scripts.bundles.runtime_cache import retention_path
    assert retention_path(out).parent==out.parent and retention_path(out).is_file()
    assert not (out/'.runtime-retention.json').exists()
    inode=(out/'hermes-agent/entry.py').stat().st_ino
    def extraction_forbidden(*a,**kw):raise AssertionError('retained bytes must not be recopied')
    monkeypatch.setattr(tarfile.TarFile,'extractall',extraction_forbidden)
    restored=restore_cache(cache,'key',out,tmp_path,'b'*40)
    assert restored is not None
    inputs=load_prepared(restored)
    assert inputs.ref=='b'*40
    assert (out/'hermes-agent/entry.py').stat().st_ino==inode
    with tarfile.open(cache/'runtime.tar') as archive:
        assert archive.next().name=='.runtime-prepared.json'


def test_corrupt_retained_bytes_revoke_retention_without_admission(tmp_path):
    import os
    import pytest
    from scripts.bundles.native_prepared import load_prepared
    from scripts.bundles.runtime_cache import retained_runtime
    out,prepared=payload(tmp_path);cache=tmp_path/'native/runtime/key';publish_cache(cache,'key',out,prepared)
    code=out/'hermes-agent/entry.py';original=code.stat()
    code.write_bytes(b'X'*original.st_size);os.utime(code,ns=(original.st_atime_ns,original.st_mtime_ns))
    assert retained_runtime(out,tmp_path,'key')
    restored=restore_cache(cache,'key',out,tmp_path,'b'*40)
    with pytest.raises(ValueError,match='prepared bytes changed'):load_prepared(restored)
    assert not retained_runtime(out,tmp_path)
    assert code.read_bytes()==b'X'*original.st_size


def test_key_miss_discards_only_recognized_owned_retained_output(tmp_path,monkeypatch):
    import pytest
    from scripts.bundles import native
    out,prepared=payload(tmp_path);cache=tmp_path/'native/runtime/key';publish_cache(cache,'key',out,prepared)
    class ColdReached(Exception):pass
    def cold(**kwargs):
        assert not list(out.iterdir())
        raise ColdReached
    monkeypatch.setattr(native,'_prepare_native',cold)
    with pytest.raises(ColdReached):
        native.prepare_native(out=out,ref='b'*40,source=tmp_path,cache=tmp_path/'wheels',runtime_cache=(cache,'changed-key'))
    (out/'foreign.txt').write_text('preserve')
    with pytest.raises(ValueError,match='nonempty'):
        native.prepare_native(out=out,ref='b'*40,source=tmp_path,cache=tmp_path/'wheels',runtime_cache=(cache,'key'))
    assert (out/'foreign.txt').read_text()=='preserve'


@pytest.mark.parametrize('guarded,corrupt',[(True,False),(False,False),(True,True)])
def test_clean_preserves_only_guarded_owned_runtime_and_restores_receipt(tmp_path,monkeypatch,guarded,corrupt):
    from types import SimpleNamespace
    from scripts.bundles.desktop_prepare import clean_outputs
    from scripts.bundles.native_prepared import load_prepared
    source=tmp_path/'source';source.mkdir()
    out=source/'apps/desktop/build/agent-payload'
    out,prepared=payload(source,out)
    cache=source/'.cache/desktop-inputs';entry=cache/'native/runtime/key';publish_cache(entry,'key',out,prepared)
    for relative in ['apps/desktop/build/products','apps/desktop/dist','apps/desktop/release']:
        folder=source/relative;folder.mkdir();(folder/'stale').write_text('old build')
    work=source/'.build/desktop-job';work.mkdir(parents=True);(work/'.desktop-preparation').write_text(str(source))
    (source/'user.txt').write_text('preserve')
    Path(str(source)+'.distribution.lock').touch()
    if guarded:monkeypatch.setenv('HERMES_DESKTOP_SERIAL_CACHE',str(cache))
    else:monkeypatch.delenv('HERMES_DESKTOP_SERIAL_CACHE',raising=False)
    inode=(out/'hermes-agent/entry.py').stat().st_ino
    if corrupt:
        (out/'hermes-agent/entry.py').write_text('bad retained bytes')
        with pytest.raises(ValueError,match='prepared bytes changed'):
            load_prepared(restore_cache(entry,'key',out,source,'b'*40))
    request=SimpleNamespace(source=source,work=work,cache=cache,target='win32-x64')
    clean_outputs(request)
    assert (source/'user.txt').read_text()=='preserve'
    assert (entry/'runtime.tar').is_file() and not work.exists()
    assert not (source/'apps/desktop/build/products').exists()
    assert not (source/'apps/desktop/dist').exists() and not (source/'apps/desktop/release').exists()
    assert out.exists()==(not corrupt)
    assert prepared.exists() == (not corrupt)
    restored=restore_cache(entry,'key',out,source,'b'*40)
    assert load_prepared(restored).ref=='b'*40
    assert (out/'hermes-agent/entry.py').read_text()=='unchanged backend'
    if guarded and not corrupt:assert (out/'hermes-agent/entry.py').stat().st_ino==inode


def test_input_change_restores_compatible_seal_without_dependency_acquisition(tmp_path,monkeypatch):
    from scripts.bundles import native
    from scripts.bundles.native_prepared import publish_prepared,load_prepared
    from scripts.build.inputs import AgentInputs
    out,prepared=payload(tmp_path);old=tmp_path/'native/runtime/old';new=tmp_path/'native/runtime/new'
    data=json.loads(prepared.read_text());inputs=AgentInputs.from_dict({**data['inputs'],'ref':'b'*40})
    publish_cache(old,'old',out,prepared)
    (out/'hermes-agent/entry.py').write_text('different backend')
    prepared=publish_prepared(out,tmp_path,'b'*40,inputs);publish_cache(new,'new',out,prepared)
    def cold_forbidden(**kwargs):raise AssertionError('compatible sealed archive should be restored')
    monkeypatch.setattr(native,'_prepare_native',cold_forbidden)
    restored=native.prepare_native(out=out,ref='a'*40,source=tmp_path,cache=tmp_path/'wheels',runtime_cache=(old,'old'))
    assert load_prepared(restored).ref=='a'*40
    assert (out/'hermes-agent/entry.py').read_text()=='unchanged backend'


def test_foreign_retention_sidecar_is_not_overwritten(tmp_path):
    from scripts.bundles.runtime_cache import retention_path
    out,prepared=payload(tmp_path);marker=retention_path(out);marker.write_text('foreign data')
    with pytest.raises(ValueError,match='unowned runtime retention marker'):
        publish_cache(tmp_path/'native/runtime/key','key',out,prepared)
    assert marker.read_text()=='foreign data'


def test_empty_linked_restore_output_cannot_write_outside_owner(tmp_path):
    out,prepared=payload(tmp_path);cache=tmp_path/'native/runtime/key';publish_cache(cache,'key',out,prepared)
    shutil.rmtree(out);outside=tmp_path/'outside';outside.mkdir()
    directory_link(out, outside)
    with pytest.raises(ValueError,match='symlinked native output'):
        restore_cache(cache,'key',out,tmp_path,'b'*40)
    assert not list(outside.iterdir())


def test_retained_preparation_reuses_sealed_bytes_without_archive(tmp_path):
    from scripts.bundles.runtime_cache import retain_runtime
    from scripts.bundles.native_prepared import load_prepared
    out, prepared = payload(tmp_path)
    retain_runtime(out, tmp_path, 'key')
    candidate = restore_cache(tmp_path / 'cache/native/runtime/key', 'key', out, tmp_path, 'b' * 40)
    assert candidate == prepared
    assert load_prepared(candidate).ref == 'b' * 40
    (out / 'hermes-agent/entry.py').write_text('corrupted')
    candidate = restore_cache(tmp_path / 'cache/native/runtime/key', 'key', out, tmp_path, 'b' * 40)
    with pytest.raises(ValueError, match='prepared bytes changed'):
        load_prepared(candidate)


def test_dependency_key_ignores_application_source_but_tracks_install_inputs(tmp_path):
    from scripts.bundles.runtime_cache import dependency_key
    git(tmp_path, 'init'); git(tmp_path, 'config', 'user.name', 'Fixture'); git(tmp_path, 'config', 'user.email', 'fixture@example.invalid')
    for name in ['entry.py', 'uv.lock', 'pyproject.toml', 'pm/lock.json', 'scripts/bundles/native.py']:
        p = tmp_path / name; p.parent.mkdir(parents=True, exist_ok=True); p.write_text('one')
    def key(toolchain='observed', target='win32-x64'):
        git(tmp_path, 'add', '.'); git(tmp_path, 'commit', '--allow-empty', '-m', 'fixture')
        return dependency_key(tmp_path, git(tmp_path, 'rev-parse', 'HEAD'), toolchain, target)
    first = key()
    (tmp_path / 'entry.py').write_text('new backend')
    assert key() == first
    assert key('other interpreter/compiler') != first
    assert key(target='win32-arm64') != first
    for name in ['uv.lock', 'pyproject.toml', 'pm/lock.json', 'scripts/bundles/native.py',
                 'scripts/build/agent.py', 'scripts/bundles/desktop_prepare.py',
                 'scripts/bundles/desktop_toolchain.py']:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        before = key(); (tmp_path / name).write_text('changed dependency or recipe')
        assert key() != before


def test_dependency_receipt_admits_unchanged_environment_across_source_changes(tmp_path):
    from scripts.bundles.runtime_cache import publish_dependencies, admit_dependencies, dependencies_path
    out, prepared = payload(tmp_path)
    publish_dependencies(prepared, 'deps')
    assert admit_dependencies(out, tmp_path, 'deps')
    (out / 'hermes-agent/entry.py').write_text('updated source')
    assert admit_dependencies(out, tmp_path, 'deps')
    assert not admit_dependencies(out, tmp_path, 'new-deps')
    assert not admit_dependencies(out, tmp_path / 'other-source', 'deps')
    (out / 'venv/Lib/site-packages/corrupt.py').write_text('changed dependency bytes')
    assert not admit_dependencies(out, tmp_path, 'deps')
    assert dependencies_path(out).is_file()  # retain failed receipt for diagnosis


def test_backend_key_miss_reuses_dependencies_without_publishing_another_whole_archive(tmp_path, monkeypatch):
    from scripts.bundles import native
    from scripts.bundles.runtime_cache import publish_dependencies, retain_runtime
    from scripts.bundles.native_prepared import publish_prepared, load_prepared
    from scripts.build.inputs import AgentInputs
    out, prepared = payload(tmp_path)
    publish_dependencies(prepared, 'deps'); retain_runtime(out, tmp_path, 'old-backend')
    sentinel = out / 'venv/Lib/site-packages/keep.py'; sentinel.write_text('dependency')
    # Seal the fixture after its final dependency content is written.
    data = json.loads(prepared.read_text()); inputs = AgentInputs.from_dict(data['inputs'])
    prepared = publish_prepared(out, tmp_path, 'a' * 40, inputs); publish_dependencies(prepared, 'deps')
    inode = sentinel.stat().st_ino
    def refresh(**kwargs):
        assert kwargs['reuse_dependencies'] is True
        assert sentinel.stat().st_ino == inode
        (out / 'hermes-agent/entry.py').write_text('new backend')
        current = AgentInputs.from_dict({**data['inputs'], 'ref': 'b' * 40})
        return publish_prepared(out, tmp_path, 'b' * 40, current)
    monkeypatch.setattr(native, '_prepare_native', refresh)
    entry = tmp_path / 'native/runtime/new-backend'
    result = native.prepare_native(out=out, ref='b' * 40, source=tmp_path, cache=tmp_path / 'wheels',
                                  runtime_cache=(entry, 'new-backend'), dependency_identity='deps')
    assert load_prepared(result).ref == 'b' * 40
    assert (out / 'hermes-agent/entry.py').read_text() == 'new backend'
    assert sentinel.stat().st_ino == inode
    assert not (entry / 'runtime.tar').exists()


def test_source_refresh_calls_real_native_flow_without_installing_dependencies(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from scripts.bundles import native, payload as payload_module, bytecode
    from scripts.bundles.native_prepared import load_prepared
    from pm import paths
    import pm
    import pm.features
    from pm.packages import Venv
    out, _prepared = payload(tmp_path)
    (out / 'hermes-agent/pm').mkdir()
    (out / 'hermes-agent/pm/lock.json').write_bytes(paths.lockfile_path().read_bytes())
    # The staged PM authority points to the fixture's existing interpreter.
    monkeypatch.setattr(native, 'Facts', lambda path: SimpleNamespace(
        get=lambda name: {'entry': 'python', 'version': '3.14.7'}, record_state=lambda *args: None))
    def forbid(*args, **kwargs):
        raise AssertionError('source-only preparation must not acquire/copy/install dependencies')
    monkeypatch.setattr(native, 'get_package', lambda name: SimpleNamespace(binary=lambda *args: out / 'tools/python/python.exe'))
    monkeypatch.setattr(native, '_bundle_package_names', list)
    monkeypatch.setattr(pm, 'prepare_tools', forbid)
    monkeypatch.setattr(pm, 'stage_tools', forbid)
    monkeypatch.setattr(pm, 'build_environment', forbid)
    monkeypatch.setattr(native, 'stage_pm_runtime', forbid)
    monkeypatch.setattr(native, 'verify_offline_cache', forbid)
    monkeypatch.setattr(payload_module, 'snapshot', lambda *args, **kwargs: (out / 'hermes-agent/entry.py').write_text('new backend'))
    monkeypatch.setattr(native.subprocess, 'check_output', lambda *args, **kwargs: 'b' * 40)
    monkeypatch.setattr(pm.features, 'installed_extras', lambda *args, **kwargs: [])
    monkeypatch.setattr(pm.features, 'distribution_extras', lambda *args, **kwargs: None)
    monkeypatch.setattr(Venv, 'expected_stamp', lambda *args, **kwargs: 'fixture-stamp')
    monkeypatch.setattr(bytecode, 'bake_bytecode', lambda *args, **kwargs: {'modules': 1})
    import scripts.build.inputs
    monkeypatch.setattr(scripts.build.inputs, 'dependency_site', lambda *args: out / 'venv/Lib/site-packages')
    environment_inode = (out / 'venv').stat().st_ino
    result = native._prepare_native(out=out, ref='b' * 40, source=tmp_path, cache=tmp_path / 'wheels',
                                    tools=None, env={}, reuse_dependencies=True)
    assert load_prepared(result).ref == 'b' * 40
    assert (out / 'hermes-agent/entry.py').read_text() == 'new backend'
    assert (out / 'venv').stat().st_ino == environment_inode


def test_completed_dependencies_survive_interrupted_desktop_build_without_archives(tmp_path, monkeypatch):
    from scripts.bundles import native, runtime_cache as cache_module
    from scripts.bundles.native_prepared import publish_prepared
    from scripts.build.inputs import AgentInputs
    out = tmp_path / 'output'; entry = tmp_path / 'native/runtime/key'
    def cold(**kwargs):
        out.rmdir()
        return payload(tmp_path, out)[1]
    def archive_forbidden(*args):
        raise AssertionError('in-place dependency reuse needs no whole archive')
    monkeypatch.setattr(native, '_prepare_native', cold)
    monkeypatch.setattr(cache_module, 'publish_cache', archive_forbidden)
    result = native.prepare_native(out=out, ref='a' * 40, source=tmp_path, cache=tmp_path / 'wheels',
                                   runtime_cache=(entry, 'key'), dependency_identity='deps')
    # The desktop build may stop after preparation; dependency ownership is durable.
    assert cache_module.retained_runtime(out, tmp_path)
    assert cache_module.admit_dependencies(out, tmp_path, 'deps')
    data = json.loads(result.read_text())
    def warm(**kwargs):
        assert kwargs['reuse_dependencies'] is True
        return publish_prepared(out, tmp_path, 'b' * 40, AgentInputs.from_dict({**data['inputs'], 'ref': 'b' * 40}))
    monkeypatch.setattr(native, '_prepare_native', warm)
    native.prepare_native(out=out, ref='b' * 40, source=tmp_path, cache=tmp_path / 'wheels',
                          runtime_cache=(entry, 'key'), dependency_identity='deps')


@pytest.mark.parametrize('component', ['hermes-agent', 'venv/Lib/site-packages', 'pm-runtime/site', 'tools'])
def test_retained_bytecode_changes_never_enter_a_prepared_payload(tmp_path, component):
    from scripts.bundles.native_prepared import load_prepared, publish_prepared
    from scripts.bundles.runtime_cache import publish_dependencies, admit_dependencies

    out, prepared = payload(tmp_path)
    obj = load_prepared(prepared)
    cache = out / component / '__pycache__'
    cache.mkdir()
    pyc = cache / 'module.cpython-314.pyc'
    pyc.write_bytes(b'first')
    publish_prepared(out, tmp_path, 'a' * 40, obj)
    publish_dependencies(prepared, 'deps')
    assert admit_dependencies(out, tmp_path, 'deps')
    assert load_prepared(prepared).code == obj.code
    pyc.write_bytes(b'other')
    assert admit_dependencies(out, tmp_path, 'deps') == (component == 'hermes-agent')
    with pytest.raises(ValueError, match='prepared bytes changed'):
        load_prepared(prepared)


def test_same_bytes_linked_to_an_external_file_are_not_private_dependencies(tmp_path):
    from scripts.bundles.native_prepared import load_prepared
    from scripts.bundles.runtime_cache import publish_dependencies, admit_dependencies

    out, prepared = payload(tmp_path)
    publish_dependencies(prepared, 'deps')
    outside = tmp_path / 'mutable'
    outside.hardlink_to(out / 'tools/python/python.exe')
    assert not admit_dependencies(out, tmp_path, 'deps')
    with pytest.raises(ValueError, match='hard.link'):
        load_prepared(prepared)
    assert outside.read_bytes() == b'native fixture'


def test_cache_lock_excludes_other_builds_and_recovers_on_failure(tmp_path):
    from scripts.bundles.runtime_cache import cache_lock

    entry = tmp_path / 'cache'
    with pytest.raises(RuntimeError):
        with cache_lock(entry):
            with pytest.raises(ValueError, match='active'):
                with cache_lock(entry):
                    pytest.fail('parallel writer')
            raise RuntimeError('interrupted')
    with cache_lock(entry):
        assert entry.is_dir()
