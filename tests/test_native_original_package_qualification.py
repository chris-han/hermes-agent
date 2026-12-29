"""Pure read-only packaged-entry/fuse fixtures; no executable is ever started."""
import pytest

from gateway.native_original_launch import _FUSE_SENTINEL, _require_native_main_fuses, _visible_desktop_entry


def manifest(root, entries):
    file = root/"AppxManifest.xml"
    body = "".join('<Application EntryPoint="Windows.FullTrustApplication" Executable="' + name + '">'
                   '<uap:VisualElements AppListEntry="' + visible + '"/></Application>' for name,visible in entries)
    file.write_text('<Package xmlns:uap="urn:fixture"><Applications>'+body+'</Applications></Package>')
    return file


def test_hidden_cli_aliases_do_not_destroy_unique_visible_owner(tmp_path):
    root = tmp_path.resolve()
    app = root/"app"
    app.mkdir()
    exe = app/"Desktop.exe"
    exe.write_bytes(b"fixture")
    file = manifest(root,[("app\\Desktop.exe",""),("app\\cli.exe","none"),("app\\agent.exe","none"),
                          ("app\\acp.exe","none")])
    assert _visible_desktop_entry(root,file) == exe
    (app/"other.exe").write_bytes(b"fixture")
    file = manifest(root,[("app\\Desktop.exe",""),("app\\other.exe","default")])
    with pytest.raises(PermissionError):
        _visible_desktop_entry(root,file)


@pytest.mark.parametrize("wire",[
    b"01001101",  # Node modes disabled, signed app integrity + only ASAR enabled
    b"0r001101",  # removed optional cookie fuse not effect authority
])
def test_exact_fuse_wire_accepts_only_qualified_source(tmp_path, wire):
    image = tmp_path/"test.bin"
    image.write_bytes(b"fixture" + _FUSE_SENTINEL + bytes([1,len(wire)]) + wire)
    _require_native_main_fuses(image)


@pytest.mark.parametrize("wire",[
    b"11001101", b"01101101", b"01011101", b"01000101", b"01001001",
    b"0100r101", b"01001r01", b"0100110?", b"01001",
])
def test_unqualified_native_binary_refuses_protected_capability(tmp_path, wire):
    image = tmp_path/"test.bin"
    image.write_bytes(b"fixture" + _FUSE_SENTINEL + bytes([1,len(wire)]) + wire)
    with pytest.raises(PermissionError):
        _require_native_main_fuses(image)


def test_unknown_duplicate_fuse_format_fails_closed(tmp_path):
    image = tmp_path/"test.bin"
    image.write_bytes(b"fixture" + _FUSE_SENTINEL + b"\x02\x08" + b"01001101")
    with pytest.raises(PermissionError):
        _require_native_main_fuses(image)
    wire = _FUSE_SENTINEL + b"\x01\x08" + b"01001101"
    image.write_bytes(wire + b"padding" + wire)
    with pytest.raises(PermissionError):
        _require_native_main_fuses(image)
