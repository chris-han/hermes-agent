"""Deterministic import of a verified native Weixin File Transfer attachment."""

from dataclasses import dataclass
from hashlib import md5, sha256
import json
from pathlib import PurePosixPath
import re
from typing import Callable

from services.filex_binary_transfer import FilexBinaryTransfer, MAX_FILE_BYTES

FILEHELPER_THREAD_ID = "filehelper"


@dataclass(frozen=True)
class FilehelperAttachment:
    account_id: str
    thread_id: str
    message_id: str
    cursor: str
    filename: str
    size: int
    md5_hex: str = ""
    sha256_hex: str = ""


@dataclass(frozen=True)
class FilehelperImport:
    path: str
    sha256_hex: str
    created: bool


def import_filehelper_attachment(
    event: FilehelperAttachment,
    *,
    account_id: str,
    inbox: str,
    filex: FilexBinaryTransfer,
    is_export_echo: Callable[[FilehelperAttachment], bool],
    download: Callable[[FilehelperAttachment], bytes],
    acknowledge: Callable[[str], None],
) -> FilehelperImport | None:
    """Import, verify, and then acknowledge a single eligible native event."""
    if not account_id or event.account_id != account_id or event.thread_id != FILEHELPER_THREAD_ID:
        raise PermissionError("Attachment is outside the bound Weixin File Transfer conversation")
    if not event.message_id or re.fullmatch(r"[0-9]+", event.cursor) is None:
        raise ValueError("Missing stable Weixin message or event identity")
    if is_export_echo(event):
        acknowledge(event.cursor)
        return None

    checksum = event.sha256_hex or event.md5_hex
    length = 64 if event.sha256_hex else 32
    if (
        type(event.size) is not int or not 0 < event.size <= MAX_FILE_BYTES
        or re.fullmatch(r"[0-9a-fA-F]{%d}" % length, checksum) is None
    ):
        raise ValueError("Invalid native attachment size or checksum")
    content = download(event)
    content_hash = sha256(content).hexdigest()
    native_hash = content_hash if event.sha256_hex else md5(content, usedforsecurity=False).hexdigest()
    if len(content) != event.size or native_hash != checksum.lower():
        raise ValueError("Native attachment size or checksum mismatch")

    name = PurePosixPath(event.filename.replace("\\", "/")).name
    name = re.sub(r"[\x00-\x1f\x7f:]", "_", name).strip(" .")
    if not name:
        raise ValueError("Attachment has no usable filename")
    identity = json.dumps(
        [event.account_id, event.thread_id, event.message_id],
        separators=(",", ":"),
    ).encode()
    filename = sha256(identity).hexdigest() + "-" + name
    path = f"{inbox}/{filename}" if inbox else filename
    created = filex.import_bytes(path, content)
    result = FilehelperImport(path, content_hash, created)
    acknowledge(event.cursor)
    return result
