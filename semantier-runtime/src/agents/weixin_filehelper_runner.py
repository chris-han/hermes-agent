"""Run the opted-in personal connector with its existing authority and journal."""

import argparse
import fcntl
import json
import os
import sqlite3
import ssl
from pathlib import Path
from time import monotonic, sleep

import httpx

from agents.durable_event_arbitration import DurableEventInbox
from agents.effect_outbox import AtomicEffectOutbox, DISPATCHING, EFFECT_UNKNOWN, READY, derive_effect_identity
from agents.weixin_filehelper_consumer import consume_filehelper_page
from agents.weixin_filehelper_native import NativeFilehelper
from agents.weixin_filehelper_export import (
    EXPORT_EFFECT_TYPE, FilehelperEchoPending, dispatch_filehelper_export, filehelper_binding_id,
)
from services.filex_binary_transfer import FilexBinaryTransfer


def read_binding(directory, consent):
    binding = json.loads((directory / "transfer-filex-binding.json").read_text())
    if any(binding[key] != consent[key] for key in ("userId", "workspaceId", "remoteRoot")):
        raise PermissionError("The FileX credential does not belong to the opted-in binding")
    return binding


def import_hosted_deliveries(cloud, origin, token, database, account, workspace, generation, after):
    """Copy the owner's immutable hosted intents into the connector's retained outbox."""
    workflow = filehelper_binding_id(account, workspace, generation)
    request = cloud.build_request(
        "GET", origin.rstrip("/") + "/api/file-sync/engine/semantier/filehelper-deliveries",
        params={"after": after}, headers={"Authorization": "Bearer " + token},
    )
    request.headers.pop("cookie", None)
    response = cloud.send(request, follow_redirects=False)
    try:
        response.raise_for_status()
        rows = response.json()
    finally:
        response.close()
    if not isinstance(rows, list) or len(rows) > 100:
        raise ValueError("Invalid hosted File Transfer page")
    with sqlite3.connect(database) as connection:
        for row in rows:
            payload = row["payload"].encode()
            scope = json.loads(payload)
            identity = derive_effect_identity(
                workflow_id=workflow, effect_type=EXPORT_EFFECT_TYPE,
                semantic_round=row["round"], canonical_payload=payload,
            )
            if (scope.get("account_id"), scope.get("workspace_id")) != (account, workspace):
                raise PermissionError("Hosted delivery belongs to another account")
            if identity.effect_id != row["effect_id"] or identity.effect_id <= after:
                raise PermissionError("Hosted delivery identity does not match this connector")
            AtomicEffectOutbox.enqueue_ready(
                connection, workflow_id=workflow, effect_type=EXPORT_EFFECT_TYPE,
                semantic_round=row["round"], canonical_payload=payload,
            )
            after = identity.effect_id
    return after if len(rows) == 100 else ""


def dispatch_pending(native, filex, outbox, workspace, generation, authorize):
    workflow = filehelper_binding_id(native.account_id, workspace, generation)
    for intent in outbox.list_effects(workflow_id=workflow, effect_type=EXPORT_EFFECT_TYPE):
        if intent.state in {READY, DISPATCHING, EFFECT_UNKNOWN}:
            dispatch_filehelper_export(
                outbox, effect_id=intent.effect_id, binding_generation=generation,
                authorize=authorize, read_file=filex.read_bytes, send=native.send, lookup=native.lookup,
            )


def run(directory, *, hosted_delivery_only=False):
    info = directory.stat()
    if info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError("Private connector directory required")
    consent = json.loads((directory / "filehelper-consent.json").read_text())
    account = consent["account"]
    daemon_host = httpx.URL(consent["daemonOrigin"]).host
    workspace = consent["workspaceId"]
    generation = consent["generation"]
    database = directory / "personal-transfer-state.db"
    if hosted_delivery_only and consent.get("hostedDelivery") is not True:
        raise PermissionError("Hosted File Transfer consent is required")
    cursor = None if hosted_delivery_only else (directory / "transfer-start-cursor").read_text().strip()
    delivery_after = ""

    def authorized(candidate_account, candidate_workspace, candidate_generation):
        current = json.loads((directory / "filehelper-consent.json").read_text())
        return current == consent and (candidate_account, candidate_workspace, candidate_generation) == (
            account, workspace, generation,
        )

    with (
        (directory / "filehelper-consumer.lock").open("a") as lock,
        httpx.Client(timeout=25, trust_env=False) as local,
        httpx.Client(timeout=25, verify=ssl.create_default_context(), trust_env=False) as cloud,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = None if hosted_delivery_only else DurableEventInbox(database)
        outbox = AtomicEffectOutbox(database)
        verified_token = None
        verify_after = 0.0
        while True:
            binding = read_binding(directory, consent)
            read = json.loads((directory / "transfer-read.json").read_text())["token"]
            send = json.loads((directory / "transfer-send.json").read_text())["token"]
            native = NativeFilehelper(local, consent["daemonOrigin"], account, read_token=read, send_token=send)
            filex = FilexBinaryTransfer(cloud, consent["filexOrigin"], binding["token"], binding["remoteRoot"])
            try:
                if binding["token"] != verified_token or monotonic() >= verify_after:
                    filex.verify_binding()
                    verified_token = binding["token"]
                    verify_after = monotonic() + 30
                if consent.get("hostedDelivery") is True:
                    delivery_after = import_hosted_deliveries(
                        cloud, consent["filexOrigin"], binding["token"], database,
                        account, workspace, generation, delivery_after,
                    )
                dispatch_pending(native, filex, outbox, workspace, generation, authorized)
                if journal is not None:
                    consume_filehelper_page(
                        native, journal=journal, filex=filex, inbox="", workspace_id=workspace,
                        binding_generation=generation, start_after=cursor, authorize=authorized, outbox=outbox,
                    )
            except FilehelperEchoPending:
                sleep(3)
                continue
            except httpx.TransportError:
                sleep(10)
                continue
            except httpx.HTTPStatusError as error:
                if error.response.status_code in {502, 503, 504}:
                    sleep(10)
                    continue
                owner = "agent-wechat" if error.request.url.host == daemon_host else "FileX"
                raise PermissionError(f"{owner} stopped transfer with HTTP {error.response.status_code}") from None
            sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_directory", type=Path)
    parser.add_argument("--hosted-delivery-only", action="store_true")
    arguments = parser.parse_args()
    try:
        run(arguments.private_directory, hosted_delivery_only=arguments.hosted_delivery_only)
    except PermissionError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
