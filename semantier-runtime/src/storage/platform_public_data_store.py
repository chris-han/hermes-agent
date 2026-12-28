"""Platform release registry in the existing EOS store. Raw evidence stays with its adapter."""
from __future__ import annotations

import json
from contextlib import closing
from datetime import datetime, timezone
from uuid import uuid4

from eos.artifact_hashing import canonical_json, content_hash
from eos.db import get_conn, init_db, now_iso
from storage import hosted_postgres as hosted


def _utc(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("PLATFORM_PUBLIC_DATA_TIMESTAMP_REQUIRED")
    return stamp.astimezone(timezone.utc).isoformat(timespec="microseconds")


def _checked_json(row, key):
    value = json.loads(row[key + "_json"])
    if content_hash(value) != row[key + "_hash"]:
        raise PermissionError("PLATFORM_PUBLIC_DATA_REGISTRY_HASH_MISMATCH")
    return value


def _query(conn, sql, *args):
    return conn.execute(sql, args)


class PlatformPublicDataStore:
    """Only the platform service may invoke these internal storage methods."""

    def __init__(self, db_path=None):
        self.db_path = db_path
        init_db(db_path)

    def _connect(self):
        return get_conn(self.db_path)

    def _grant(self, conn, pipeline_id):
        row = conn.execute(
            hosted.sql_query("SELECT * FROM platform_public_data_grants WHERE pipeline_id=?",
                             "SELECT * FROM platform_public_data_grants WHERE pipeline_id=%s"), (pipeline_id,),
        ).fetchone()
        if row is None:
            raise KeyError("PLATFORM_PUBLIC_DATA_PIPELINE_NOT_FOUND")
        return {key: row[key] for key in ("pipeline_id", "source_key", "generation", "active",
                                           "created_at", "revoked_at", "current_release_id", "current_observed_at", "policy_hash")} | {"policy": _checked_json(row, "policy")}

    @staticmethod
    def _policy_event(conn, pipeline_id, generation, kind, policy):
        conn.execute(hosted.sql_query(
            "INSERT INTO platform_public_data_policy_events VALUES (?,?,?,?,?,?,?)",
            "INSERT INTO platform_public_data_policy_events VALUES (%s,%s,%s,%s,%s,%s,%s)"),
            ("public-policy-event-" + uuid4().hex, pipeline_id, generation, kind,
             canonical_json(policy), content_hash(policy), now_iso()),
        )

    def get(self, pipeline_id):
        with closing(self._connect()) as conn:
            return self._grant(conn, pipeline_id)

    def list_ids(self, *, after="", limit=50):
        if not isinstance(after, str) or type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("bounded platform pipeline catalog page required")
        with closing(self._connect()) as conn:
            rows = conn.execute(hosted.sql_query(
                "SELECT pipeline_id FROM platform_public_data_grants WHERE pipeline_id>? ORDER BY pipeline_id LIMIT ?",
                "SELECT pipeline_id FROM platform_public_data_grants WHERE pipeline_id>%s ORDER BY pipeline_id LIMIT %s"),
                (after, limit),
            ).fetchall()
            return [row["pipeline_id"] for row in rows]

    def require_live(self, pipeline_id, generation):
        row = self.get(pipeline_id)
        if not row["active"] or row["generation"] != generation:
            raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
        return row

    def admit(self, source_key, policy):
        digest = content_hash(policy)
        pipeline_id = "public-data-" + content_hash({"source_key": source_key})[:40]
        with closing(self._connect()) as conn, conn:
            hosted.begin_write(conn)
            try:
                previous = self._grant(conn, pipeline_id)
            except KeyError:
                previous = None
            if previous is not None:
                if previous["source_key"] != source_key or content_hash(previous["policy"]) != digest:
                    raise ValueError("PLATFORM_PUBLIC_DATA_EXISTING_SOURCE_POLICY_DIFFERS")
                if not previous["active"]:
                    raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
                return previous
            conn.execute(
                hosted.sql_query(
                    "INSERT INTO platform_public_data_grants VALUES (?,?,1,1,?,?,?,NULL,NULL,NULL)",
                    "INSERT INTO platform_public_data_grants VALUES (%s,%s,1,1,%s,%s,%s,NULL,NULL,NULL)"),
                (pipeline_id, source_key, canonical_json(policy), digest, now_iso()),
            )
            self._policy_event(conn, pipeline_id, 1, "ADMITTED", policy)
            return self._grant(conn, pipeline_id)

    def set_consumers(self, pipeline_id, expected_policy_hash, consumers, transform):
        with closing(self._connect()) as conn, conn:
            hosted.begin_write(conn)
            row = self._grant(conn, pipeline_id)
            if not row["active"] or row["policy_hash"] != expected_policy_hash:
                raise PermissionError("PLATFORM_PUBLIC_DATA_POLICY_CHANGED")
            policy = row["policy"] | {"consumers": consumers}
            if transform is None:
                policy.pop("transform", None)
            else:
                policy["transform"] = transform
            if policy == row["policy"]:
                return row
            conn.execute(hosted.sql_query(
                "UPDATE platform_public_data_grants SET policy_json=?,policy_hash=? WHERE pipeline_id=?",
                "UPDATE platform_public_data_grants SET policy_json=%s,policy_hash=%s WHERE pipeline_id=%s"),
                (canonical_json(policy), content_hash(policy), pipeline_id),
            )
            self._policy_event(conn, pipeline_id, row["generation"], "CONSUMERS_UPDATED", policy)
            return self._grant(conn, pipeline_id)

    def revoke(self, pipeline_id, expected_generation):
        with closing(self._connect()) as conn, conn:
            hosted.begin_write(conn)
            row = self._grant(conn, pipeline_id)
            if row["generation"] != expected_generation or not row["active"]:
                raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
            conn.execute(hosted.sql_query(
                "UPDATE platform_public_data_grants SET active=0,generation=generation+1,revoked_at=? WHERE pipeline_id=?",
                "UPDATE platform_public_data_grants SET active=0,generation=generation+1,revoked_at=%s WHERE pipeline_id=%s"),
                (now_iso(), pipeline_id),
            )
            self._policy_event(conn, pipeline_id, expected_generation + 1, "REVOKED", row["policy"])
            return self._grant(conn, pipeline_id)

    def publish(self, pipeline_id, generation, revision_digest, pin, *, validate_current, execution=None, scan_ref=None):
        """Serialize grant revocation and publication in the same EOS write boundary."""
        with closing(self._connect()) as conn, conn:
            hosted.begin_write(conn)
            grant = self._grant(conn, pipeline_id)
            if not grant["active"] or grant["generation"] != generation:
                raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
            if pin["revision_digest"] != revision_digest:
                raise ValueError("PUBLIC_SOURCE_DIGEST_CONFLICT")
            if execution:
                observation = dict(execution, pin=pin, scan_ref=scan_ref,
                                   transform=grant["policy"].get("transform"),
                                   policy_hash=grant["policy_hash"])
                existing = self._occurrence(conn, pipeline_id, generation, execution["occurrence_id"])
                if existing:
                    if any(existing[k] != v for k, v in observation.items()):
                        raise ValueError("PUBLIC_OCCURRENCE_CONFLICT")
                    validate_current(grant["policy"])
                    return self._release(_query(conn, hosted.sql_query(
                        "SELECT * FROM platform_public_data_releases WHERE release_id=?",
                        "SELECT * FROM platform_public_data_releases WHERE release_id=%s"), existing["release_id"]).fetchone())
            observed_at = _utc(pin["observed_at"])
            if grant["current_observed_at"] and observed_at < _utc(grant["current_observed_at"]):
                raise ValueError("PLATFORM_PUBLIC_DATA_STALE_OBSERVATION")
            row = conn.execute(hosted.sql_query(
                "SELECT * FROM platform_public_data_releases WHERE pipeline_id=? AND generation=? AND revision_digest=?",
                "SELECT * FROM platform_public_data_releases WHERE pipeline_id=%s AND generation=%s AND revision_digest=%s"),
                (pipeline_id, generation, revision_digest),
            ).fetchone()
            if row is None:
                release_id = "public-revision-" + uuid4().hex
                conn.execute(hosted.sql_query(
                    "INSERT INTO platform_public_data_releases VALUES (?,?,?,?,?,?,?)",
                    "INSERT INTO platform_public_data_releases VALUES (%s,%s,%s,%s,%s,%s,%s)"),
                    (release_id, pipeline_id, generation, revision_digest, canonical_json(pin), content_hash(pin), now_iso()),
                )
                row = conn.execute(hosted.sql_query(
                    "SELECT * FROM platform_public_data_releases WHERE release_id=?",
                    "SELECT * FROM platform_public_data_releases WHERE release_id=%s"), (release_id,),
                ).fetchone()
            release = self._release(row)
            if (grant["current_observed_at"] and observed_at == _utc(grant["current_observed_at"])
                    and grant["current_release_id"] != release["release_id"]):
                raise ValueError("PLATFORM_PUBLIC_DATA_CONFLICTING_OBSERVATION")
            conn.execute(hosted.sql_query(
                "UPDATE platform_public_data_grants SET current_release_id=?,current_observed_at=? WHERE pipeline_id=?",
                "UPDATE platform_public_data_grants SET current_release_id=%s,current_observed_at=%s WHERE pipeline_id=%s"),
                (release["release_id"], observed_at, pipeline_id),
            )
            if execution:
                prior = self._occurrence(conn, pipeline_id, generation)
                if prior and prior["ordinal"] >= execution["ordinal"]:
                    raise ValueError("PUBLIC_OCCURRENCE_OUT_OF_ORDER")
                oid = execution["occurrence_id"]
                observation.update(pipeline_id=pipeline_id, generation=generation,
                                   release_id=release["release_id"], previous_id=prior and prior["occurrence_id"])
                _query(conn, hosted.sql_query(
                    "INSERT INTO platform_public_data_occurrences VALUES (?,?,?,?,?,?,?)",
                    "INSERT INTO platform_public_data_occurrences VALUES (%s,%s,%s,%s,%s,%s,%s)"),
                       oid, pipeline_id, generation, execution["ordinal"], release["release_id"],
                       canonical_json(observation), content_hash(observation))
                if observation["transform"]:
                    status = "PENDING" if observation["transform"]["may_process"] else "WITHHELD"
                    self._event(conn, observation, 0, status)
            validate_current(grant["policy"])
            return release

    @staticmethod
    def _release(row):
        if row is None:
            raise KeyError("PLATFORM_PUBLIC_DATA_RELEASE_NOT_FOUND")
        return {k: row[k] for k in ("release_id", "pipeline_id", "generation", "revision_digest",
                                   "published_at")} | {"pin": _checked_json(row, "pin")}

    def release(self, pipeline_id, generation, release_id=None):
        with closing(self._connect()) as conn:
            if release_id is None:
                grant = self._grant(conn, pipeline_id)
                release_id = grant["current_release_id"]
            row = conn.execute(hosted.sql_query(
                    "SELECT * FROM platform_public_data_releases WHERE pipeline_id=? AND generation=? AND release_id=?",
                    "SELECT * FROM platform_public_data_releases WHERE pipeline_id=%s AND generation=%s AND release_id=%s"),
                (pipeline_id, generation, release_id),
            ).fetchone()
            return self._release(row)

    @staticmethod
    def _occurrence(conn, pid, generation, oid=None):
        if oid is None:
            row = _query(conn, hosted.sql_query(
                "SELECT * FROM platform_public_data_occurrences WHERE pipeline_id=? AND generation=? ORDER BY ordinal DESC LIMIT 1",
                "SELECT * FROM platform_public_data_occurrences WHERE pipeline_id=%s AND generation=%s ORDER BY ordinal DESC LIMIT 1"), pid, generation).fetchone()
        else:
            row = _query(conn, hosted.sql_query(
                "SELECT * FROM platform_public_data_occurrences WHERE occurrence_id=?",
                "SELECT * FROM platform_public_data_occurrences WHERE occurrence_id=%s"), oid).fetchone()
        if row is None:
            return None
        value = _checked_json(row, "observation")
        if (value["pipeline_id"] != pid or value["generation"] != generation or
                any(value[k] != row[k] for k in ("occurrence_id", "ordinal", "release_id"))):
            raise KeyError("PUBLIC_OCCURRENCE_NOT_FOUND")
        return value

    def occurrence(self, pid, generation, oid=None):
        with closing(self._connect()) as conn:
            return self._occurrence(conn, pid, generation, oid)

    @staticmethod
    def _event(conn, observation, attempt, status, snapshot_id=None, comparison=None):
        oid = observation["occurrence_id"]
        receipt = dict(occurrence_id=oid, previous_id=observation["previous_id"], attempt=attempt,
                       status=status, snapshot_id=snapshot_id, comparison=comparison)
        _query(conn, hosted.sql_query(
            "INSERT INTO platform_public_data_derivations VALUES (?,?,?,?,?,?)",
            "INSERT INTO platform_public_data_derivations VALUES (%s,%s,%s,%s,%s,%s)"),
               oid, attempt, snapshot_id, canonical_json(receipt), content_hash(receipt), now_iso())
        return receipt

    @staticmethod
    def _latest(conn, oid):
        row = _query(conn, hosted.sql_query(
            "SELECT * FROM platform_public_data_derivations WHERE occurrence_id=? ORDER BY attempt DESC LIMIT 1",
            "SELECT * FROM platform_public_data_derivations WHERE occurrence_id=%s ORDER BY attempt DESC LIMIT 1"), oid).fetchone()
        return _checked_json(row, "receipt") if row else None

    def latest(self, oid):
        with closing(self._connect()) as conn:
            return self._latest(conn, oid)

    @staticmethod
    def _snapshot(conn, release_id, binding_hash):
        row = _query(conn, hosted.sql_query(
            "SELECT * FROM platform_public_data_snapshots WHERE release_id=? AND binding_hash=?",
            "SELECT * FROM platform_public_data_snapshots WHERE release_id=%s AND binding_hash=%s"), release_id, binding_hash).fetchone()
        return _checked_json(row, "snapshot") if row else None

    def snapshot(self, release_id, binding_hash):
        with closing(self._connect()) as conn:
            return self._snapshot(conn, release_id, binding_hash)

    def finish_derivation(self, observation, attempt, status, validate_current, snapshot=None, comparison=None):
        with closing(self._connect()) as conn, conn:
            hosted.begin_write(conn)
            grant = self._grant(conn, observation["pipeline_id"])
            if not grant["active"] or grant["generation"] != observation["generation"]:
                raise PermissionError("PLATFORM_PUBLIC_DATA_GRANT_REVOKED")
            previous = self._latest(conn, observation["occurrence_id"])
            if previous["status"] not in ("PENDING", "FAILED_RETRYABLE") or previous["attempt"] >= attempt:
                raise ValueError("PUBLIC_DERIVATION_ALREADY_RECORDED")
            sid = None
            if snapshot is not None:
                if observation["policy_hash"] != grant["policy_hash"]:
                    raise PermissionError("PLATFORM_PUBLIC_DATA_POLICY_CHANGED")
                rid = observation["release_id"]
                digest = observation["transform"]["binding"]["binding_hash"]
                sid = snapshot["snapshot_id"]
                existing = self._snapshot(conn, rid, digest)
                if existing is None:
                    _query(conn, hosted.sql_query(
                        "INSERT INTO platform_public_data_snapshots VALUES (?,?,?,?,?)",
                        "INSERT INTO platform_public_data_snapshots VALUES (%s,%s,%s,%s,%s)"),
                           sid, rid, digest, canonical_json(snapshot), content_hash(snapshot))
                elif existing != snapshot:
                    raise ValueError("PUBLIC_SNAPSHOT_CONFLICT")
            receipt = self._event(conn, observation, attempt, status, sid, comparison)
            validate_current(grant["policy"])
            return receipt
