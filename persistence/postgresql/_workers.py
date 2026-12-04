"""PostgreSQL worker admission and execution transactions."""

import hashlib
import hmac
import json

from persistence import AuthorityRefusal
from persistence.authority.vocabulary import admission_fingerprint
from persistence.workers.executions import (
    AdmissionWorkerScope, WorkerExecutionId, WorkerExecutionRecord, WorkerKind, WorkerStatus,
)
from persistence.core.fences import AuthorityEpoch, ExecutionGeneration
from persistence.core.identity import SessionId
from persistence.workers.sessions import RowAnnotation, WorkerAppendResult
from persistence.workers.vocabulary import RECEIPT_PAYLOAD_MAX_BYTES, TRANSCRIPT_BATCH_MAX, WORKER_MESSAGE_FIELDS, row_annotations
from session_rules.legacy_local import same_owner


class WorkerExecutions:
    def __init__(self, store):
        self._store = store

    @staticmethod
    def _secret_digest(secret):
        if not isinstance(secret, str) or not secret or len(secret) > 1024:
            raise AuthorityRefusal("invalid_params")
        return hashlib.sha256(secret.encode("utf-8")).hexdigest()

    @staticmethod
    def _record(row):
        return WorkerExecutionRecord(
            execution_id=WorkerExecutionId(row["execution_id"]),
            session_id=SessionId(row["session_id"]), kind=WorkerKind(row["kind"]),
            owner_epoch=AuthorityEpoch(row["owner_epoch"]),
            generation=ExecutionGeneration(row["generation"]),
            status=WorkerStatus(row["status"]), last_sequence=row["last_sequence"],
        )

    def _assignment(self, connection, execution_id, session_id, generation):
        row = connection.execute(
            "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
        ).fetchone()
        if row is None:
            raise AuthorityRefusal("not_found")
        if row["session_id"] != str(session_id):
            raise AuthorityRefusal("permission_denied")
        session = connection.execute(
            "SELECT runtime_generation FROM sessions WHERE id=%s AND NOT retired", (str(session_id),),
        ).fetchone()
        if session is None:
            raise AuthorityRefusal("not_found")
        if (type(generation) is not int or row["generation"] != generation
                or session["runtime_generation"] != generation):
            raise AuthorityRefusal("stale_generation")
        return row

    def _runtime_lineage(self, connection, session_id):
        return self._store.sessions._lineage_ids(connection, str(session_id))

    def _receipt(self, *, epoch, execution_id, session_id, generation, sequence, operation, payload, apply):
        import json

        if type(sequence) is not int or sequence < 1:
            raise AuthorityRefusal("invalid_params")
        try:
            encoded = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError):
            raise AuthorityRefusal("invalid_params")
        if len(encoded.encode("utf-8", errors="surrogatepass")) > RECEIPT_PAYLOAD_MAX_BYTES:
            raise AuthorityRefusal("invalid_params")
        payload = json.loads(encoded)
        digest = admission_fingerprint(canonical_target=str(session_id), payload={"operation": operation, "payload": payload})
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            worker = self._assignment(connection, execution_id, session_id, generation)
            if worker["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            prior = connection.execute(
                "SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (str(execution_id), sequence),
            ).fetchone()
            if prior is not None:
                if prior["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                result = prior["result_json"]
                result = json.loads(result) if isinstance(result, str) else result
                if result == {"retired": True}:
                    raise AuthorityRefusal("stale_generation")
                return result
            if worker["status"] not in ("registered", "running"):
                raise AuthorityRefusal("stale_generation")
            if sequence != worker["last_sequence"] + 1:
                raise AuthorityRefusal("invalid_params")
            result, changed = apply(connection, payload)
            connection.execute(
                "INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(%s,%s,%s,%s)",
                (str(execution_id), sequence, digest, json.dumps(result, ensure_ascii=False, separators=(",", ":"))),
            )
            connection.execute(
                "UPDATE worker_executions SET last_sequence=%s,status='running' WHERE execution_id=%s",
                (sequence, str(execution_id)),
            )
            if changed:
                connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (str(session_id),))
            return result

    def _receipted_usage(self, *, epoch, execution_id, session_id, generation, sequence, operation, payload):
        import json
        import time
        if type(sequence) is not int or sequence < 1:
            raise AuthorityRefusal("invalid_params")
        try:
            encoded=json.dumps(dict(payload),ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False)
        except (TypeError,ValueError):
            raise AuthorityRefusal("invalid_params")
        if len(encoded.encode("utf-8",errors="surrogatepass")) > RECEIPT_PAYLOAD_MAX_BYTES:
            raise AuthorityRefusal("invalid_params")
        from persistence.authority.vocabulary import admission_fingerprint
        digest=admission_fingerprint(canonical_target=str(session_id),payload={"operation":operation,"payload":json.loads(encoded)})
        payload=json.loads(encoded)
        auxiliary=operation=="usage.auxiliary"
        source=None if auxiliary else payload.pop("source",None)
        task=payload.get("task","") if auxiliary else payload.get("task","")
        allowed=({"input_tokens","output_tokens","cache_read_tokens","cache_write_tokens","reasoning_tokens","api_call_count","estimated_cost_usd","model","billing_provider","billing_base_url","task"}
                 if auxiliary else {"input_tokens","output_tokens","cache_read_tokens","cache_write_tokens","reasoning_tokens","api_call_count","estimated_cost_usd","actual_cost_usd","cost_status","cost_source","pricing_version","model","billing_provider","billing_base_url","billing_mode","absolute","task","prompt_cache_clock"})
        def apply(connection, worker):
            if set(payload)-allowed: raise AuthorityRefusal("invalid_params")
            for key,value in payload.items():
                if key in ("input_tokens","output_tokens","cache_read_tokens","cache_write_tokens","reasoning_tokens","api_call_count"):
                    valid=type(value) is int and 0<=value<=2**53
                elif key in ("estimated_cost_usd","actual_cost_usd"):
                    valid=value is None or (type(value) in (int,float) and 0<=value<=1e12)
                elif key=="absolute": valid=type(value) is bool
                else: valid=value is None or (isinstance(value,str) and len(value)<=4096)
                if not valid: raise AuthorityRefusal("invalid_params")
            if auxiliary and (not isinstance(task,str) or not task): raise AuthorityRefusal("invalid_params")
            now=time.time()
            counters=("input_tokens","output_tokens","cache_read_tokens","cache_write_tokens","reasoning_tokens")
            usage={key:payload.get(key,0) for key in counters}
            usage.update(api_call_count=payload.get("api_call_count",1 if auxiliary else 0),estimated_cost_usd=payload.get("estimated_cost_usd") or 0)
            if auxiliary:
                model=payload.get("model") or "unknown"
                provider=payload.get("billing_provider") or ""
                base=payload.get("billing_base_url") or ""
                mode=""
                connection.execute(
                    "INSERT INTO session_model_usage(session_id,model,billing_provider,billing_base_url,billing_mode,task,api_call_count,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,reasoning_tokens,estimated_cost_usd,actual_cost_usd,first_seen,last_seen) "
                    "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,0,%s,%s) ON CONFLICT(session_id,model,billing_provider,billing_base_url,billing_mode,task) DO UPDATE SET "
                    "api_call_count=session_model_usage.api_call_count+EXCLUDED.api_call_count,input_tokens=session_model_usage.input_tokens+EXCLUDED.input_tokens,output_tokens=session_model_usage.output_tokens+EXCLUDED.output_tokens,cache_read_tokens=session_model_usage.cache_read_tokens+EXCLUDED.cache_read_tokens,cache_write_tokens=session_model_usage.cache_write_tokens+EXCLUDED.cache_write_tokens,reasoning_tokens=session_model_usage.reasoning_tokens+EXCLUDED.reasoning_tokens,estimated_cost_usd=session_model_usage.estimated_cost_usd+EXCLUDED.estimated_cost_usd,last_seen=EXCLUDED.last_seen",
                    (str(session_id),model,provider,base,mode,task,usage["api_call_count"],*(usage[k] for k in counters),usage["estimated_cost_usd"],now,now),
                )
            else:
                absolute=payload.get("absolute",False)
                has_usage=any(usage[k] for k in (*counters,"api_call_count")) or bool(usage["estimated_cost_usd"])
                has_accounted=has_usage or bool(payload.get("actual_cost_usd"))
                session=connection.execute("SELECT api_call_count,model,billing_provider FROM sessions WHERE id=%s",(str(session_id),)).fetchone()
                if session is None: raise AuthorityRefusal("not_found")
                model=payload.get("model")
                provider=payload.get("billing_provider")
                if not absolute and not task and session["api_call_count"]==0 and has_accounted and model and provider:
                    connection.execute("UPDATE sessions SET model=%s,billing_provider=%s,billing_base_url=%s,billing_mode=%s WHERE id=%s",(model,provider,payload.get("billing_base_url"),payload.get("billing_mode"),str(session_id)))
                columns={"input_tokens":"input_tokens","output_tokens":"output_tokens","cache_read_tokens":"cache_read_tokens","cache_write_tokens":"cache_write_tokens","reasoning_tokens":"reasoning_tokens","api_call_count":"api_call_count"}
                assigns=[]; args=[]
                for key,column in columns.items():
                    value=usage[key]
                    assigns.append(f"{column}="+(f"COALESCE({column},0)+%s" if not absolute else "%s")); args.append(value)
                estimated=usage["estimated_cost_usd"]
                assigns.append("estimated_cost_usd="+("COALESCE(estimated_cost_usd,0)+%s" if not absolute else "COALESCE(%s,0)")); args.append(estimated)
                if payload.get("actual_cost_usd") is not None:
                    assigns.append("actual_cost_usd="+("COALESCE(actual_cost_usd,0)+%s" if not absolute else "%s")); args.append(payload["actual_cost_usd"])
                for key in ("cost_status","cost_source","pricing_version"):
                    if payload.get(key) is not None: assigns.append(f"{key}=COALESCE(%s,{key})"); args.append(payload[key])
                if has_accounted:
                    for key in ("billing_provider","billing_base_url","billing_mode","model"):
                        if payload.get(key) is not None: assigns.append(f"{key}=COALESCE({key},%s)"); args.append(payload[key])
                clock=payload.get("prompt_cache_clock")
                if clock is not None:
                    try: saved=json.loads(clock)
                    except (TypeError,ValueError): saved=None
                    if isinstance(saved,dict):
                        archived=connection.execute("SELECT COUNT(*) AS n FROM messages WHERE session_id=%s AND NOT active AND compacted",(str(session_id),)).fetchone()["n"]
                        saved["generation"]=int(archived); clock=json.dumps(saved,separators=(",",":"),ensure_ascii=False)
                    assigns.append("prompt_cache_clock=%s"); args.append(clock)
                connection.execute("UPDATE sessions SET "+", ".join(assigns)+" WHERE id=%s",(*args,str(session_id)))
                if isinstance(source, str) and source:
                    from session_rules.surfaces import created_surface
                    surface=created_surface(source)
                    if surface:
                        connection.execute("UPDATE sessions SET created_source=%s WHERE id=%s AND created_source IS NULL",(surface,str(session_id)))
                if not absolute and has_usage:
                    connection.execute(
                        "INSERT INTO session_model_usage(session_id,model,billing_provider,billing_base_url,billing_mode,task,api_call_count,input_tokens,output_tokens,cache_read_tokens,cache_write_tokens,reasoning_tokens,estimated_cost_usd,actual_cost_usd,cost_status,cost_source,first_seen,last_seen) "
                        "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT(session_id,model,billing_provider,billing_base_url,billing_mode,task) DO UPDATE SET api_call_count=session_model_usage.api_call_count+EXCLUDED.api_call_count,input_tokens=session_model_usage.input_tokens+EXCLUDED.input_tokens,output_tokens=session_model_usage.output_tokens+EXCLUDED.output_tokens,cache_read_tokens=session_model_usage.cache_read_tokens+EXCLUDED.cache_read_tokens,cache_write_tokens=session_model_usage.cache_write_tokens+EXCLUDED.cache_write_tokens,reasoning_tokens=session_model_usage.reasoning_tokens+EXCLUDED.reasoning_tokens,estimated_cost_usd=session_model_usage.estimated_cost_usd+EXCLUDED.estimated_cost_usd,actual_cost_usd=session_model_usage.actual_cost_usd+EXCLUDED.actual_cost_usd,cost_status=COALESCE(EXCLUDED.cost_status,session_model_usage.cost_status),cost_source=COALESCE(EXCLUDED.cost_source,session_model_usage.cost_source),last_seen=EXCLUDED.last_seen",
                        (str(session_id),model or session["model"] or "unknown",provider or session["billing_provider"] or "",payload.get("billing_base_url") or "",payload.get("billing_mode") or "",task or "",usage["api_call_count"],*(usage[k] for k in counters),usage["estimated_cost_usd"],payload.get("actual_cost_usd") or 0,payload.get("cost_status"),payload.get("cost_source"),now,now),
                    )
            return {"value":None},True
        with self._store._write() as connection:
            self._store.admissions._epoch(connection,epoch)
            worker=self._assignment(connection,execution_id,session_id,generation)
            if worker["owner_epoch"]!=epoch: raise AuthorityRefusal("stale_epoch")
            old=connection.execute("SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",(str(execution_id),sequence)).fetchone()
            if old is not None:
                if old["payload_digest"]!=digest: raise AuthorityRefusal("admission_conflict")
                result=old["result_json"]; return json.loads(result) if isinstance(result,str) else result
            if worker["status"] not in ("registered","running"): raise AuthorityRefusal("stale_generation")
            if sequence!=worker["last_sequence"]+1: raise AuthorityRefusal("invalid_params")
            result,changed=apply(connection,worker)
            connection.execute("INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(%s,%s,%s,%s)",(str(execution_id),sequence,digest,json.dumps(result,separators=(",",":"),ensure_ascii=False)))
            connection.execute("UPDATE worker_executions SET last_sequence=%s,status='running' WHERE execution_id=%s",(sequence,str(execution_id)))
            if changed: connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",(str(session_id),))
            return result

    def record_usage(self, *, epoch, execution_id, session_id, generation, sequence, **usage):
        self._receipted_usage(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="usage.main",payload=usage)

    def record_auxiliary_usage(self, *, epoch, execution_id, session_id, generation, sequence, task, **usage):
        self._receipted_usage(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="usage.auxiliary",payload={**usage,"task":task})

    def persist_operation(self, *, epoch, execution_id, session_id, generation, sequence, operation, payload):
        """Persist the currently qualified raw worker operations from their wire payload."""
        if operation not in {"transcript.append", "session.tail_role", "usage.main", "session.create"}:
            raise AuthorityRefusal("invalid_params")
        if type(sequence) is not int or sequence < 1:
            raise AuthorityRefusal("invalid_params")
        if not isinstance(payload, dict):
            raise AuthorityRefusal("invalid_params")
        if operation == "transcript.append":
            allowed = {"messages", "turn_lease_holder"}
            if set(payload) - allowed or "messages" not in payload:
                # Malformed requests have no mutation to combine; preserve the owner's fence order.
                with self._store._write() as connection:
                    self._store.admissions._epoch(connection, epoch)
                    worker = self._assignment(connection, execution_id, session_id, generation)
                    if worker["owner_epoch"] != epoch:
                        raise AuthorityRefusal("stale_epoch")
                raise AuthorityRefusal("invalid_params")
            result = self.append_transcript(
                epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
                sequence=sequence, messages=payload["messages"],
                **({"turn_lease_holder": payload["turn_lease_holder"]} if "turn_lease_holder" in payload else {}),
            )
            from dataclasses import asdict
            return asdict(result)
        if operation in {"usage.main", "session.create"}:
            with self._store._write() as connection:
                self._store.admissions._epoch(connection, epoch)
                worker = self._assignment(connection, execution_id, session_id, generation)
                if worker["owner_epoch"] != epoch:
                    raise AuthorityRefusal("stale_epoch")
            raise AuthorityRefusal("invalid_params")
        digest = admission_fingerprint(canonical_target=str(session_id), payload={"operation": operation, "payload": payload})
        import json
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            worker = self._assignment(connection, execution_id, session_id, generation)
            if worker["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            receipt = connection.execute(
                "SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (str(execution_id), sequence),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                result = receipt["result_json"]
                return json.loads(result) if isinstance(result, str) else result
            if worker["status"] not in ("registered", "running"):
                raise AuthorityRefusal("stale_generation")
            if type(sequence) is not int or sequence != worker["last_sequence"] + 1:
                raise AuthorityRefusal("invalid_params")
            if payload:
                raise AuthorityRefusal("invalid_params")
            row = connection.execute(
                "SELECT role FROM messages WHERE session_id=%s AND active AND role NOT IN ('session_meta','system') ORDER BY id DESC LIMIT 1",
                (str(session_id),),
            ).fetchone()
            result = {"value": row["role"] if row else None}
            connection.execute(
                "INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(%s,%s,%s,%s)",
                (str(execution_id), sequence, digest, json.dumps(result, separators=(",", ":"))),
            )
            connection.execute(
                "UPDATE worker_executions SET last_sequence=%s,status='running' WHERE execution_id=%s",
                (sequence, str(execution_id)),
            )
            return result

    def latest_conversation_role(self, *, epoch, execution_id, session_id, generation, sequence):
        return self.persist_operation(
            epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
            sequence=sequence, operation="session.tail_role", payload={},
        )["value"]

    def set_session_system_prompt(self, *, epoch, execution_id, session_id, generation, sequence, system_prompt):
        if system_prompt is not None and (not isinstance(system_prompt, str) or len(system_prompt.encode("utf-8", errors="surrogatepass")) > RECEIPT_PAYLOAD_MAX_BYTES):
            raise AuthorityRefusal("invalid_params")

        def apply(connection, payload):
            if set(payload) != {"system_prompt"}:
                raise AuthorityRefusal("invalid_params")
            connection.execute("UPDATE sessions SET system_prompt=%s WHERE id=%s", (payload["system_prompt"], str(session_id)))
            return {"value": None}, True

        self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
                      sequence=sequence, operation="session.prompt", payload={"system_prompt": system_prompt}, apply=apply)

    def compression_watermark(self, *, epoch, execution_id, session_id, generation, sequence):
        def apply(connection, payload):
            if payload:
                raise AuthorityRefusal("invalid_params")
            row = connection.execute("SELECT COALESCE(MAX(id),0) AS value FROM messages WHERE session_id=%s AND active", (str(session_id),)).fetchone()
            return {"value": row["value"]}, False

        return self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
                             sequence=sequence, operation="compression.watermark", payload={}, apply=apply)["value"]

    def compression_session_context(self, *, epoch, execution_id, session_id, generation, sequence, target_session_id):
        def apply(connection, payload):
            if set(payload) != {"target"}:
                raise AuthorityRefusal("invalid_params")
            target = str(payload["target"])
            if target not in self._runtime_lineage(connection, session_id):
                raise AuthorityRefusal("permission_denied")
            row = connection.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired", (target,)).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            return {"session": dict(row)}, False

        return self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
                             sequence=sequence, operation="compression.context", payload={"target": target_session_id},
                             apply=apply)["session"]

    def reserve_child(self, *, epoch, execution_id, session_id, generation, sequence, secret,
                      profile_id, pid, birth, principal, max_concurrent_children, max_spawn_depth, refused=None):
        import json
        import secrets
        from persistence.authority.vocabulary import admission_fingerprint
        from persistence.workers.executions import ChildExecution, ChildReservation, WorkerDelegationPayload
        from persistence.workers.vocabulary import CHILD_SEPARATOR
        from session_rules.session_ids import new_session_id

        supplied = secret.payload if isinstance(secret, WorkerDelegationPayload) else {"secret": secret}
        if type(sequence) is not int or sequence < 1:
            raise AuthorityRefusal("invalid_params")
        encoded = json.dumps(supplied, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        digest_payload = json.loads(encoded)
        digest_secret = digest_payload.get("secret") if isinstance(digest_payload, dict) else None
        digest = admission_fingerprint(canonical_target=str(session_id), payload={
            "operation": "child.reserve", "payload": {"secret": digest_secret},
        })
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            worker = self._assignment(connection, execution_id, session_id, generation)
            if worker["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            prior = connection.execute(
                "SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (str(execution_id), sequence),
            ).fetchone()
            if prior is not None:
                if prior["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                result = prior["result_json"]
                result = json.loads(result) if isinstance(result, str) else result
            else:
                if worker["status"] not in ("registered", "running"):
                    raise AuthorityRefusal("stale_generation")
                if sequence != worker["last_sequence"] + 1:
                    raise AuthorityRefusal("invalid_params")
                if (not isinstance(digest_payload, dict) or set(digest_payload) != {"secret"}
                        or not isinstance(digest_secret, str) or not 16 <= len(digest_secret) <= 256):
                    raise AuthorityRefusal("invalid_params")
                if (type(max_concurrent_children) is not int or max_concurrent_children < 0
                        or type(max_spawn_depth) is not int or max_spawn_depth < 0
                        or not isinstance(principal, str) or not principal):
                    raise AuthorityRefusal("invalid_params")
                prefix = str(execution_id) + CHILD_SEPARATOR
                live = connection.execute(
                    "SELECT COUNT(*) AS n FROM worker_executions WHERE left(execution_id,length(%s))=%s "
                    "AND position('/' in substring(execution_id from %s))=0 AND status!='terminal'",
                    (prefix, prefix, len(prefix) + 1),
                ).fetchone()["n"]
                outcome = refused
                if outcome is None and prefix.count(CHILD_SEPARATOR) > max_spawn_depth:
                    outcome = "delegation_depth_exceeded"
                if outcome is None and live >= max_concurrent_children:
                    outcome = "delegation_capacity"
                if outcome is not None:
                    result = {"refused": outcome}
                else:
                    parent = connection.execute("SELECT profile_name FROM sessions WHERE id=%s", (str(session_id),)).fetchone()
                    child_sid = str(new_session_id())
                    child_eid = prefix + secrets.token_hex(8)
                    claim = admission_fingerprint(
                        canonical_target=child_sid,
                        payload={"profile_id": profile_id, "pid": pid, "birth": birth,
                                 "session_id": child_sid, "execution_id": child_eid, "generation": 0,
                                 "secret": digest_secret, "principal": principal},
                    )
                    connection.execute(
                        "INSERT INTO sessions(id,source,profile_name,started_at,parent_session_id,lineage_kind,model_config) "
                        "VALUES(%s,'subagent',%s,extract(epoch from now()),%s,'delegate',%s::jsonb)",
                        (child_sid, parent["profile_name"], str(session_id), json.dumps({"_delegate_from": str(session_id)})),
                    )
                    connection.execute(
                        "INSERT INTO worker_executions(execution_id,session_id,kind,owner_epoch,generation,status,adoption_digest) "
                        "VALUES(%s,%s,'child',%s,0,'running',%s)",
                        (child_eid, child_sid, epoch, self._secret_digest(claim)),
                    )
                    result = {"child": {"session_id": child_sid, "execution_id": child_eid, "generation": 0}}
                connection.execute(
                    "INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(%s,%s,%s,%s)",
                    (str(execution_id), sequence, digest, json.dumps(result, separators=(",", ":"))),
                )
                connection.execute(
                    "UPDATE worker_executions SET last_sequence=%s,status='running' WHERE execution_id=%s",
                    (sequence, str(execution_id)),
                )
                connection.execute("UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (str(session_id),))
        if "refused" in result:
            return ChildReservation(refused=result["refused"])
        child = result["child"]
        return ChildReservation(child=ChildExecution(
            session_id=SessionId(child["session_id"]), execution_id=WorkerExecutionId(child["execution_id"]),
            generation=ExecutionGeneration(child["generation"]),
        ))

    def register(self, *, epoch, execution_id, session_id, generation, kind, adoption_secret, require_idle=False):
        for value in (execution_id, session_id):
            if not isinstance(value, str) or not value or len(value) > 1024:
                raise AuthorityRefusal("invalid_params")
        kind_value = getattr(kind, "value", kind)
        if kind_value not in {item.value for item in WorkerKind} or type(require_idle) is not bool:
            raise AuthorityRefusal("invalid_params")
        digest = self._secret_digest(adoption_secret)
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            session = connection.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s AND NOT retired", (str(session_id),),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            if type(generation) is not int or session["runtime_generation"] != generation:
                raise AuthorityRefusal("stale_generation")
            old = connection.execute(
                "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
            if old is not None:
                if (old["session_id"], old["generation"], old["kind"], old["owner_epoch"], old["adoption_digest"]) != (
                    str(session_id), generation, kind_value, epoch, digest,
                ):
                    raise AuthorityRefusal("admission_conflict")
                return self._record(old)

            lineage = self._runtime_lineage(connection, session_id)
            if require_idle:
                pending = connection.execute(
                    "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) "
                    "AND status IN ('queued','started','unknown') LIMIT 1", (lineage,),
                ).fetchone()
                if pending:
                    raise AuthorityRefusal("stale_generation")
            live_worker = connection.execute(
                "SELECT 1 FROM worker_executions WHERE session_id=ANY(%s) "
                "AND status IN ('registered','running','unknown') LIMIT 1", (lineage,),
            ).fetchone()
            if live_worker:
                raise AuthorityRefusal("stale_generation")
            unknown = connection.execute(
                "SELECT 1 FROM session_admissions WHERE target_session_id=ANY(%s) "
                "AND status='unknown' LIMIT 1", (lineage,),
            ).fetchone()
            if unknown:
                raise AuthorityRefusal("unknown_execution")
            row = connection.execute(
                "INSERT INTO worker_executions(execution_id,session_id,kind,owner_epoch,generation,status,adoption_digest) "
                "VALUES(%s,%s,%s,%s,%s,'registered',%s) RETURNING *",
                (str(execution_id), str(session_id), kind_value, epoch, generation, digest),
            ).fetchone()
            return self._record(row)

    def adopt(self, *, epoch, execution_id, session_id, generation, adoption_secret):
        if not isinstance(adoption_secret, str) or len(adoption_secret) > 1024:
            raise AuthorityRefusal("invalid_params")
        digest = self._secret_digest(adoption_secret)
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            row = self._assignment(connection, execution_id, session_id, generation)
            if row["status"] == "terminal":
                raise AuthorityRefusal("stale_generation")
            if not hmac.compare_digest(row["adoption_digest"], digest):
                raise AuthorityRefusal("permission_denied")
            if str(execution_id).startswith("admission-worker:") and row["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            linked = connection.execute(
                "SELECT * FROM session_admissions WHERE generation=%s AND owner_epoch=%s "
                "AND status IN ('started','unknown') AND (target_session_id=%s OR EXISTS ("
                "SELECT 1 FROM jsonb_array_elements_text(lineage_json::jsonb) AS j(value) WHERE j.value=%s)) "
                "ORDER BY seq LIMIT 2 FOR UPDATE",
                (generation, row["owner_epoch"], str(session_id), str(session_id)),
            ).fetchall()
            if len(linked) > 1:
                raise AuthorityRefusal("admission_conflict")
            if linked:
                changed = connection.execute(
                    "UPDATE session_admissions SET owner_epoch=%s,status='started' WHERE admission_id=%s "
                    "AND generation=%s AND owner_epoch=%s AND status IN ('started','unknown')",
                    (epoch, linked[0]["admission_id"], generation, row["owner_epoch"]),
                )
                if changed.rowcount != 1:
                    raise AuthorityRefusal("stale_generation")
            updated = connection.execute(
                "UPDATE worker_executions SET owner_epoch=%s,status='running' WHERE execution_id=%s RETURNING *",
                (epoch, str(execution_id)),
            ).fetchone()
            return self._record(updated)

    def verify_claim(self, *, execution_id, session_id, generation, adoption_secret):
        with self._store._read() as connection:
            row = connection.execute(
                "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
        if row is None:
            raise AuthorityRefusal("not_found")
        if row["session_id"] != str(session_id):
            raise AuthorityRefusal("permission_denied")
        if type(generation) is not int or row["generation"] != generation:
            raise AuthorityRefusal("stale_generation")
        digest = self._secret_digest(adoption_secret)
        if not hmac.compare_digest(row["adoption_digest"], digest):
            raise AuthorityRefusal("permission_denied")
        return self._record(row)

    def execution_session(self, *, execution_id):
        with self._store._read() as connection:
            row = connection.execute(
                "SELECT session_id FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
        return SessionId(row["session_id"]) if row else None

    def has_live_worker(self):
        with self._store._read() as connection:
            return connection.execute(
                "SELECT 1 FROM worker_executions WHERE status!='terminal' LIMIT 1",
            ).fetchone() is not None

    def claim_origin(self, *, execution_id, session_id):
        """Return the first parent recorded by a committed compression publication, else the addressed id."""
        with self._store._read() as connection:
            row = connection.execute(
                "SELECT result_json FROM worker_receipts WHERE execution_id=%s "
                "AND result_json::jsonb #>> '{worker_assignment,parent}' IS NOT NULL ORDER BY sequence LIMIT 1",
                (str(execution_id),),
            ).fetchone()
        if row is None:
            return SessionId(str(session_id))
        result = row["result_json"]
        if isinstance(result, str): result = json.loads(result)
        return SessionId(result["worker_assignment"]["parent"])

    def publication_target(self, *, execution_id, session_id, generation, sequence, operation, payload):
        """Resolve only an exact compression-publication replay to the execution's current assignment."""
        if operation != "compression.publish":
            return SessionId(str(session_id))
        if type(sequence) is not int or sequence < 1:
            raise AuthorityRefusal("invalid_params")
        digest = admission_fingerprint(
            canonical_target=str(session_id), payload={"operation": operation, "payload": dict(payload)},
        )
        with self._store._read() as connection:
            row = connection.execute(
                "SELECT w.session_id,r.payload_digest,r.result_json FROM worker_executions w "
                "LEFT JOIN worker_receipts r ON r.execution_id=w.execution_id AND r.sequence=%s "
                "WHERE w.execution_id=%s",
                (sequence, str(execution_id)),
            ).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            target = str(session_id)
            result = row["result_json"]
            if row["payload_digest"] == digest and result is not None:
                if isinstance(result, str): result = json.loads(result)
                assignment = result.get("worker_assignment")
                if assignment and assignment.get("parent") == target:
                    target = row["session_id"]
            assignment = self._assignment(connection, execution_id, target, generation)
        return SessionId(assignment["session_id"])

    def append_transcript(self, *, epoch, execution_id, session_id, generation, sequence, messages, **options):
        import json
        from persistence.conversation.messages import NewMessage
        from persistence.authority.vocabulary import admission_fingerprint

        if type(sequence) is not int or sequence < 1 or set(options) - {"turn_lease_holder"}:
            raise AuthorityRefusal("invalid_params")
        payload_messages = [dict(message) if isinstance(message, dict) else message for message in messages]
        payload = {"messages": payload_messages, **options}
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if len(encoded.encode("utf-8", errors="surrogatepass")) > RECEIPT_PAYLOAD_MAX_BYTES:
            raise AuthorityRefusal("invalid_params")
        digest = admission_fingerprint(canonical_target=str(session_id), payload={
            "operation": "transcript.append", "payload": json.loads(encoded),
        })
        if not isinstance(payload_messages, list) or len(payload_messages) > TRANSCRIPT_BATCH_MAX:
            raise AuthorityRefusal("invalid_params")
        for message in payload_messages:
            if (not isinstance(message, dict) or set(message) - WORKER_MESSAGE_FIELDS
                    or message.get("role") not in {"user", "assistant", "system", "tool"}):
                raise AuthorityRefusal("invalid_params")
        holder = options.get("turn_lease_holder")
        if holder is not None and (not isinstance(holder, str) or not holder or len(holder) > 1024):
            raise AuthorityRefusal("invalid_params")

        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            worker = self._assignment(connection, execution_id, session_id, generation)
            if worker["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            receipt = connection.execute(
                "SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (str(execution_id), sequence),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                result = json.loads(receipt["result_json"])
                if result == {"retired": True}:
                    raise AuthorityRefusal("stale_generation")
                return WorkerAppendResult(
                    count=result["count"],
                    annotations=tuple(RowAnnotation.from_wire(item) for item in result["annotations"]),
                )
            if worker["status"] not in ("registered", "running"):
                raise AuthorityRefusal("stale_generation")
            if sequence != worker["last_sequence"] + 1:
                raise AuthorityRefusal("invalid_params")
            from persistence.conversation.messages import NewMessage
            annotations = row_annotations(payload_messages)
            for index, message in enumerate(payload_messages):
                exists = message.get("_row_id")
                if exists is not None:
                    present = connection.execute(
                        "SELECT 1 FROM messages WHERE id=%s AND session_id=%s",
                        (exists, str(session_id)),
                    ).fetchone()
                    if present is None:
                        raise AuthorityRefusal("permission_denied")
                values = {key: value for key, value in message.items() if key in NewMessage.__dataclass_fields__}
                if "tool_calls" in values and isinstance(values["tool_calls"], list):
                    values["tool_calls"] = tuple(values["tool_calls"])
                connection.execute(
                    "SELECT pg_advisory_xact_lock(hashtext(%s))", ("hermes.transcript." + str(session_id),),
                )
                inserted = self._store.messages._append(connection, str(session_id), NewMessage(**values))
                stamp = connection.execute("SELECT timestamp FROM messages WHERE id=%s", (inserted["id"],)).fetchone()["timestamp"]
                annotations[index]["_row_id"] = inserted["id"]
                annotations[index]["timestamp"] = stamp
            result = {"count": len(payload_messages), "annotations": annotations}
            connection.execute(
                "INSERT INTO worker_receipts(execution_id,sequence,payload_digest,result_json) VALUES(%s,%s,%s,%s)",
                (str(execution_id), sequence, digest, json.dumps(result, ensure_ascii=False, allow_nan=False)),
            )
            connection.execute(
                "UPDATE worker_executions SET last_sequence=%s,status='running' WHERE execution_id=%s",
                (sequence, str(execution_id)),
            )
            if payload_messages:
                connection.execute(
                    "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s", (str(session_id),),
                )
            return WorkerAppendResult(
                count=result["count"],
                annotations=tuple(RowAnnotation.from_wire(item) for item in result["annotations"]),
            )

    def reserve_for_admission(
        self, *, epoch, admission_id, principal_id, profile_id, pid, birth,
        secret, owner, worker_subject=None,
    ) -> AdmissionWorkerScope:
        # Adapted from the maintained gateway/session_worker_reservation.py.
        # The incumbent binds bootstrap identity through the adoption digest.
        with self._store._write() as conn:
            self._store.admissions._epoch(conn, epoch)
            admission = conn.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s", (admission_id,),
            ).fetchone()
            if admission is None:
                raise AuthorityRefusal("not_found")
            if admission["status"] != "started" or admission["owner_epoch"] != epoch:
                raise AuthorityRefusal("producer_not_started")
            if not same_owner(admission["principal_id"], principal_id, owner):
                raise AuthorityRefusal("permission_denied")
            session_id = admission["target_session_id"]
            binding = conn.execute(
                "SELECT value FROM state_meta WHERE key=%s", ("gateway.local_policy.v1:" + session_id,),
            ).fetchone()
            if binding is not None:
                try:
                    receipt = json.loads(binding["value"])
                    lineage = receipt.get("lineage", [receipt["session_id"]])
                    physical = str(receipt["entry"]["session_id"])
                    if (not lineage or lineage[0] != receipt["session_id"] or lineage[-1] != physical
                            or physical not in self._runtime_lineage(conn, session_id)):
                        raise AuthorityRefusal("storage_unavailable")
                    if conn.execute(
                        "SELECT 1 FROM sessions c JOIN sessions p ON p.id=c.parent_session_id "
                        "WHERE p.id=%s AND (p.end_reason='compression' OR "
                        "(p.end_reason='session_reset' AND c.model_config->>'_reset_from'=p.id)) LIMIT 1",
                        (physical,),
                    ).fetchone():
                        raise AuthorityRefusal("storage_unavailable")
                    session_id = physical
                except (KeyError, TypeError, ValueError) as exc:
                    raise AuthorityRefusal("storage_unavailable") from exc
            generation = admission["generation"]
            session = conn.execute(
                "SELECT runtime_generation FROM sessions WHERE id=%s", (session_id,),
            ).fetchone()
            if session is None:
                raise AuthorityRefusal("not_found")
            if session["runtime_generation"] != generation:
                raise AuthorityRefusal("stale_generation")
            execution_id = "admission-worker:" + admission_id
            if conn.execute(
                "SELECT 1 FROM worker_executions WHERE execution_id=%s", (execution_id,),
            ).fetchone():
                raise AuthorityRefusal("admission_conflict")
            if conn.execute(
                "SELECT 1 FROM worker_executions WHERE session_id=%s AND status!='terminal'",
                (session_id,),
            ).fetchone():
                raise AuthorityRefusal("stale_generation")
            scope = dict(
                profile_id=profile_id, session_id=session_id, execution_id=execution_id,
                generation=generation, pid=pid, birth=birth, secret=secret,
            )
            claim = admission_fingerprint(
                canonical_target=session_id,
                payload=scope | {"principal": worker_subject or principal_id},
            )
            conn.execute(
                "INSERT INTO worker_executions "
                "(execution_id,session_id,kind,owner_epoch,generation,status,adoption_digest) "
                "VALUES (%s,%s,'compute',%s,%s,'registered',%s)",
                (execution_id, session_id, epoch, generation, hashlib.sha256(claim.encode()).hexdigest()),
            )
            return AdmissionWorkerScope(**scope, epoch=epoch)

    def lose_reservation(self, *, epoch, admission_id, execution_id, generation):
        with self._store._write() as connection:
            self._store.admissions._epoch(connection, epoch)
            admission = connection.execute(
                "SELECT * FROM session_admissions WHERE admission_id=%s", (str(admission_id),),
            ).fetchone()
            if admission is None:
                raise AuthorityRefusal("not_found")
            if (admission["status"] != "started" or admission["owner_epoch"] != epoch
                    or admission["generation"] != generation):
                raise AuthorityRefusal("stale_generation")
            worker = connection.execute(
                "SELECT * FROM worker_executions WHERE execution_id=%s", (str(execution_id),),
            ).fetchone()
            if (worker is None or worker["generation"] != generation or worker["owner_epoch"] != epoch
                    or worker["status"] not in ("registered", "running", "unknown")):
                raise AuthorityRefusal("stale_generation")
            connection.execute(
                "UPDATE worker_executions SET status='terminal' WHERE execution_id=%s", (str(execution_id),),
            )
            connection.execute(
                "UPDATE worker_receipts SET result_json=%s WHERE execution_id=%s "
                "AND (result_json::jsonb ? 'session' OR result_json::jsonb ? 'messages')",
                ('{"retired":true}', str(execution_id)),
            )
            connection.execute(
                "UPDATE session_admissions SET status='unknown' WHERE admission_id=%s", (str(admission_id),),
            )
            connection.execute(
                "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",
                (admission["target_session_id"],),
            )

    def finish(self, *, epoch, execution_id, session_id, generation, sequence) -> None:
        import time
        if type(sequence) is not int or not 1 <= sequence <= 2**63 - 1:
            raise AuthorityRefusal("invalid_params")
        digest = admission_fingerprint(
            canonical_target=session_id,
            payload={"operation": "execution.finish", "payload": {}},
        )
        with self._store._write() as conn:
            self._store.admissions._epoch(conn, epoch)
            row = conn.execute(
                "SELECT w.*, s.runtime_generation FROM worker_executions w "
                "JOIN sessions s ON s.id=w.session_id WHERE w.execution_id=%s",
                (execution_id,),
            ).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            if row["session_id"] != session_id:
                raise AuthorityRefusal("permission_denied")
            if row["generation"] != generation or row["runtime_generation"] != generation:
                raise AuthorityRefusal("stale_generation")
            if row["owner_epoch"] != epoch:
                raise AuthorityRefusal("stale_epoch")
            receipt = conn.execute(
                "SELECT payload_digest FROM worker_receipts WHERE execution_id=%s AND sequence=%s",
                (execution_id, sequence),
            ).fetchone()
            if receipt is not None:
                if receipt["payload_digest"] != digest:
                    raise AuthorityRefusal("admission_conflict")
                return
            if row["status"] not in ("registered", "running"):
                raise AuthorityRefusal("stale_generation")
            if sequence != row["last_sequence"] + 1:
                raise AuthorityRefusal("invalid_params")
            conn.execute(
                "INSERT INTO worker_receipts (execution_id,sequence,payload_digest,result_json) "
                "VALUES (%s,%s,%s,%s)",
                (execution_id, sequence, digest, '{"status":"terminal"}'),
            )
            conn.execute(
                "UPDATE worker_executions SET last_sequence=%s,status='terminal' WHERE execution_id=%s",
                (sequence, execution_id),
            )
            prefix = str(execution_id) + "/child:"
            descendants = conn.execute(
                "SELECT execution_id,session_id FROM worker_executions "
                "WHERE left(execution_id,length(%s))=%s AND status!='terminal' FOR UPDATE",
                (prefix, prefix),
            ).fetchall()
            for child in descendants:
                conn.execute("UPDATE worker_executions SET status='terminal' WHERE execution_id=%s", (child["execution_id"],))
                conn.execute(
                    "UPDATE worker_receipts SET result_json=%s WHERE execution_id=%s "
                    "AND (result_json::jsonb ? 'session' OR result_json::jsonb ? 'messages')",
                    ('{"retired":true}', child["execution_id"]),
                )
                conn.execute(
                    "UPDATE sessions SET ended_at=COALESCE(ended_at,%s),end_reason=COALESCE(end_reason,'agent_close') WHERE id=%s",
                    (time.time(), child["session_id"]),
                )
            if row["kind"] == "child":
                conn.execute(
                    "UPDATE sessions SET ended_at=COALESCE(ended_at,%s),end_reason=COALESCE(end_reason,'agent_close') WHERE id=%s",
                    (time.time(), session_id),
                )
            conn.execute(
                "UPDATE worker_receipts SET result_json=%s WHERE execution_id=%s "
                "AND (result_json::jsonb ? 'session' OR result_json::jsonb ? 'messages')",
                ('{"retired":true}', execution_id),
            )
            conn.execute(
                "UPDATE sessions SET runtime_revision=runtime_revision+1 WHERE id=%s",
                (session_id,),
            )
