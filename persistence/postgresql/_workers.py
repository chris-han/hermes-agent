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
from persistence.workers.vocabulary import HANDOFF_MESSAGE_FIELDS, RECEIPT_PAYLOAD_MAX_BYTES, TRANSCRIPT_BATCH_MAX, WORKER_MESSAGE_FIELDS, row_annotations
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
            if operation == "compression.publish":
                replay=connection.execute("SELECT payload_digest,result_json FROM worker_receipts WHERE execution_id=%s AND sequence=%s",(str(execution_id),sequence)).fetchone()
                current=connection.execute("SELECT session_id,owner_epoch FROM worker_executions WHERE execution_id=%s",(str(execution_id),)).fetchone()
                if replay is not None and current is not None and current["session_id"]!=str(session_id):
                    result=replay["result_json"]; result=json.loads(result) if isinstance(result,str) else result
                    if replay["payload_digest"]!=digest or result.get("worker_assignment",{}).get("parent")!=str(session_id): raise AuthorityRefusal("admission_conflict")
                    if current["owner_epoch"]!=epoch: raise AuthorityRefusal("stale_epoch")
                    return result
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

    @staticmethod
    def _worker_delegation_identity(execution_id, worker_pid, worker_birth):
        import math
        if not isinstance(execution_id,str) or not execution_id or len(execution_id)>512:
            raise AuthorityRefusal("invalid_params")
        if type(worker_pid) is not int or worker_pid<=0:
            raise AuthorityRefusal("invalid_params")
        if type(worker_birth) not in (int,float) or not math.isfinite(worker_birth) or worker_birth<0:
            raise AuthorityRefusal("invalid_params")

    def _delegation_receipt(self, *, epoch, execution_id, session_id, generation, sequence,
                            operation, payload, worker_pid, worker_birth, owner_started_at=None,
                            probe_refused=None):
        import json,time
        from persistence.authority.coordination import (
            COMPLETION_DELIVERIES, DELEGATION_CLAIM_STALE_SECONDS, DELEGATION_COMPLETION_STATUSES,
            DELEGATION_EVENT_KEYS, DELEGATION_MAX_DELIVERY_ATTEMPTS, DELEGATION_ORIGIN_SOURCES,
            DELEGATION_ROUTE_KEYS, DELEGATION_TASK_KEYS,
        )
        self._worker_delegation_identity(execution_id,worker_pid,worker_birth)
        if not isinstance(payload,dict): raise AuthorityRefusal("invalid_params")
        route={"session_key":"origin_session","parent_session_id":"parent_session_id",
               "origin_ui_session_id":"origin_ui_session_id","origin_session_id":"origin_session_id"}
        def owned(c, delegation_id):
            if not isinstance(delegation_id,str) or not delegation_id or len(delegation_id)>512: raise AuthorityRefusal("invalid_params")
            row=c.execute("SELECT * FROM async_delegations WHERE delegation_id=%s",(delegation_id,)).fetchone()
            if row is None: raise AuthorityRefusal("not_found")
            if row["parent_session_id"]!=str(session_id) or row["owner_execution_id"]!=str(execution_id): raise AuthorityRefusal("permission_denied")
            return row
        def apply(c,p):
            if operation=="delegation.dispatch":
                required={"delegation_id","task","dispatched_at",*route}
                if set(p)!=required or not isinstance(p.get("delegation_id"),str) or not p["delegation_id"] or len(p["delegation_id"])>512 or type(p.get("dispatched_at")) not in (int,float) or not __import__("math").isfinite(p["dispatched_at"]) or p["dispatched_at"]<0 or not isinstance(p.get("task"),dict) or set(p["task"])-DELEGATION_TASK_KEYS: raise AuthorityRefusal("invalid_params")
                session=c.execute("SELECT source,session_key FROM sessions WHERE id=%s",(str(session_id),)).fetchone()
                if session is None or session["source"] not in DELEGATION_ORIGIN_SOURCES: raise AuthorityRefusal("unsupported_producer")
                if p["parent_session_id"]!=str(session_id) or p["session_key"]!=(session["session_key"] or "") or p["origin_ui_session_id"] not in ("",str(session_id)) or p["origin_session_id"] not in ("",str(session_id)): raise AuthorityRefusal("permission_denied")
                old=c.execute("SELECT 1 FROM async_delegations WHERE delegation_id=%s",(p["delegation_id"],)).fetchone()
                if old: owned(c,p["delegation_id"]); raise AuthorityRefusal("admission_conflict")
                if probe_refused is not None: raise AuthorityRefusal(probe_refused)
                if owner_started_at is not None and (type(owner_started_at) is not int or owner_started_at<0): raise AuthorityRefusal("invalid_params")
                now=time.time(); c.execute("INSERT INTO async_delegations(delegation_id,origin_session,origin_ui_session_id,parent_session_id,state,dispatched_at,updated_at,delivery_state,delivery_attempts,owner_pid,owner_started_at,task_json,origin_session_id,owner_execution_id) VALUES(%s,%s,%s,%s,'running',%s,%s,'pending',0,%s,%s,%s,%s,%s)",(p["delegation_id"],p["session_key"],p["origin_ui_session_id"],str(session_id),p["dispatched_at"],now,worker_pid,owner_started_at,json.dumps(p["task"]),p["origin_session_id"],str(execution_id)))
                return {"value":None},True
            if operation=="delegation.complete":
                if set(p)-{"event","result","delivery"} or not {"event","result"}<=set(p): raise AuthorityRefusal("invalid_params")
                event=p["event"]; delivery=p.get("delivery","pending")
                if delivery not in COMPLETION_DELIVERIES or not isinstance(event,dict) or set(event)-DELEGATION_EVENT_KEYS or not isinstance(p["result"],dict) or event.get("type")!="async_delegation" or event.get("status") not in DELEGATION_COMPLETION_STATUSES: raise AuthorityRefusal("invalid_params")
                row=owned(c,event.get("delegation_id"))
                if any(event.get(key,"")!=(row[col] or "") for key,col in route.items()): raise AuthorityRefusal("permission_denied")
                completed=event.get("completed_at")
                if type(completed) not in (int,float) or not __import__("math").isfinite(completed) or completed<0: raise AuthorityRefusal("invalid_params")
                if row["state"]!="running": raise AuthorityRefusal("admission_conflict")
                c.execute("UPDATE async_delegations SET state=%s,completed_at=%s,updated_at=%s,event_json=%s,result_json=%s,delivery_state=%s WHERE delegation_id=%s",(event["status"],completed,time.time(),json.dumps(event),json.dumps(p["result"]),delivery,event["delegation_id"]))
                return {"value":None},True
            if operation=="delegation.child":
                if set(p)!={"delegation_id","entry"}: raise AuthorityRefusal("invalid_params")
                row=owned(c,p["delegation_id"]); entry=p["entry"]
                if not isinstance(entry,dict) or type(entry.get("task_index")) is not int or entry["task_index"]<0: raise AuthorityRefusal("invalid_params")
                if row["state"]=="running":
                    old=json.loads(row["result_json"] or "{}"); results=[x for x in old.get("results",[]) if x.get("task_index")!=entry["task_index"]]; results.append(entry)
                    c.execute("UPDATE async_delegations SET result_json=%s,updated_at=%s WHERE delegation_id=%s",(json.dumps({"results":results,"partial":True}),time.time(),p["delegation_id"]))
                return {"value":None},row["state"]=="running"
            if operation=="delegation.read":
                if set(p)!={"delegation_id"}: raise AuthorityRefusal("invalid_params")
                row=owned(c,p["delegation_id"]); value={k:row[k] for k in ("delegation_id","origin_session","state","dispatched_at","completed_at","delivery_state","delivery_attempts","origin_session_id")}; value["result"]=json.loads(row["result_json"]) if row["result_json"] else None
                return {"value":value},False
            if operation in {"delegation.claim","delegation.ack","delegation.drop","delegation.defer","delegation.release"}:
                if set(p)!={"delegation_id","claim_id"}: raise AuthorityRefusal("invalid_params")
                row=owned(c,p["delegation_id"])
                if not isinstance(p.get("claim_id"),str) or not p["claim_id"] or len(p["claim_id"])>512: raise AuthorityRefusal("invalid_params")
                now=time.time()
                if operation=="delegation.claim":
                    if row["state"]=="running": return {"value":False},False
                    n=c.execute("UPDATE async_delegations SET delivery_claim=%s,delivery_claimed_at=%s,delivery_attempts=delivery_attempts+1,updated_at=%s WHERE delegation_id=%s AND delivery_state='pending' AND (delivery_claim IS NULL OR delivery_claimed_at<%s)",(p["claim_id"],now,now,p["delegation_id"],now-DELEGATION_CLAIM_STALE_SECONDS)).rowcount
                    return {"value":n==1},n==1
                updates={"ack":"delivery_state='delivered',delivered_at=%s","drop":"delivery_state='dropped'","defer":"delivery_attempts=GREATEST(0,delivery_attempts-1)","release":"delivery_state=CASE WHEN delivery_attempts>=%s THEN 'dropped' ELSE delivery_state END"}
                action=operation.rsplit(".",1)[1]; params=[]
                if action in ("ack","release"): params.append(now if action=="ack" else DELEGATION_MAX_DELIVERY_ATTEMPTS)
                n=c.execute("UPDATE async_delegations SET "+updates[action]+",updated_at=%s,delivery_claim=NULL,delivery_claimed_at=NULL WHERE delegation_id=%s AND delivery_state='pending' AND delivery_claim=%s",(*params,now,p["delegation_id"],p["claim_id"])).rowcount
                return {"value":n==1},n==1
            if operation=="delegation.unscheduled":
                if set(p)!={"delegation_id"}: raise AuthorityRefusal("invalid_params")
                row=owned(c,p["delegation_id"])
                if row["state"]!="running" or row["result_json"] is not None: raise AuthorityRefusal("admission_conflict")
                c.execute("DELETE FROM async_delegations WHERE delegation_id=%s",(p["delegation_id"],))
                return {"value":None},True
            raise AuthorityRefusal("invalid_params")
        return self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation=operation,payload=payload,apply=apply)

    def _ledger(self, operation, value, *, epoch, execution_id, session_id, generation, sequence,
                worker_pid, worker_birth, owner_started_at=None, probe_refused=None):
        from persistence.workers.delegations import delegation_payload
        return self._delegation_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,
            sequence=sequence,operation=operation,payload=delegation_payload(value),worker_pid=worker_pid,
            worker_birth=worker_birth,owner_started_at=owner_started_at,probe_refused=probe_refused)

    def dispatch_delegation(self, *, epoch, execution_id, session_id, generation, sequence, dispatch, worker_pid, worker_birth, owner_started_at=None, probe_refused=None):
        self._ledger("delegation.dispatch",dispatch,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth,owner_started_at=owner_started_at,probe_refused=probe_refused)

    def complete_delegation(self, *, epoch, execution_id, session_id, generation, sequence, completion, worker_pid, worker_birth):
        self._ledger("delegation.complete",completion,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)

    def record_delegation_child(self, *, epoch, execution_id, session_id, generation, sequence, child, worker_pid, worker_birth):
        self._ledger("delegation.child",child,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)

    def read_delegation(self, *, epoch, execution_id, session_id, generation, sequence, delegation_id, worker_pid, worker_birth):
        from persistence.workers.delegations import WorkerDelegationView
        value=self._ledger("delegation.read",delegation_id,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)["value"]
        return WorkerDelegationView(**value)

    def _delivery(self, action, claim, *, epoch, execution_id, session_id, generation, sequence, worker_pid, worker_birth):
        return bool(self._ledger("delegation."+action,claim,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)["value"])

    def claim_delegation_delivery(self, *, epoch, execution_id, session_id, generation, sequence, claim, worker_pid, worker_birth): return self._delivery("claim",claim,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)
    def ack_delegation_delivery(self, *, epoch, execution_id, session_id, generation, sequence, claim, worker_pid, worker_birth): return self._delivery("ack",claim,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)
    def drop_delegation_delivery(self, *, epoch, execution_id, session_id, generation, sequence, claim, worker_pid, worker_birth): return self._delivery("drop",claim,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)
    def defer_delegation_delivery(self, *, epoch, execution_id, session_id, generation, sequence, claim, worker_pid, worker_birth): return self._delivery("defer",claim,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)
    def release_delegation_delivery(self, *, epoch, execution_id, session_id, generation, sequence, claim, worker_pid, worker_birth): return self._delivery("release",claim,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)

    def withdraw_delegation(self, *, epoch, execution_id, session_id, generation, sequence, delegation_id, worker_pid, worker_birth):
        self._ledger("delegation.unscheduled",delegation_id,epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,worker_pid=worker_pid,worker_birth=worker_birth)

    def pending_delegation_event(self, *, execution_id, session_id, delegation_id):
        if not isinstance(delegation_id,str) or not delegation_id or len(delegation_id)>512: raise AuthorityRefusal("invalid_params")
        with self._store._read() as c:
            row=c.execute("SELECT parent_session_id,owner_execution_id,delivery_state,event_json FROM async_delegations WHERE delegation_id=%s",(str(delegation_id),)).fetchone()
        if row is None: raise AuthorityRefusal("not_found")
        if row["parent_session_id"]!=str(session_id) or row["owner_execution_id"]!=str(execution_id): raise AuthorityRefusal("permission_denied")
        return json.loads(row["event_json"]) if row["delivery_state"]=="pending" and row["event_json"] else None

    def persist_operation(self, *, epoch, execution_id, session_id, generation, sequence, operation, payload):
        """Persist the currently qualified raw worker operations from their wire payload."""
        if operation == "compression.publish":
            from persistence.workers.compaction import WorkerCompressionPublication
            if not isinstance(payload,dict): raise AuthorityRefusal("invalid_params")
            try:
                publication=WorkerCompressionPublication(**payload)
            except (TypeError,ValueError) as exc:
                raise AuthorityRefusal("invalid_params") from exc
            result=self.publish_compression_child(epoch=epoch,execution_id=execution_id,session_id=session_id,
                generation=generation,sequence=sequence,publication=publication)
            return {"worker_assignment":{"parent":str(result.parent),"session_id":str(result.session_id)},
                    "annotations":[{"_row_id":a.row_id,"timestamp":a.timestamp,"_db_row_snapshot":a.db_row_snapshot,
                                    "_canonical_row":a.canonical_row,"message_uid":a.message_uid,
                                    "_tool_call_uids":a.tool_call_uids,"_tool_call_uid":a.tool_call_uid} for a in result.annotations]}
        raw_dispatch={"session.user_content":"set_user_message_content","session.message_api_content":"set_message_api_content","session.api_content":"set_latest_user_api_content","session.row_role":"message_role"}
        if operation in raw_dispatch:
            try:
                value=getattr(self,raw_dispatch[operation])(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,**payload)
            except TypeError as exc:
                raise AuthorityRefusal("invalid_params") from exc
            return {"value":value}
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

    def _session_receipt(self, *, epoch, execution_id, session_id, generation, sequence, operation, payload, sql, args=(), result_key="value", changed=True):
        def apply(connection, _payload):
            result = sql(connection, *args)
            if hasattr(result, "rowcount"):
                result = None
            return {result_key: result}, changed
        return self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id,
                             generation=generation, sequence=sequence, operation=operation,
                             payload=payload, apply=apply)[result_key]

    def set_session_title(self, *, epoch, execution_id, session_id, generation, sequence, title, source):
        from persistence.workers.sessions import WorkerTitleResult
        source = getattr(source, "value", source)
        if source not in {"user", "derived", "llm"} or (title is not None and not isinstance(title, str)):
            raise AuthorityRefusal("invalid_params")
        def apply(connection, payload):
            try:
                from persistence.conversation.sessions import sanitize_title
                title_value=sanitize_title(payload["title"])
                row=connection.execute("SELECT title,title_source,hidden FROM sessions WHERE id=%s FOR UPDATE",(str(session_id),)).fetchone()
                value=False
                if row and not ((row["title"] or "")=="Bot Chat" and row["hidden"] and title_value!="Bot Chat"):
                    rank={None:-1,"derived":0,"llm":1,"user":2}
                    if payload["source"]=="user" or row["title"] is None or rank.get(row["title_source"],-1)<rank[payload["source"]]:
                        if title_value:
                            conflict=connection.execute("SELECT id,parent_session_id,end_reason FROM sessions WHERE title=%s AND id<>%s",(title_value,str(session_id))).fetchone()
                            if conflict:
                                if conflict["end_reason"]=="compression" and connection.execute("SELECT 1 FROM sessions WHERE id=%s AND parent_session_id=%s",(str(session_id),conflict["id"])).fetchone():
                                    connection.execute("UPDATE sessions SET title=NULL,title_source=NULL WHERE id=%s",(conflict["id"],))
                                else: raise ValueError("Title unavailable")
                        value=connection.execute("UPDATE sessions SET title=%s,title_source=%s WHERE id=%s AND title IS NOT DISTINCT FROM %s AND title_source IS NOT DISTINCT FROM %s",(title_value,payload["source"] if title_value else None,str(session_id),row["title"],row["title_source"])).rowcount>0
                result = {"value": bool(value)}
            except ValueError:
                result = {"value": False, "error": "Title unavailable or invalid", "title_candidate": payload["title"]}
            return result, True
        result = self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
            sequence=sequence, operation="session.title", payload={"title": title, "source": source}, apply=apply)
        return WorkerTitleResult(value=bool(result["value"]), error=result.get("error"), title_candidate=result.get("title_candidate"))

    def set_session_title_source(self, *, epoch, execution_id, session_id, generation, sequence, source):
        source = getattr(source, "value", source)
        if source not in {"user", "derived", "llm"}: raise AuthorityRefusal("invalid_params")
        return bool(self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="session.title_source",payload={"source":source},sql=lambda c: c.execute("UPDATE sessions SET title_source=%s WHERE id=%s AND title IS NOT NULL",(source,str(session_id))).rowcount>0))

    def set_session_billing_route(self, *, epoch, execution_id, session_id, generation, sequence, route):
        if any(value is not None and not isinstance(value,str) for value in (route.provider,route.base_url,route.billing_mode)): raise AuthorityRefusal("invalid_params")
        payload={"provider":route.provider,"base_url":route.base_url,"billing_mode":route.billing_mode}
        return self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="session.billing_route",payload=payload,sql=lambda c: c.execute("UPDATE sessions SET billing_provider=%s,billing_base_url=%s,billing_mode=COALESCE(%s,billing_mode) WHERE id=%s",(route.provider,route.base_url,route.billing_mode,str(session_id))))

    def touch_session_activity(self, *, epoch, execution_id, session_id, generation, sequence, activity):
        import math, time
        from session_rules.activity import bound_activity_description, normalize_activity_provenance
        when=activity.ts
        if (activity.description is not None and not isinstance(activity.description,str)) or (activity.provenance is not None and not isinstance(activity.provenance,str)) or (when is not None and (type(when) not in (float,int) or not math.isfinite(when))): raise AuthorityRefusal("invalid_params")
        when=time.time() if when is None else float(when)
        provenance=normalize_activity_provenance(activity.provenance).value
        desc=bound_activity_description(activity.description)
        self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="session.activity",payload={"ts":activity.ts,"description":activity.description,"provenance":activity.provenance},
            sql=lambda c:c.execute("UPDATE sessions SET last_activity_at=%s,last_activity_description=%s,last_activity_provenance=%s WHERE id=%s AND (last_activity_at IS NULL OR last_activity_at<%s)",(when,desc,provenance,str(session_id),when)))

    def clear_session_activity(self, *, epoch, execution_id, session_id, generation, sequence):
        from session_rules.activity import ActivityProvenance
        self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="session.activity_clear",payload={},sql=lambda c:c.execute("UPDATE sessions SET last_activity_description='',last_activity_provenance=%s WHERE id=%s",(ActivityProvenance.UNKNOWN.value,str(session_id))))

    def set_latest_user_api_content(self, *, epoch, execution_id, session_id, generation, sequence, content, api_content):
        return self.set_message_api_content(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,row_id=None,content=content,api_content=api_content)

    def set_message_api_content(self, *, epoch, execution_id, session_id, generation, sequence, row_id, content, api_content):
        import json
        encoded=json.dumps(content,separators=(",",":"),ensure_ascii=False,sort_keys=True)
        if not isinstance(api_content,str): raise AuthorityRefusal("invalid_params")
        if row_id is not None and (type(row_id) is not int or row_id<=0): raise AuthorityRefusal("invalid_params")
        target="id=%s" if row_id is not None else "id=(SELECT id FROM messages WHERE session_id=%s AND role='user' AND active ORDER BY id DESC LIMIT 1)"
        params=(api_content,str(session_id),encoded) if row_id is None else (api_content,row_id,str(session_id),encoded)
        predicate="session_id=%s AND content_json=%s" if row_id is None else "session_id=%s AND active AND role='user' AND content_json=%s"
        sql=f"UPDATE messages SET api_content=%s WHERE {target} AND {predicate}"
        if row_id is None: sql="UPDATE messages SET api_content=%s WHERE id=(SELECT id FROM messages WHERE session_id=%s AND role='user' AND active ORDER BY id DESC LIMIT 1) AND content_json=%s"; params=(api_content,str(session_id),encoded)
        else: sql="UPDATE messages SET api_content=%s WHERE id=%s AND session_id=%s AND active AND role='user' AND content_json=%s"
        return int(self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="session.api_content" if row_id is None else "session.message_api_content",payload={"content":content,"api_content":api_content} if row_id is None else {"row_id":row_id,"content":content,"api_content":api_content},
            sql=lambda c:c.execute(sql,params).rowcount))

    def message_role(self, *, epoch, execution_id, session_id, generation, sequence, row_id):
        if type(row_id) is not int: raise AuthorityRefusal("invalid_params")
        def query(c):
            row=c.execute("SELECT role FROM messages WHERE id=%s AND session_id=%s AND active",(row_id,str(session_id))).fetchone()
            return row["role"] if row else None
        return self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="session.row_role",payload={"row_id":row_id},sql=query,changed=False)

    def next_session_title(self, *, epoch, execution_id, session_id, generation, sequence, base_title):
        import re
        def query(c):
            if not isinstance(base_title,str): raise AuthorityRefusal("invalid_params")
            row=c.execute("SELECT title FROM sessions WHERE id=%s",(str(session_id),)).fetchone()
            if row is None or (base_title!=row["title"] and not c.execute("SELECT 1 FROM worker_receipts r JOIN worker_executions w USING(execution_id) WHERE w.session_id=%s AND w.status='running' AND r.result_json::jsonb->>'title_candidate'=%s LIMIT 1",(str(session_id),base_title)).fetchone()): raise AuthorityRefusal("permission_denied")
            m=re.match(r"^(.*) #(\d+)$",base_title); base=m.group(1) if m else base_title
            rows=c.execute("SELECT title FROM sessions WHERE lower(title)=lower(%s) OR lower(title) LIKE lower(%s)",(base,base+" #%")).fetchall()
            nums=[int(q.group(1)) for r in rows if r["title"] and (q:=re.match(re.escape(base)+r" #(\d+)$",r["title"],re.I))]
            return base if not rows else f"{base} #{max([1,*nums])+1}"
        return self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.next_title",payload={"base_title":base_title},sql=query,changed=False)

    def set_user_message_content(self, *, epoch, execution_id, session_id, generation, sequence, row_id, content, display_metadata=None):
        import json
        if type(row_id) is not int or row_id<=0: raise AuthorityRefusal("invalid_params")
        encoded=json.dumps(content,separators=(",",":"),ensure_ascii=False,sort_keys=True)
        if display_metadata is None:
            sql="UPDATE messages SET content_json=%s WHERE id=%s AND session_id=%s AND role='user' AND active"
            params=(encoded,row_id,str(session_id))
        else:
            def write_metadata(c):
                from persistence.core.errors import AuthorityRefusal
                row=c.execute("SELECT display_metadata_json FROM messages WHERE id=%s AND session_id=%s AND role='user' AND active FOR UPDATE",(row_id,str(session_id))).fetchone()
                if row is None: return 0
                merged=json.loads(row["display_metadata_json"]) if row["display_metadata_json"] else {}
                for key,value in display_metadata.items():
                    if value is None: merged.pop(key,None)
                    else: merged[key]=value
                c.execute("UPDATE messages SET content_json=%s,api_content=NULL,display_metadata_json=%s WHERE id=%s",(encoded,json.dumps(merged,separators=(",",":"),ensure_ascii=False),row_id))
                return 1
            return int(self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.user_content",payload={"row_id":row_id,"content":content,"display_metadata":dict(display_metadata)},sql=write_metadata))
        return int(self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.user_content",payload={"row_id":row_id,"content":content,**({"display_metadata":dict(display_metadata)} if display_metadata is not None else {})},sql=lambda c:c.execute(sql,params).rowcount))

    def end_session(self, *, epoch, execution_id, session_id, generation, sequence, end_reason):
        if not isinstance(end_reason,str) or not end_reason: raise AuthorityRefusal("invalid_params")
        self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.end",payload={"end_reason":end_reason},sql=lambda c:c.execute("UPDATE sessions SET ended_at=extract(epoch from now()),end_reason=%s WHERE id=%s AND ended_at IS NULL",(end_reason,str(session_id))))

    def session_lifecycle(self, *, epoch, execution_id, session_id, generation, sequence):
        def query(c):
            from persistence.sqlite.conversation._store.sessions import classify_session_status
            row=c.execute("SELECT role,tool_calls_json,finish_reason FROM messages WHERE session_id=%s ORDER BY id DESC LIMIT 1",(str(session_id),)).fetchone()
            return classify_session_status(role=row["role"],has_tool_calls=bool(row["tool_calls_json"]),finish_reason=row["finish_reason"]) if row else "empty"
        from persistence.conversation.sessions import SessionLifecycleStatus
        return SessionLifecycleStatus(self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.lifecycle",payload={},sql=query,changed=False))

    def patch_session_sidecars(self, *, epoch, execution_id, session_id, generation, sequence, patch):
        import json
        if not isinstance(patch,dict): raise AuthorityRefusal("invalid_params")
        from persistence.workers.vocabulary import SIDECAR_KEYS
        if set(patch)-SIDECAR_KEYS: raise AuthorityRefusal("invalid_params")
        def merge(c):
            row=c.execute("SELECT model_config FROM sessions WHERE id=%s FOR UPDATE",(str(session_id),)).fetchone()
            if row is None: raise AuthorityRefusal("not_found")
            value=row["model_config"] or {}
            value=json.loads(value) if isinstance(value,str) else dict(value)
            for key,item in patch.items():
                if item is None: value.pop(key,None)
                else: value[key]=item
            return c.execute("UPDATE sessions SET model_config=%s::jsonb WHERE id=%s",(json.dumps(value,separators=(",",":"),ensure_ascii=False),str(session_id)))
        self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.sidecars",payload={"patch":patch},sql=merge)

    def set_session_tool_pin(self, *, epoch, execution_id, session_id, generation, sequence, tool_pin):
        import json
        if tool_pin is not None:
            if not isinstance(tool_pin,(list,dict)) or (isinstance(tool_pin,list) and not all(isinstance(n,str) and 0<len(n)<=256 for n in tool_pin)):
                raise AuthorityRefusal("invalid_params")
            if isinstance(tool_pin,dict) and (not {"version","tools"}<=set(tool_pin)<={"version","tools","delegation_backend"} or not isinstance(tool_pin["version"],str) or not isinstance(tool_pin["tools"],list) or not isinstance(tool_pin.get("delegation_backend",""),str) or len(tool_pin.get("delegation_backend",""))>64): raise AuthorityRefusal("invalid_params")
        value=None if tool_pin is None else json.dumps(tool_pin,separators=(",",":"),ensure_ascii=False)
        if value is not None and len(value.encode("utf-8",errors="surrogatepass"))>4*1024*1024: raise AuthorityRefusal("invalid_params")
        self._session_receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.tools",payload={"tool_names":tool_pin},sql=lambda c:c.execute("UPDATE sessions SET tool_names=%s::jsonb WHERE id=%s",(value,str(session_id))))

    def create_session(self, *, epoch, execution_id, session_id, generation, sequence, **fields):
        allowed={"source","model","model_config","system_prompt","user_id","session_key","chat_id","chat_type","thread_id","parent_session_id","cwd","profile_name","git_repo_root","origin_json","display_name"}
        if set(fields)-allowed or "source" not in fields: raise AuthorityRefusal("invalid_params")
        config=fields.get("model_config")
        if config is not None and (not isinstance(config,dict) or set(config)-{"max_iterations","max_tokens","reasoning_config","yolo_mode"}): raise AuthorityRefusal("invalid_params")
        for key,value in fields.items():
            if key!="model_config" and value is not None and not isinstance(value,str): raise AuthorityRefusal("invalid_params")
        def apply(c,payload):
            row=c.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired FOR UPDATE",(str(session_id),)).fetchone()
            if row is None: raise AuthorityRefusal("not_found")
            if payload["source"]!=row["source"]: raise AuthorityRefusal("permission_denied")
            for key in ("user_id","session_key","chat_id","chat_type","thread_id","parent_session_id","cwd","profile_name","origin_json"):
                val=payload.get(key)
                if val is not None and val != row[key]: raise AuthorityRefusal("permission_denied")
            assigns=[]; values=[]
            for key in ("model","system_prompt","profile_name","cwd","origin_json"):
                if payload.get(key) is not None and row[key] is None: assigns.append(f"{key}=%s"); values.append(payload[key])
            merged=row["model_config"] or {}; merged=json.loads(merged) if isinstance(merged,str) else dict(merged)
            merged.update(config or {})
            if assigns: c.execute("UPDATE sessions SET "+", ".join(assigns)+" WHERE id=%s",(*values,str(session_id)))
            if config: c.execute("UPDATE sessions SET model_config=%s::jsonb WHERE id=%s",(json.dumps(merged,separators=(",",":")),str(session_id)))
            return {"value":str(session_id)},True
        return SessionId(self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="session.create",payload=fields,apply=apply)["value"])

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
            if set(payload) != {"target"} or not isinstance(payload["target"],str) or not payload["target"] or len(payload["target"])>1024:
                raise AuthorityRefusal("invalid_params")
            target = str(payload["target"])
            if target not in self._readable_ids(connection, session_id):
                raise AuthorityRefusal("permission_denied")
            row = connection.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired", (target,)).fetchone()
            if row is None:
                raise AuthorityRefusal("not_found")
            result=dict(row)
            for key in ("model_config","tool_names"):
                if result.get(key) is not None and not isinstance(result[key],str): result[key]=json.dumps(result[key],separators=(",",":"),ensure_ascii=False)
            return {"session": result}, False

        return self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id, generation=generation,
                             sequence=sequence, operation="compression.context", payload={"target": target_session_id},
                             apply=apply)["session"]

    def compression_lineage_view(self, *, epoch, execution_id, session_id, generation, sequence, target_session_id):
        from persistence.workers.compression_reads import WorkerLineageView
        def apply(c,p):
            if set(p)!={"target"} or not isinstance(p["target"],str) or not p["target"] or len(p["target"])>1024: raise AuthorityRefusal("invalid_params")
            target=p["target"]
            if target not in self._readable_ids(c,session_id): raise AuthorityRefusal("permission_denied")
            row=c.execute("SELECT source FROM sessions WHERE id=%s AND NOT retired",(target,)).fetchone()
            if row is None: raise AuthorityRefusal("not_found")
            lineage=tuple(map(str,self._store.lineage.lineage(target)))
            readable=tuple(map(str,sorted(self._readable_ids(c,session_id))))
            return {"value":{"readable_ids":readable,"lineage":lineage,"root":str(self._store.lineage.conversation_root(target)),
                "tip":str(self._store.lineage.tip(target)),"resume":str(self._store.lineage.resolve_resume_target(target)),
                "identity":[self._store.lineage.is_fork_child(target),row["source"].strip()],"tool_root":str(self._store.lineage.tool_rotation_root(target))}},False
        result=self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
                             operation="compression.lineage",payload={"target":str(target_session_id)},apply=apply)["value"]
        return WorkerLineageView(readable_ids=tuple(map(SessionId,result["readable_ids"])),lineage=tuple(map(SessionId,result["lineage"])),
            root=SessionId(result["root"]),tip=SessionId(result["tip"]),resume=SessionId(result["resume"]),
            identity=(bool(result["identity"][0]),result["identity"][1]),tool_root=SessionId(result["tool_root"]))

    def compression_history(self, *, epoch, execution_id, session_id, generation, sequence, target_session_id,
                            include_ancestors, include_inactive, repair_alternation, include_row_ids, include_compacted):
        from persistence.conversation.messages import ConversationRequest,TranscriptView
        flags={"include_ancestors":include_ancestors,"include_inactive":include_inactive,"repair_alternation":repair_alternation,"include_row_ids":include_row_ids,"include_compacted":include_compacted}
        def apply(c,p):
            if set(p)!={"target",*flags} or not isinstance(p["target"],str) or not p["target"] or len(p["target"])>1024 or any(type(p[k]) is not bool for k in flags): raise AuthorityRefusal("invalid_params")
            target=p["target"]
            if target not in self._readable_ids(c,session_id): raise AuthorityRefusal("permission_denied")
            view=TranscriptView.ALL if p["include_inactive"] else TranscriptView.DISPLAY if p["include_compacted"] else TranscriptView.ACTIVE
            request=ConversationRequest(view=view,include_lineage=p["include_ancestors"],repair_alternation=p["repair_alternation"],include_row_ids=p["include_row_ids"])
            messages=[m.as_openai_message() for m in self._store.messages.read_conversation(target,request)]
            return {"messages":messages},False
        result=self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="compression.history",payload={"target":str(target_session_id),**flags},apply=apply)
        return tuple(result["messages"])

    @staticmethod
    def _readable_ids(connection, session_id):
        rows=connection.execute("SELECT id,parent_session_id,end_reason FROM sessions WHERE NOT retired").fetchall()
        by={r["id"]:r for r in rows}; sid=str(session_id)
        if sid not in by: return {sid}
        ids=set(); cur=sid
        while cur in by:
            ids.add(cur); parent=by[cur]["parent_session_id"]
            if not parent: break
            cur=parent
        frontier=[sid]
        while frontier:
            cur=frontier.pop()
            if by.get(cur,{}).get("end_reason")=="compression":
                for row in rows:
                    if row["parent_session_id"]==cur and row["id"] not in ids: ids.add(row["id"]); frontier.append(row["id"])
            parent=by.get(cur,{}).get("parent_session_id")
            if parent in by and by[parent]["end_reason"]=="compression" and parent not in ids: ids.add(parent); frontier.append(parent)
        return ids

    def compact_transcript(self, *, epoch, execution_id, session_id, generation, sequence, compaction):
        from persistence.workers.compaction import WorkerArchiveResult
        from persistence.workers.vocabulary import SIDECAR_KEYS, ROW_ANNOTATION_KEYS
        from persistence.workers.sessions import RowAnnotation
        payload=compaction.payload()
        def apply(c,p):
            required={"messages","model_config_patch","watermark","lock_holder","tail_count","carried_messages","covered_ids","unresolved_held","held_for_cas"}
            if set(p)!=required or not isinstance(p["messages"],list): raise AuthorityRefusal("invalid_params")
            if p["model_config_patch"] is not None and (not isinstance(p["model_config_patch"],dict) or set(p["model_config_patch"])-SIDECAR_KEYS): raise AuthorityRefusal("invalid_params")
            if p["watermark"] is not None and (type(p["watermark"]) is not int or p["watermark"]<0): raise AuthorityRefusal("invalid_params")
            if type(p["tail_count"]) is not int or p["tail_count"]<0: raise AuthorityRefusal("invalid_params")
            for name in ("carried_messages","unresolved_held","held_for_cas"):
                if p[name] is not None and (not isinstance(p[name],list) or any(not isinstance(m,dict) for m in p[name])): raise AuthorityRefusal("invalid_params")
            if p["covered_ids"] is not None and (not isinstance(p["covered_ids"],list) or any(type(i) is not int or i<=0 for i in p["covered_ids"])): raise AuthorityRefusal("invalid_params")
            holder=p["lock_holder"]
            if holder is not None and (not isinstance(holder,str) or not holder): raise AuthorityRefusal("invalid_params")
            for message in p["messages"]:
                if not isinstance(message,dict) or set(message)-WORKER_MESSAGE_FIELDS or message.get("role") not in {"user","assistant","system","tool"}: raise AuthorityRefusal("invalid_params")
                row_id=message.get("_row_id")
                if row_id is not None and (type(row_id) is not int or not c.execute("SELECT 1 FROM messages WHERE session_id=%s AND id=%s",(str(session_id),row_id)).fetchone()): raise AuthorityRefusal("permission_denied")
            result=self._store.messages.compact(str(session_id),p["messages"],watermark=p["watermark"],carried_tail_count=p["tail_count"],lock_holder=holder,model_config_patch=p["model_config_patch"],carried=p["carried_messages"] or (),coverage=p["covered_ids"],held_for_cas=p["held_for_cas"] or (),_connection=c)
            annotations=[]
            for stamp in result.rows:
                item={key:None for key in ROW_ANNOTATION_KEYS}
                item.update(_row_id=stamp.id,timestamp=stamp.timestamp,_db_row_snapshot=stamp.db_row_snapshot,message_uid=stamp.message_uid)
                annotations.append(item)
            return {"value":result.active_count,"annotations":annotations},True
        result=self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.archive",payload=payload,apply=apply)
        return WorkerArchiveResult(value=int(result["value"]),annotations=tuple(RowAnnotation.from_wire(a) for a in result["annotations"]))

    def append_compression_transcript(self, *, epoch, execution_id, session_id, generation, sequence,
                                      messages, compression_lock_holder, turn_lease_holder,
                                      turn_lease_ttl_seconds):
        from persistence.workers.sessions import WorkerAppendResult, RowAnnotation
        payload={"messages":[dict(m) for m in messages],"compression_lock_holder":compression_lock_holder,
                 "turn_lease_holder":turn_lease_holder,"turn_lease_ttl_seconds":turn_lease_ttl_seconds}
        def apply(c,p):
            import math,time
            if set(p)!={"messages","compression_lock_holder","turn_lease_holder","turn_lease_ttl_seconds"} or not isinstance(p["messages"],list) or len(p["messages"])>TRANSCRIPT_BATCH_MAX: raise AuthorityRefusal("invalid_params")
            for key in ("compression_lock_holder","turn_lease_holder"):
                if p[key] is not None and (not isinstance(p[key],str) or not p[key] or len(p[key])>1024): raise AuthorityRefusal("invalid_params")
            ttl=p["turn_lease_ttl_seconds"]
            if type(ttl) not in (int,float) or not math.isfinite(ttl) or not 0.1<=ttl<=3600: raise AuthorityRefusal("invalid_params")
            for m in p["messages"]:
                if not isinstance(m,dict) or set(m)-HANDOFF_MESSAGE_FIELDS or m.get("role") not in {"user","assistant","system","tool"}: raise AuthorityRefusal("invalid_params")
            turn_key=self._store.coordination._turn_key(c,session_id)
            turn=c.execute("SELECT holder,expires_at FROM session_turn_leases WHERE session_id=%s FOR UPDATE",(turn_key,)).fetchone()
            if turn and (turn["expires_at"]<=time.time() or turn["holder"]!=p["turn_lease_holder"]):
                from persistence.core.errors import TurnLeaseLost
                raise TurnLeaseLost(str(session_id))
            from persistence.conversation.messages import NewMessage
            annotations=[]
            for m in p["messages"]:
                values={k:v for k,v in m.items() if k in NewMessage.__dataclass_fields__}
                row=self._store.messages._append(c,str(session_id),NewMessage(**values))
                annotations.append({"_row_id":row["id"],"timestamp":m.get("timestamp"),"message_uid":row["message_uid"],"_db_row_snapshot":None,"_canonical_row":None,"_tool_call_uids":None,"_tool_call_uid":None})
            return {"count":len(annotations),"annotations":annotations},bool(annotations)
        result=self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.append",payload=payload,apply=apply)
        return WorkerAppendResult(count=result["count"],annotations=tuple(RowAnnotation.from_wire(a) for a in result["annotations"]))

    def publish_compression_child(self, *, epoch, execution_id, session_id, generation, sequence, publication):
        from persistence.workers.compaction import WorkerPublishResult
        from persistence.workers.sessions import RowAnnotation
        payload=publication.payload()
        def apply(c,p):
            required={"child_session_id","source","messages","model","model_config","system_prompt","cwd","profile_name","compression_lock_holder","require_compression_lease","require_lease_refresh","lease_ttl_seconds","watermark","watermark_ceiling"}
            if set(p)!=required or not isinstance(p["messages"],list) or p["require_compression_lease"] is not True or type(p["require_lease_refresh"]) is not bool:
                raise AuthorityRefusal("invalid_params")
            if type(p["lease_ttl_seconds"]) not in (int,float) or not __import__("math").isfinite(p["lease_ttl_seconds"]) or not 0.1<=p["lease_ttl_seconds"]<=3600:
                raise AuthorityRefusal("invalid_params")
            for name in ("watermark","watermark_ceiling"):
                if p[name] is not None and (type(p[name]) is not int or p[name]<0): raise AuthorityRefusal("invalid_params")
            for m in p["messages"]:
                if not isinstance(m,dict) or set(m)-HANDOFF_MESSAGE_FIELDS or m.get("role") not in {"user","assistant","system","tool"}: raise AuthorityRefusal("invalid_params")
            parent=c.execute("SELECT * FROM sessions WHERE id=%s AND NOT retired FOR UPDATE",(str(session_id),)).fetchone()
            if parent is None: raise AuthorityRefusal("not_found")
            if parent["ended_at"] is not None and parent["end_reason"]!="compression":
                from persistence.core.errors import CompressionPublishRefused
                raise CompressionPublishRefused(str(session_id))
            for key in ("source","cwd","profile_name"):
                if p[key] is not None and p[key]!=parent[key]: raise AuthorityRefusal("permission_denied")
            if p["model"] is not None and not isinstance(p["model"],str): raise AuthorityRefusal("invalid_params")
            if p["system_prompt"] is not None and not isinstance(p["system_prompt"],str): raise AuthorityRefusal("invalid_params")
            if p["model_config"] is not None and not isinstance(p["model_config"],dict): raise AuthorityRefusal("invalid_params")
            config=p["model_config"] or {}
            old_config=parent["model_config"] or {}; old_config=json.loads(old_config) if isinstance(old_config,str) else dict(old_config)
            for marker in ("_branched_from","_delegate_from","_reset_from"):
                if marker in config and config[marker]!=old_config.get(marker): raise AuthorityRefusal("permission_denied")
                if marker in old_config: config[marker]=old_config[marker]
            inherited_marker={"branch":"_branched_from","reset":"_reset_from","delegate":"_delegate_from"}.get(parent["lineage_kind"])
            if inherited_marker and inherited_marker not in config:
                config[inherited_marker]=old_config.get(inherited_marker) or parent["parent_session_id"] or str(session_id)
            child=str(p["child_session_id"])
            if c.execute("SELECT 1 FROM sessions WHERE id=%s",(child,)).fetchone(): raise AuthorityRefusal("permission_denied")
            lock=c.execute("SELECT holder,expires_at FROM compression_locks WHERE session_id=%s FOR UPDATE",(str(session_id),)).fetchone()
            now=__import__("time").time()
            if lock is None or lock["holder"]!=p["compression_lock_holder"] or lock["expires_at"]<=now:
                from persistence.core.errors import CompressionBusy
                raise CompressionBusy(str(session_id))
            if p["require_lease_refresh"]:
                c.execute("UPDATE compression_locks SET expires_at=%s WHERE session_id=%s AND holder=%s",(now+p["lease_ttl_seconds"],str(session_id),p["compression_lock_holder"]))
            worker=c.execute("SELECT * FROM worker_executions WHERE execution_id=%s AND session_id=%s AND status IN ('registered','running') FOR UPDATE",(str(execution_id),str(session_id))).fetchone()
            if worker is None: raise AuthorityRefusal("stale_generation")
            c.execute("INSERT INTO sessions(id,source,profile_name,created_source,user_id,session_key,chat_id,chat_type,model,cwd,origin_json,system_prompt,tool_names,thread_id,git_repo_root,display_name,started_at,parent_session_id,lineage_kind,model_config,runtime_generation) "
                "VALUES(%s,%s,%s,%s,%s,%s,%s,%s,COALESCE(%s,%s),%s,%s,COALESCE(%s,%s),%s,%s,%s,%s,extract(epoch from now()),%s,%s,%s::jsonb,%s)",
                (child,parent["source"],parent["profile_name"],parent["created_source"],parent["user_id"],parent["session_key"],parent["chat_id"],parent["chat_type"],p["model"],parent["model"],parent["cwd"],parent["origin_json"],p["system_prompt"],parent["system_prompt"],json.dumps(parent["tool_names"],separators=(",",":")) if parent["tool_names"] is not None else None,parent["thread_id"],parent["git_repo_root"],parent["display_name"],str(session_id),parent["lineage_kind"],json.dumps(config,separators=(",",":")),worker["generation"]))
            mark=p["watermark"]
            tail=[]
            if mark is not None:
                where="session_id=%s AND active AND id>%s"; args=[str(session_id),mark]
                if p["watermark_ceiling"] is not None: where+=" AND id<=%s"; args.append(p["watermark_ceiling"])
                tail=c.execute("SELECT * FROM messages WHERE "+where+" ORDER BY id",tuple(args)).fetchall()
            annotations=[]
            from persistence.conversation.messages import NewMessage
            for message in p["messages"]:
                values={k:v for k,v in message.items() if k in NewMessage.__dataclass_fields__}
                row=self._store.messages._append(c,child,NewMessage(**values))
                annotations.append({"_row_id":row["id"],"timestamp":message.get("timestamp"),"_db_row_snapshot":None,"_canonical_row":None,"message_uid":row["message_uid"],"_tool_call_uids":None,"_tool_call_uid":None})
            for old in tail:
                c.execute("INSERT INTO messages(session_id,role,content_json,timestamp,tool_calls_json,tool_name,tool_call_id,display_kind,display_metadata_json,api_content,message_uid,absorbed_message_uids,db_row_snapshot,compressed_summary,active,compacted,finish_reason) VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,true,false,%s)",(child,*(old[k] for k in ("role","content_json","timestamp","tool_calls_json","tool_name","tool_call_id","display_kind","display_metadata_json","api_content","message_uid","absorbed_message_uids","db_row_snapshot","compressed_summary","finish_reason"))))
            c.execute("UPDATE sessions SET ended_at=%s,end_reason='compression' WHERE id=%s",(now,str(session_id)))
            c.execute("UPDATE worker_executions SET session_id=%s WHERE execution_id=%s",(child,str(execution_id)))
            c.execute("UPDATE session_admissions SET lineage_json=(lineage_json::jsonb || to_jsonb(%s::text))::text WHERE jsonb_typeof(lineage_json::jsonb)='array' AND lineage_json::jsonb ->> -1=%s AND status IN ('started','unknown')",(child,str(session_id)))
            from session_rules.automation import GoalState, HeartbeatState, LoopState
            for family,state_type in (("goal",GoalState),("heartbeat",HeartbeatState),("loop",LoopState)):
                old_key,new_key=f"{family}:{session_id}",f"{family}:{child}"
                saved=c.execute("SELECT value FROM state_meta WHERE key=%s FOR UPDATE",(old_key,)).fetchone()
                if saved is None: continue
                state=state_type.from_json(saved["value"])
                if state.status=="cleared": continue
                prior=c.execute("SELECT value FROM state_meta WHERE key=%s",(new_key,)).fetchone()
                if prior is not None and (family!="heartbeat" or state_type.from_json(prior["value"]).status!="cleared"): continue
                c.execute("INSERT INTO state_meta(key,value) VALUES(%s,%s) ON CONFLICT(key) DO UPDATE SET value=EXCLUDED.value",(new_key,state.to_json()))
                state.status="cleared"; c.execute("UPDATE state_meta SET value=%s WHERE key=%s",(state.to_json(),old_key))
            # Local Gateway bindings are authoritative in state_meta; advance their target atomically.
            rows=c.execute("SELECT key,value FROM state_meta WHERE key LIKE 'gateway.local_policy.v1:%' FOR UPDATE").fetchall()
            for saved in rows:
                try: receipt=json.loads(saved["value"])
                except (TypeError,ValueError): continue
                lineage=receipt.get("lineage",[receipt.get("session_id")])
                if not isinstance(lineage,list) or not lineage or lineage[-1]!=str(session_id): continue
                route_row=c.execute("SELECT entry_json FROM gateway_routing WHERE scope='' AND session_key=%s FOR UPDATE",(receipt.get("route"),)).fetchone()
                if route_row is not None:
                    routed=route_row["entry_json"]
                    routed=json.loads(routed) if isinstance(routed,str) else routed
                    if not isinstance(routed,dict) or routed.get("session_id")!=str(session_id): raise AuthorityRefusal("admission_conflict")
                lineage.append(child); receipt["lineage"]=lineage
                if isinstance(receipt.get("entry"),dict): receipt["entry"]["session_id"]=child
                c.execute("UPDATE state_meta SET value=%s WHERE key=%s",(json.dumps(receipt,separators=(",",":"),ensure_ascii=False),saved["key"]))
                c.execute("UPDATE gateway_routing SET entry_json=%s,updated_at=%s WHERE scope='' AND session_key=%s",(json.dumps(receipt["entry"],separators=(",",":"),ensure_ascii=False),now,receipt["route"]))
            return {"worker_assignment":{"parent":str(session_id),"session_id":child},"annotations":annotations},True
        result=self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.publish",payload=payload,apply=apply)
        return WorkerPublishResult(parent=SessionId(result["worker_assignment"]["parent"]),session_id=SessionId(result["worker_assignment"]["session_id"]),annotations=tuple(RowAnnotation.from_wire(a) for a in result["annotations"]))

    def _compression_state(self, *, epoch, execution_id, session_id, generation, sequence,
                           operation, payload, apply):
        return self._receipt(epoch=epoch, execution_id=execution_id, session_id=session_id,
                             generation=generation, sequence=sequence, operation=operation,
                             payload=payload, apply=apply)

    def compression_lock_holder(self, *, epoch, execution_id, session_id, generation, sequence):
        import time
        def apply(c, p):
            if p: raise AuthorityRefusal("invalid_params")
            row=c.execute("SELECT holder FROM compression_locks WHERE session_id=%s AND expires_at>%s",
                          (str(session_id),time.time())).fetchone()
            return {"value":row["holder"] if row else None},False
        return self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,
            sequence=sequence,operation="compression.lock.holder",payload={},apply=apply)["value"]

    def _turn_lease(self, *, epoch, execution_id, session_id, generation, sequence, lease, renew=False):
        import math,time
        holder=getattr(lease,"holder",None); ttl=getattr(lease,"ttl_seconds",None)
        if not isinstance(holder,str) or not holder or len(holder)>1024 or type(ttl) not in (int,float) or not math.isfinite(ttl) or not 0.1<=ttl<=3600:
            raise AuthorityRefusal("invalid_params")
        operation="turn.renew" if renew else "turn.acquire"
        def apply(c,p):
            if set(p)!={"holder","ttl_seconds"}: raise AuthorityRefusal("invalid_params")
            from process_identity import holder_process_is_dead
            now=time.time(); key=self._store.coordination._turn_key(c,session_id)
            if renew:
                row=c.execute("UPDATE session_turn_leases SET expires_at=%s WHERE session_id=%s AND holder=%s RETURNING session_id",(now+ttl,key,holder)).fetchone()
                return {"value":row is not None},row is not None
            row=c.execute("SELECT holder,expires_at FROM session_turn_leases WHERE session_id=%s FOR UPDATE",(key,)).fetchone()
            if row is None:
                c.execute("INSERT INTO session_turn_leases(session_id,holder,expires_at) VALUES(%s,%s,%s)",(key,holder,now+ttl)); value=True
            elif row["holder"]==holder:
                value=True
            elif row["expires_at"]<=now or holder_process_is_dead(row["holder"]):
                c.execute("UPDATE session_turn_leases SET holder=%s,expires_at=%s WHERE session_id=%s",(holder,now+ttl,key)); value=True
            else: value=False
            return {"value":value},value
        return self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation=operation,payload={"holder":holder,"ttl_seconds":ttl},apply=apply)["value"]

    def acquire_turn_lease(self, **kwargs): return self._turn_lease(**kwargs)
    def renew_turn_lease(self, **kwargs): return self._turn_lease(**kwargs,renew=True)

    def cleanup_turn_lease(self, *, epoch, execution_id, session_id, generation, sequence, target_session_id, holder):
        target=str(target_session_id)
        if not target or len(target)>1024 or not isinstance(holder,str) or not holder or len(holder)>1024: raise AuthorityRefusal("invalid_params")
        def apply(c,p):
            if set(p)!={"target","holder"}: raise AuthorityRefusal("invalid_params")
            target=p["target"]
            if target not in self._readable_ids(c,session_id): raise AuthorityRefusal("permission_denied")
            if self._store.coordination._turn_key(c,session_id)!=self._store.coordination._turn_key(c,target): raise AuthorityRefusal("permission_denied")
            c.execute("DELETE FROM session_turn_leases WHERE session_id=%s AND holder=%s",(self._store.coordination._turn_key(c,target),p["holder"]))
            return {"released":True},True
        self._receipt(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,
            operation="turn.cleanup",payload={"target":target,"holder":holder},apply=apply)

    def _compression_lock(self, *, epoch, execution_id, session_id, generation, sequence, lease, renew=False):
        import time
        from process_identity import holder_process_is_dead
        holder=getattr(lease,"holder",None); ttl=getattr(lease,"ttl_seconds",None)
        if not isinstance(holder,str) or not holder or type(ttl) not in (int,float) or not 0.1<=ttl<=3600:
            raise AuthorityRefusal("invalid_params")
        operation="compression.lock.renew" if renew else "compression.lock.acquire"
        def apply(c,p):
            if set(p)!={"holder","ttl_seconds"}: raise AuthorityRefusal("invalid_params")
            now=time.time()
            if renew:
                row=c.execute("UPDATE compression_locks SET expires_at=%s WHERE session_id=%s AND holder=%s RETURNING holder",
                              (now+ttl,str(session_id),holder)).fetchone()
                return {"value":row is not None},row is not None
            row=c.execute("SELECT holder,expires_at FROM compression_locks WHERE session_id=%s FOR UPDATE",(str(session_id),)).fetchone()
            if row and row["holder"]!=holder and row["expires_at"]>now and not holder_process_is_dead(row["holder"]):
                return {"value":False},False
            if row:
                c.execute("UPDATE compression_locks SET holder=%s,expires_at=%s WHERE session_id=%s",
                          (holder,now+ttl,str(session_id)))
            else:
                c.execute("INSERT INTO compression_locks(session_id,holder,expires_at) VALUES(%s,%s,%s)",
                          (str(session_id),holder,now+ttl))
            return {"value":True},True
        return self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,
            sequence=sequence,operation=operation,payload={"holder":holder,"ttl_seconds":ttl},apply=apply)["value"]

    def acquire_compression_lock(self, **kwargs): return self._compression_lock(**kwargs)
    def renew_compression_lock(self, **kwargs): return self._compression_lock(**kwargs,renew=True)

    def _compression_scalar(self, *, epoch, execution_id, session_id, generation, sequence, operation, value, column):
        import math
        if value is not None and (type(value) not in (int,float) or not math.isfinite(value)):
            raise AuthorityRefusal("invalid_params")
        if column!="compression_recovery_deadline" and (type(value) is not int or value<0):
            raise AuthorityRefusal("invalid_params")
        def apply(c,p):
            if set(p)!={"value"}: raise AuthorityRefusal("invalid_params")
            c.execute(f"UPDATE sessions SET {column}=%s WHERE id=%s",(p["value"],str(session_id)))
            return {"value":None},True
        return self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,
            sequence=sequence,operation=operation,payload={"value":value},apply=apply)

    def set_compression_fallback_streak(self, *, epoch, execution_id, session_id, generation, sequence, streak):
        self._compression_scalar(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.fallback",value=streak,column="compression_fallback_streak")
    def set_compression_ineffective_count(self, *, epoch, execution_id, session_id, generation, sequence, count):
        self._compression_scalar(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.ineffective",value=count,column="compression_ineffective_count")
    def set_compression_recovery_deadline(self, *, epoch, execution_id, session_id, generation, sequence, deadline):
        self._compression_scalar(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.recovery",value=deadline,column="compression_recovery_deadline")

    def record_compression_cooldown(self, *, epoch, execution_id, session_id, generation, sequence, cooldown):
        payload={"cooldown_until":cooldown.cooldown_until,"error":cooldown.error}
        def apply(c,p):
            if set(p)!={"cooldown_until","error"}: raise AuthorityRefusal("invalid_params")
            if type(p["cooldown_until"]) not in (int,float) or not __import__("math").isfinite(p["cooldown_until"]) or (p["error"] is not None and not isinstance(p["error"],str)): raise AuthorityRefusal("invalid_params")
            c.execute("UPDATE sessions SET compression_failure_cooldown_until=GREATEST(COALESCE(compression_failure_cooldown_until,%s),%s),compression_failure_error=%s WHERE id=%s",(p["cooldown_until"],p["cooldown_until"],p["error"],str(session_id)))
            return {"value":None},True
        self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.cooldown.record",payload=payload,apply=apply)

    def clear_compression_cooldown(self, *, epoch, execution_id, session_id, generation, sequence):
        def apply(c,p):
            if p: raise AuthorityRefusal("invalid_params")
            c.execute("UPDATE sessions SET compression_failure_cooldown_until=NULL,compression_failure_error=NULL WHERE id=%s",(str(session_id),))
            return {"value":None},True
        self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.cooldown.clear",payload={},apply=apply)

    def restore_compression_cooldown(self, *, epoch, execution_id, session_id, generation, sequence, snapshot):
        from persistence.core.errors import CooldownRestoreRefused
        payload={"snapshot":{"session_exists":snapshot.session_exists,"cooldown_until":snapshot.cooldown_until,"error":snapshot.error}}
        def apply(c,p):
            item=p.get("snapshot")
            if set(p)!={"snapshot"} or not isinstance(item,dict) or set(item)!={"session_exists","cooldown_until","error"}: raise AuthorityRefusal("invalid_params")
            if type(item["session_exists"]) is not bool: raise AuthorityRefusal("invalid_params")
            if not item["session_exists"]: raise CooldownRestoreRefused(str(session_id),"cannot restore absent compression cooldown row: session now exists")
            deadline,error=item["cooldown_until"],item["error"]
            if deadline is not None and (type(deadline) not in (int,float) or not __import__("math").isfinite(deadline)): raise AuthorityRefusal("invalid_params")
            if error is not None and not isinstance(error,str): raise AuthorityRefusal("invalid_params")
            row=c.execute("UPDATE sessions SET compression_failure_cooldown_until=%s,compression_failure_error=%s WHERE id=%s RETURNING compression_failure_cooldown_until,compression_failure_error",(deadline,error,str(session_id))).fetchone()
            if row is None or (row["compression_failure_cooldown_until"],row["compression_failure_error"])!=(deadline,error): raise CooldownRestoreRefused(str(session_id),"compression cooldown rollback verification failed")
            return {"value":None},True
        self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.cooldown.restore",payload=payload,apply=apply)

    def compression_boundary(self, *, epoch, execution_id, session_id, generation, sequence, peer):
        def apply(c,p):
            if set(p)!={"session_key","source"}: raise AuthorityRefusal("invalid_params")
            own=c.execute("SELECT session_key,source FROM sessions WHERE id=%s AND NOT retired",(str(session_id),)).fetchone()
            if own is None or (own["session_key"],own["source"])!=(p["session_key"],p["source"]): raise AuthorityRefusal("permission_denied")
            row=c.execute("SELECT generation FROM conversation_generations WHERE source=%s AND session_key=%s",(p["source"],p["session_key"])).fetchone()
            value=row["generation"] if row and row["generation"]>0 else None
            return {"value":value},False
        return self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.boundary",payload={"session_key":peer.session_key,"source":peer.source},apply=apply)["value"]

    def cleanup_compression_lock(self, *, epoch, execution_id, session_id, generation, sequence, target_session_id, holder):
        import time
        if not isinstance(holder,str) or not holder: raise AuthorityRefusal("invalid_params")
        def apply(c,p):
            if set(p)!={"target","holder"}: raise AuthorityRefusal("invalid_params")
            target=p["target"]
            if target not in self._runtime_lineage(c,session_id): raise AuthorityRefusal("permission_denied")
            target_row=c.execute("SELECT session_key,source FROM sessions WHERE id=%s",(target,)).fetchone()
            own=c.execute("SELECT session_key,source FROM sessions WHERE id=%s",(str(session_id),)).fetchone()
            if target_row is None or own is None or (target_row["session_key"],target_row["source"])!=(own["session_key"],own["source"]): raise AuthorityRefusal("permission_denied")
            c.execute("DELETE FROM compression_locks WHERE session_id=%s AND holder=%s",(target,p["holder"]))
            return {"value":None},True
        self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.cleanup",payload={"target":str(target_session_id),"holder":holder},apply=apply)

    def reopen_orphaned_compression(self, *, epoch, execution_id, session_id, generation, sequence):
        import time
        from persistence.core.errors import AuthorityRefusal
        def apply(c,p):
            if p: raise AuthorityRefusal("invalid_params")
            row=c.execute("SELECT ended_at,end_reason FROM sessions WHERE id=%s FOR UPDATE",(str(session_id),)).fetchone()
            if row is None or row["ended_at"] is None or row["end_reason"]!="compression": return {"value":False},False
            child=c.execute("SELECT 1 FROM sessions WHERE parent_session_id=%s AND lineage_kind NOT IN ('continuation') LIMIT 1",(str(session_id),)).fetchone()
            if child: return {"value":False},False
            lock=c.execute("SELECT holder,expires_at FROM compression_locks WHERE session_id=%s FOR UPDATE",(str(session_id),)).fetchone()
            now=time.time()
            if lock and (lock["expires_at"] is None or lock["expires_at"]>=now): return {"value":False},False
            if lock: c.execute("DELETE FROM compression_locks WHERE session_id=%s AND holder=%s AND expires_at=%s",(str(session_id),lock["holder"],lock["expires_at"]))
            c.execute("UPDATE sessions SET ended_at=NULL,end_reason=NULL WHERE id=%s AND ended_at IS NOT NULL AND end_reason='compression'",(str(session_id),))
            return {"value":True},True
        return self._compression_state(epoch=epoch,execution_id=execution_id,session_id=session_id,generation=generation,sequence=sequence,operation="compression.reopen",payload={},apply=apply)["value"]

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
        payload_messages=json.loads(encoded)["messages"]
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
            closed=connection.execute("SELECT end_reason FROM sessions WHERE id=%s",(str(session_id),)).fetchone()
            if closed and closed["end_reason"]=="compression":
                from persistence.core.errors import CompressionClosed
                from persistence.core.identity import SessionId
                raise CompressionClosed(SessionId(str(session_id)),SessionId(str(session_id)))
            lease=connection.execute("SELECT holder FROM session_turn_leases WHERE session_id=%s AND expires_at>%s",(str(session_id),__import__("time").time())).fetchone()
            if lease is not None and lease["holder"] != holder:
                from persistence.core.errors import TurnLeaseLost
                raise TurnLeaseLost(str(session_id))
            from persistence.conversation.messages import NewMessage
            annotations = row_annotations(payload_messages)
            inserted_count=0
            for index, message in enumerate(payload_messages):
                uid=message.get("message_uid")
                exists=message.get("_row_id")
                if message.get("_restored_from_store") is True and isinstance(uid,str):
                    restored=connection.execute("SELECT id,timestamp,content_json,role FROM messages WHERE session_id=%s AND active AND message_uid=%s ORDER BY id DESC LIMIT 1",(str(session_id),uid)).fetchone()
                    if restored is not None and restored["role"]==message["role"] and json.loads(restored["content_json"])==message.get("content"):
                        annotations[index]["_row_id"]=restored["id"]
                        annotations[index]["timestamp"]=restored["timestamp"]
                        annotations[index]["message_uid"]=uid
                        continue
                if exists is not None and type(exists) is int:
                    current=connection.execute("SELECT id,role,timestamp,content_json FROM messages WHERE id=%s AND session_id=%s AND active",(exists,str(session_id))).fetchone()
                    if current is not None and current["role"]==message["role"]:
                        prior_content=json.loads(current["content_json"])
                        if prior_content not in (None,"") and prior_content!=message.get("content"):
                            annotations[index]["_canonical_row"]={"content":prior_content,"_content_only":True}
                            annotations[index]["_db_row_snapshot"]=connection.execute("SELECT db_row_snapshot FROM messages WHERE id=%s",(exists,)).fetchone()["db_row_snapshot"]
                        elif prior_content in (None,"") and message.get("content") not in (None,""):
                            next_content=json.dumps(message.get("content"),separators=(",",":"),ensure_ascii=False)
                            snapshot=hashlib.blake2b((message["role"]+"\0"+next_content).encode("utf-8",errors="surrogatepass"),digest_size=16).hexdigest()
                            connection.execute("UPDATE messages SET content_json=%s,timestamp=%s,db_row_snapshot=%s WHERE id=%s",(next_content,message.get("timestamp") or current["timestamp"],snapshot,exists))
                            annotations[index]["_db_row_snapshot"]=snapshot
                        annotations[index]["_row_id"]=exists
                        annotations[index]["timestamp"]=message.get("timestamp") or current["timestamp"]
                        if message.get("message_uid"): annotations[index]["message_uid"]=message["message_uid"]
                        continue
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
                if not values.get("message_uid"):
                    values["message_uid"]=__import__("uuid").uuid4().hex
                inserted = self._store.messages._append(connection, str(session_id), NewMessage(**values))
                snapshot=hashlib.blake2b((message["role"]+"\0"+json.dumps(message.get("content"),separators=(",",":"),ensure_ascii=False)).encode("utf-8",errors="surrogatepass"),digest_size=16).hexdigest()
                connection.execute("UPDATE messages SET db_row_snapshot=%s WHERE id=%s",(snapshot,inserted["id"]))
                stamp = connection.execute("SELECT timestamp FROM messages WHERE id=%s", (inserted["id"],)).fetchone()["timestamp"]
                annotations[index]["_row_id"] = inserted["id"]
                annotations[index]["timestamp"] = stamp
                annotations[index]["message_uid"] = values["message_uid"]
                annotations[index]["_db_row_snapshot"] = snapshot
                inserted_count+=1
            result = {"count": inserted_count, "annotations": annotations}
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
