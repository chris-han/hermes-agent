"""Authenticated core Chat routes; no embedded/native session adapter imports."""
import asyncio
import json
from contextlib import nullcontext
from fastapi import APIRouter,Request,HTTPException
from fastapi.responses import StreamingResponse,JSONResponse,Response
from agents import job_store
from agents.corework_execution import scheduler_storage
from services.core_conversation_service import CoreConversationService
from services.core_scheduled_work_service import live_context
from agents.durable_responsibility import DurableResponsibilityError


async def resolve_native_weixin_origin(context, selection):
    """Read the source from the existing authenticated Wingman binding owner."""
    from agents.wingman_chat_context import scoped_wingman_main_context
    from agents.webapi.wingman_routes import _isolated_wingman_history_enabled, _use_isolated_wingman

    if (not isinstance(selection, dict) or set(selection) != {"session_id", "binding_id"}
            or any(not isinstance(value, str) or not 1 <= len(value) <= 256 for value in selection.values())):
        raise HTTPException(400, "Exact Wingman binding required")
    if not _isolated_wingman_history_enabled():
        raise HTTPException(503, "Hosted Wingman binding unavailable")
    native = await _use_isolated_wingman(context, scoped_wingman_main_context, selection["session_id"], None)
    if native is None or native["binding_id"] != selection["binding_id"]:
        raise HTTPException(409, "The Wingman source conversation changed")
    return {
        "session_id": selection["session_id"], "binding_id": native["binding_id"],
        "profile_id": native["native_profile_id"], "original_conversation": native["original_conversation"],
    }


def router(*, context, execution=None, execution_for_request=None):
    if (execution is None) == (execution_for_request is None):
        raise ValueError("exactly one Core Chat execution owner is required")

    def execution_owner(request):
        return execution if execution_for_request is None else execution_for_request(request)

    routes=APIRouter(prefix='/api/conversations')
    owner=CoreConversationService()
    def invoke(fn,*args,**kwargs):
        try:
            binding = scheduler_storage(args[0], workspace=True) if execution_for_request is not None else nullcontext()
            with binding:
                return fn(*args, **kwargs)
        except (KeyError,StopIteration) as exc:raise HTTPException(404,'Conversation or turn not found') from exc
        except (ValueError,DurableResponsibilityError) as exc:raise HTTPException(409,str(exc)) from exc
        except PermissionError as exc:raise HTTPException(403,'Current workspace authority required') from exc
    def progress(ctx, work_id):
        return job_store.get_job(user_id=ctx.user_id, workspace_id=ctx.workspace_id, job_id=work_id)

    async def submit_work(request, ctx, work_id):
        scope = {key: getattr(ctx, key) for key in ('user_id', 'workspace_id', 'workspace_slug', 'organization_id')}
        await asyncio.to_thread(
            invoke, execution_owner(request).submit, ctx, work_id,
            resolve_context=lambda: live_context(scope),
        )

    async def body(request):
        if request.headers.get('content-type','').split(';')[0].strip()!='application/json':
            raise HTTPException(415,'JSON content type required')
        return await request.json()
    @routes.get('')
    async def listing(request:Request):
        ctx=await asyncio.to_thread(context,request)
        return await asyncio.to_thread(invoke,owner.list,ctx)
    @routes.post('')
    async def create(request:Request):
        ctx=await asyncio.to_thread(context,request);data=await body(request)
        return await asyncio.to_thread(invoke,owner.create,ctx,data)
    @routes.get('/{ident}')
    async def detail(ident:str,request:Request):
        ctx=await asyncio.to_thread(context,request)
        return await asyncio.to_thread(invoke,owner.get,ctx,ident)
    @routes.post('/{ident}/turns')
    async def send(ident:str,request:Request):
        ctx=await asyncio.to_thread(context,request);data=await body(request)
        if isinstance(data, dict) and 'release_run_id' in data:
            if execution_for_request is None:
                raise HTTPException(403, 'Hosted release scope required')
            from agents.chat_execution_transport import resolve_core_release_grant, _call_scoped_workspace_gateway

            run_id = data['release_run_id']
            proof = data.pop('release_proof', None)
            recovery = data.pop('release_recovery_proof', None)
            def resolve(actor):
                if recovery is None:
                    return resolve_core_release_grant(actor, run_id, proof)
                return resolve_core_release_grant(actor, run_id, proof, recovery_proof=recovery, conversation=ident)
            route, pointer = await asyncio.to_thread(invoke, resolve, ctx)
            current = await asyncio.to_thread(invoke, owner.accept, ctx, ident, data)
            claim = owner.claim_release_turn if recovery is None else owner.claim_reconciled_release_turn
            if await asyncio.to_thread(invoke, claim, ctx, ident, run_id):
                try:
                    text, _ = await _call_scoped_workspace_gateway(
                        route, pointer, run_id, ident, data['content'], [], release_request=run_id)
                except HTTPException:
                    await asyncio.to_thread(invoke, owner.finish_release_turn, ctx, ident, run_id, None)
                    raise
                current = await asyncio.to_thread(invoke, owner.finish_release_turn, ctx, ident, run_id, text)
            return JSONResponse(status_code=202, content=current)
        native_origin = None
        if isinstance(data, dict) and "native_wingman" in data:
            from agents.model_gateway.auth import csrf

            if execution_for_request is None or data.get("connector") != "weixin_pc":
                raise HTTPException(403, "Hosted WeChat work required")
            csrf(request)
            native_origin = await resolve_native_weixin_origin(ctx, data.pop("native_wingman"))
        origin_arg = {"native_origin": native_origin} if native_origin is not None else {}
        current = await asyncio.to_thread(invoke, owner.accept, ctx, ident, data, **origin_arg)
        turn=next(t for t in current['turns'] if t['id']==data['request_id'])
        work_id = None
        if turn['state']=='accepted':
            work_id=await asyncio.to_thread(invoke,owner.prepare,ctx,ident,turn['id'])
        elif (native_origin is not None and turn.get('connector') == 'weixin_pc'
              and turn['state'] in ('waiting_for_peer', 'ready_for_resume')):
            work_id = turn.get('work_id')
        if work_id:
            await submit_work(request, ctx, work_id)
        return JSONResponse(status_code=202,content=await asyncio.to_thread(invoke,owner.get,ctx,ident))
    @routes.post('/{ident}/turns/{turn_id}/cancel')
    async def cancel(ident:str,turn_id:str,request:Request):
        await body(request)
        ctx=await asyncio.to_thread(context,request)
        return await asyncio.to_thread(invoke,owner.cancel,ctx,ident,turn_id,execution_owner(request))
    @routes.get('/{ident}/turns/{turn_id}/weixin-qr')
    async def weixin_qr(ident: str, turn_id: str, request: Request):
        if execution_for_request is None:
            raise HTTPException(503, "Hosted Weixin login unavailable")
        ctx = await asyncio.to_thread(context, request)
        item = await asyncio.to_thread(invoke, owner.get, ctx, ident)
        turn = next((entry for entry in item["turns"] if entry["id"] == turn_id), None)
        if not turn or turn.get("connector") != "weixin_pc" or not turn.get("work_id"):
            raise HTTPException(404, "Conversation or turn not found")
        image = await asyncio.to_thread(
            invoke, execution_owner(request).weixin_qr, ctx, turn["work_id"],
        )
        headers = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
        if image is None:
            return Response(status_code=204, headers=headers)
        return Response(image, media_type="image/png", headers=headers)

    @routes.post('/{ident}/turns/{turn_id}/weixin-resume')
    async def resume_weixin(ident: str, turn_id: str, request: Request):
        from agents.model_gateway.auth import csrf

        if execution_for_request is None:
            raise HTTPException(503, "Hosted Weixin execution unavailable")
        csrf(request)
        ctx = await asyncio.to_thread(context, request)
        current = await asyncio.to_thread(invoke, owner.get, ctx, ident)
        turn = next((item for item in current["turns"] if item["id"] == turn_id), None)
        if not turn or turn.get("connector") != "weixin_pc" or not turn.get("work_id"):
            raise HTTPException(404, "Conversation or turn not found")
        retained = turn.get("native_origin")
        if not retained:
            raise HTTPException(404, "Native Wingman task not found")
        current_origin = await resolve_native_weixin_origin(ctx, {
            "session_id": retained["session_id"], "binding_id": retained["binding_id"],
        })
        if current_origin != retained:
            raise HTTPException(409, "The Wingman source conversation changed")
        if turn["state"] in ("waiting_for_peer", "ready_for_resume", "uncertain"):
            await submit_work(request, ctx, turn["work_id"])
            current = await asyncio.to_thread(invoke, owner.get, ctx, ident)
        if turn.get("weixin_agreement_ready"):
            from services.weixin_meeting_admission import commit_retained_agreement

            work = await asyncio.to_thread(invoke, owner.work._load, ctx, turn["work_id"])
            try:
                commitment = await asyncio.to_thread(commit_retained_agreement, ctx, work=work)
            except PermissionError as exc:
                raise HTTPException(403, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            if commitment is not None:
                current = {**current, "weixin_meeting": commitment}
        return JSONResponse(current, headers={"Cache-Control": "no-store"})

    @routes.post('/{ident}/turns/{turn_id}/weixin-{kind}-approval')
    async def approve_weixin(ident: str, turn_id: str, kind: str, request: Request):
        from agents.model_gateway.auth import csrf

        if execution_for_request is None:
            raise HTTPException(503, "Hosted Weixin approval unavailable")
        if kind not in {"text", "file", "owner-file"}:
            raise HTTPException(404, "Weixin approval not found")
        csrf(request)
        ctx = await asyncio.to_thread(context, request)
        item = await asyncio.to_thread(invoke, owner.get, ctx, ident)
        turn = next((entry for entry in item["turns"] if entry["id"] == turn_id), None)
        if not turn or turn.get("connector") != "weixin_pc" or not turn.get("work_id"):
            raise HTTPException(404, "Conversation or turn not found")
        approval = await body(request)
        if kind == "file" and turn.get("native_origin"):
            work = await asyncio.to_thread(invoke, owner.work._load, ctx, turn["work_id"])
            opening = work.get("execution_reservation", {}).get("weixin_text_drafts", {}).get("1", {})
            if opening.get("meeting_offer"):
                from services.weixin_meeting_admission import commit_retained_agreement

                try:
                    committed = await asyncio.to_thread(commit_retained_agreement, ctx, work=work)
                except (ValueError, PermissionError) as exc:
                    raise HTTPException(409, str(exc)) from exc
                if committed is None:
                    raise HTTPException(409, "The WeChat meeting must be agreed before sending its document")
        if kind == "owner-file":
            from agents.weixin_filehelper_hosted import admit_managed_owner_copy

            work = await asyncio.to_thread(invoke, owner.work._load, ctx, turn["work_id"])
            try:
                result = await asyncio.to_thread(admit_managed_owner_copy, ctx, work, approval)
            except PermissionError as exc:
                raise HTTPException(403, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
            return JSONResponse(result, headers={"Cache-Control": "no-store"})
        meeting = None
        if kind == "text" and turn.get("native_origin") and isinstance(approval, dict) and approval.get("round") == 1:
            from services.weixin_meeting_admission import admit_owner_reviewed_offer

            work = await asyncio.to_thread(invoke, owner.work._load, ctx, turn["work_id"])
            try:
                meeting = await asyncio.to_thread(admit_owner_reviewed_offer, ctx, work=work, approval=approval)
            except PermissionError as exc:
                raise HTTPException(403, str(exc)) from exc
            except ValueError as exc:
                raise HTTPException(409, str(exc)) from exc
        result = await asyncio.to_thread(
            invoke, execution_owner(request).approve_weixin,
            ctx, turn["work_id"], kind, approval,
        )
        if meeting is not None:
            result = {**result, "meeting_id": meeting["negotiation_id"]}
        return JSONResponse(result, headers={"Cache-Control": "no-store"})

    @routes.get('/{ident}/events')
    async def events(ident:str,request:Request):
        ctx=await asyncio.to_thread(context,request)
        await asyncio.to_thread(invoke,owner.get,ctx,ident)
        async def stream():
            cursor=0;work_id=None;weixin_login=None;weixin_drafts=None
            while not await request.is_disconnected():
                current_ctx=await asyncio.to_thread(context,request)
                item=await asyncio.to_thread(invoke,owner.get,current_ctx,ident)
                if not item['turns']:
                    yield 'event: result\ndata: '+json.dumps(item)+'\n\n';return
                turn=item['turns'][-1]
                if work_id!=turn['work_id']:
                    work_id=turn['work_id'];cursor=0;weixin_login=None;weixin_drafts=None
                if turn.get("weixin_login") != weixin_login:
                    weixin_login = turn.get("weixin_login")
                    notice = {"turn_id": turn["id"], "state": weixin_login}
                    yield "event: weixin-login\ndata: " + json.dumps(notice) + "\n\n"

                if turn.get("weixin_text_drafts") != weixin_drafts:
                    weixin_drafts = turn.get("weixin_text_drafts")
                    notice = {"turn_id": turn["id"], "drafts": weixin_drafts or []}
                    yield "event: weixin-proposals\ndata: " + json.dumps(notice) + "\n\n"
                row=await asyncio.to_thread(invoke, progress, current_ctx, work_id)
                pending=(row or {}).get('progress_events',[])
                for event in pending[cursor:]:
                    yield 'event: progress\ndata: '+json.dumps(event)+'\n\n';cursor+=1
                if turn['state'] in ('completed','cancelled','uncertain','failed','waiting_for_owner','waiting_for_peer'):
                    yield 'event: result\ndata: '+json.dumps(item)+'\n\n';return
                await asyncio.sleep(.1)
        return StreamingResponse(stream(),media_type='text/event-stream',headers={'Cache-Control':'no-store'})
    return routes
