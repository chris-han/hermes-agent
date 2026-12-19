"""Scoped history reads from conversation, managed-result and effect owners."""
import asyncio
import logging
from contextlib import nullcontext
import os
from fastapi import APIRouter, HTTPException, Request
from services.core_conversation_service import CoreConversationService, ArtifactReadLimitExceeded


logger = logging.getLogger(__name__)


def _supplier_activity(request, work_id, run_id, account_id):
    import httpx
    from agents.auth_session import VT_BROWSER_SESSION_COOKIE, VT_SESSION_COOKIE
    from agents.model_gateway.selection import protected_workspace_inference_url

    if not os.environ.get('SEMANTIER_WORKSPACE_INFERENCE_URL'):
        return []
    cookies = {name: request.cookies[name] for name in (VT_SESSION_COOKIE, VT_BROWSER_SESSION_COOKIE)
               if name in request.cookies}
    if not cookies:
        return []
    headers = {name: request.headers[name] for name in ('x-semantier-organization-id',)
               if name in request.headers}
    try:
        with httpx.Client(timeout=5, trust_env=False, follow_redirects=False) as client:
            response = client.get(protected_workspace_inference_url() + '/api/billing/usage',
                cookies=cookies, headers=headers, params={'activity_work_id': work_id,
                    'activity_run_id': run_id, 'account_id': account_id})
            response.raise_for_status()
            return response.json()['data']
    except (httpx.HTTPError, HTTPException, ValueError, KeyError):
        return []


def _read_in_workspace(ctx, method, *args):
    from agents.task_process_boundary import scoped_runtime_credentials_protected
    from storage.hosted_postgres import enabled

    if not enabled():
        binding = nullcontext()
    elif (os.environ.get("SEMANTIER_SESSIONDB_DEV_DIRECT_HISTORY") == "1"
          and not scoped_runtime_credentials_protected()):
        from agents.corework_execution import workspace_execution_storage

        binding = workspace_execution_storage(ctx)
    else:
        from agents.corework_execution import scheduler_storage

        binding = scheduler_storage(ctx, workspace=True)
    with binding:
        return method(ctx, *args)


def router(*, context):
    routes=APIRouter(prefix='/api/conversation-history')
    owner=CoreConversationService()

    async def read(request, ident=None, turn_id=None):
        ctx=await asyncio.to_thread(context,request)
        try:
            return await asyncio.to_thread(_read_in_workspace,ctx,owner.history,ident,turn_id)
        except KeyError as exc:
            raise HTTPException(404,'Conversation or turn not found') from exc
        except PermissionError as exc:
            raise HTTPException(403,'Current workspace authority required') from exc
        except Exception as exc:
            # Never substitute filesystem history or expose persistence details.
            operation = "turn" if turn_id is not None else "detail" if ident is not None else "list"
            logger.warning("Conversation history %s failed (%s)", operation, type(exc).__name__)
            raise HTTPException(503,'Conversation history is unavailable; refresh to retry the read') from exc

    @routes.get('')
    async def conversation_history_list(request:Request):
        return await read(request)

    @routes.get('/{ident}')
    async def conversation_history_detail(ident:str,request:Request):
        return await read(request,ident)

    @routes.get('/{ident}/turns/{turn_id}')
    async def conversation_history_result(ident:str,turn_id:str,request:Request):
        return await read(request,ident,turn_id)
    @routes.get('/{ident}/turns/{turn_id}/inspection')
    async def conversation_turn_inspection(ident:str,turn_id:str,request:Request):
        ctx=await asyncio.to_thread(context,request)
        try:return await asyncio.to_thread(_read_in_workspace,ctx,owner.inspection,ident,turn_id,
                                            lambda work, run, payer: _supplier_activity(request, work, run, payer))
        except KeyError as exc:raise HTTPException(404,'Conversation or turn not found') from exc
        except PermissionError as exc:raise HTTPException(403,'Current workspace authority required') from exc
        except Exception as exc:
            logger.warning("Conversation history inspection failed (%s)", type(exc).__name__)
            raise HTTPException(503,'Execution evidence unavailable; refresh to retry') from exc

    @routes.get('/{ident}/turns/{turn_id}/artifacts/{artifact_id}')
    async def conversation_result_artifact(ident:str,turn_id:str,artifact_id:str,request:Request):
        from fastapi.responses import Response
        ctx=await asyncio.to_thread(context,request)
        if artifact_id not in ('result','stdout','stderr'):raise HTTPException(404,'Artifact not found')
        try:
            content,media_type=await asyncio.to_thread(_read_in_workspace,ctx,owner.artifact_bytes,ident,turn_id,artifact_id)
            return Response(content,media_type=media_type,headers={'Cache-Control':'no-store','Content-Disposition':f'attachment; filename="retained-{artifact_id}.bin"','X-Content-Type-Options':'nosniff'})
        except KeyError as exc:raise HTTPException(404,'Artifact not found') from exc
        except ArtifactReadLimitExceeded as exc:raise HTTPException(413,'Retained artifact exceeds bounded read limit') from exc
        except PermissionError as exc:raise HTTPException(403,'Current workspace authority required') from exc
        except Exception as exc:
            logger.warning("Conversation history artifact failed (%s)", type(exc).__name__)
            raise HTTPException(503,'Execution artifact unavailable') from exc
    return routes
