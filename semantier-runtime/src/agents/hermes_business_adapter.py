"""Incumbent native-host edge only. No native task/transport qualification implied."""
import json
from pathlib import Path


def native_file_guard(boundary):
    from gateway.execution_boundary import DiskIOBoundaryGuard, ExecutionBoundary
    if not isinstance(boundary, ExecutionBoundary):
        raise TypeError('core scope or validated native execution boundary required')
    return DiskIOBoundaryGuard(boundary)


def wiki_scope(boundary):
    from gateway.execution_boundary import current_execution_boundary
    from agents.auth_session import RequestContext
    from agents.gateway_identity import get_user_organization_context
    from agents.core_file_scope import CoreFileScope
    from runtime_paths import workspace_root_path
    if (boundary is None or current_execution_boundary() is not boundary
            or boundary.audit_metadata.get('authority_source') != 'semantier_authenticated_context'
            or boundary.audit_metadata.get('wiki_task_profile') != 'documentary-wiki.v1'):
        raise PermissionError('authenticated server-owned wiki profile required')
    org = get_user_organization_context(boundary.user_id) or {}
    root = workspace_root_path(boundary.workspace_id)
    ctx = RequestContext(authenticated=True, user_id=boundary.user_id,
        workspace_id=boundary.workspace_id, workspace_slug=boundary.workspace_id,
        organization_id=org.get('organization_id'), workspace_root=root,
        hermes_home=root, membership_status=org.get('membership_status', 'unassigned'))
    if boundary.paths.hermes_home != root:
        raise PermissionError('native workspace root mismatch')
    return CoreFileScope.issue(ctx, boundary.session_id)


def _current_native_boundary():
    """Resolve the incumbent native turn; never derive authority from a payload."""
    from gateway.execution_boundary import current_execution_boundary
    return current_execution_boundary()


def dispatch_native(name, args, **kwargs):
    from agents.wiki_task_runtime import dispatch
    return dispatch(wiki_scope(_current_native_boundary()), name, args, **kwargs)


def register_wiki_tools():
    from tools.registry import registry
    prompts = Path(__file__).resolve().parents[1] / 'prompts/agents'
    for schema in json.loads((prompts/'wiki_task_tools.json').read_text()):
        name = schema['name']
        registry.register(name=name, toolset='file', schema=schema,
            handler=lambda args, _name=name, **kw: dispatch_native(_name, args, **kw))


def read_native_work_receipt(args, **kwargs):
    """Native edge supplies only scope; governed core revalidates live authority."""
    from contracts.workflow_execution import meeting_context_from_execution_boundary
    from agents.auth_session import background_identity_context
    from agents.core_work_receipts import read_receipt
    bound = meeting_context_from_execution_boundary()
    from agents.gateway_identity import get_user_record
    user = get_user_record(bound.user_id) or {}
    scope = {name: getattr(bound, name) for name in ('user_id', 'workspace_id', 'organization_id')}
    scope['workspace_slug'] = user.get('workspace_slug')
    context = background_identity_context(**scope)
    return json.dumps(read_receipt(context, args), ensure_ascii=False)


def reserve_native_social_draft_effect(pin,expected_page,action="reserve_import",*,witness=None,draft_ref=None):
    """Existing native business edge, not a model tool or new HTTP route."""
    import hashlib
    from contracts.workflow_execution import meeting_context_from_execution_boundary
    from contracts.social_draft_receipt import exact_pin
    from agents.governed_tool_context import resolve_authenticated_tool_context
    from agents.social_managed_owner import require_selected_dev_draft_candidate
    from agents.webapi.project_folder_routes import require_project_task
    from agents.corework_execution import workspace_execution_storage,scheduler_storage
    from agents.task_process_boundary import scoped_runtime_credentials_protected
    from services.core_work_service import CoreWorkService,canonical
    bound=meeting_context_from_execution_boundary()
    boundary=_current_native_boundary()
    if boundary is None or not boundary.session_id or not isinstance(expected_page,dict):
        raise PermissionError("SOCIAL_DRAFT_NATIVE_CONTEXT_REQUIRED")
    if (expected_page.get("session_id")!=boundary.session_id or
        not all(expected_page.get(k) is not None for k in ("session_id","profile_id","window_id","tab_id","guest_id","page_epoch"))):
        raise PermissionError("SOCIAL_DRAFT_NATIVE_CONTEXT_REQUIRED")
    # Project reads require the current server-issued session lease, not the
    # background actor identity used for a persisted Work receipt. The
    # existing explicit tool context's environment fallback has no lease and
    # must not authorize an import, save or cold readback.
    context=resolve_authenticated_tool_context()
    if (context is None or not context.authenticated or context.membership_status!="active"
        or not context.session_token_hash or type(context.session_issued_at) is not int
        or (context.user_id,context.workspace_id,context.organization_id)!=
           (bound.user_id,bound.workspace_id,bound.organization_id)
        or Path(context.workspace_root).resolve()!=Path(bound.workspace_root).resolve()
        or boundary.paths.hermes_home is None
        or Path(context.hermes_home).resolve()!=Path(boundary.paths.hermes_home).resolve()):
        raise PermissionError("SOCIAL_DRAFT_SIGNED_SESSION_REQUIRED")
    require_selected_dev_draft_candidate()
    selected=exact_pin(pin,boundary.session_id)
    task=require_project_task(context,selected["project_id"],boundary.session_id,selected["project_binding_revision"])
    if task.get("revision")!=selected["task_revision"]:
        raise PermissionError("SOCIAL_DRAFT_TASK_REVISION_CHANGED")
    target="sha256:"+hashlib.sha256(canonical(expected_page).encode()).hexdigest()
    storage=scheduler_storage(context,workspace=True) if scoped_runtime_credentials_protected() else workspace_execution_storage(context)
    with storage:
        return CoreWorkService().social_draft_effect(context,pin=pin,session_ref=boundary.session_id,
            action=action,target=target,witness=witness,draft_ref=draft_ref)


def register_core_work_receipt_tool():
    # Complete native builtin discovery before retirement; a later lazy import
    # must not re-register the removed scheduler tools. No agent is started.
    from model_tools import registry
    prompts = Path(__file__).resolve().parents[1] / 'prompts/agents'
    schema = json.loads((prompts / 'core_work_receipt_tool.json').read_text())
    registry.register(name=schema['name'], toolset='cronjob', schema=schema,
                      handler=read_native_work_receipt)
    # Old schedule/script mutation has no selected server owner. Native IDs
    # must not leak back through an otherwise enabled cron toolset.
    registry.deregister('cronjob_manage')
    registry.deregister('cronjob')
    delegation = json.loads((prompts / 'wingman_delegate_tool.json').read_text())
    registry.register(name=delegation['name'], toolset='cronjob', schema=delegation,
                      handler=delegate_native_wingman)
    meeting = json.loads((prompts / 'wingman_meeting_start_tool.json').read_text())
    registry.register(name=meeting['name'], toolset='cronjob', schema=meeting,
                      handler=start_native_wingman_meeting)
    reply = json.loads((prompts / 'wingman_meeting_reply_tool.json').read_text())
    registry.register(name=reply['name'], toolset='cronjob', schema=reply,
                      handler=reply_native_wingman_meeting)


def delegate_native_wingman(args, **kwargs):
    from agents.wingman_delegation import delegate_from_current_turn
    try:
        return json.dumps(delegate_from_current_turn(args), ensure_ascii=False)
    except TimeoutError:
        # Admission may have committed. Its original server request ID remains
        # stable, so report uncertainty instead of starting a second request.
        return json.dumps({'status':'unknown', 'reason':'native_admission_ack_pending'})


def start_native_wingman_meeting(args, **kwargs):
    from agents.wingman_meeting_tools import start_from_current_turn
    try:
        return json.dumps(start_from_current_turn(args), ensure_ascii=False)
    except TimeoutError:
        return json.dumps({'status':'unknown', 'reason':'meeting_admission_ack_pending'})


def reply_native_wingman_meeting(args, **kwargs):
    from agents.wingman_meeting_tools import reply_from_current_turn
    try:
        return json.dumps(reply_from_current_turn(args), ensure_ascii=False)
    except TimeoutError:
        return json.dumps({'status':'unknown', 'reason':'meeting_reply_ack_pending'})
