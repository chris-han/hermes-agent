"""Generation-fenced Desktop bridge operations for a native per-turn binding."""
from __future__ import annotations
import json
import re
from urllib.parse import parse_qs, urlsplit
from agent.desktop_browser_target import BrowserTurnState, failure, parse_result

def read_live(state,raw_request,*,start=None,count=None,refresh=True,_renewed=False):
    if state.closed:
        _renewed=True
        if not callable(state.reconnect_callback):return json.dumps(failure('PANE_UNAVAILABLE'))
        error=state.reconnect(state.reconnect_callback)
        if error:return json.dumps(error)
    if state.live_check is not None and not state.live_check():return json.dumps(failure('STALE_TARGET'))
    revision=state.binding_revision
    raw=raw_request({'start':start,'count':count,'require_live':True,'expected_binding':state.expected_page(),'refresh_binding':refresh})
    if revision != state.binding_revision or (state.live_check is not None and not state.live_check()):
        return json.dumps(failure('STALE_TARGET'))
    result=parse_result(raw)
    error=state.accept_page(result,refresh=refresh)
    if error and error.get('code') in ('STALE_TARGET', 'PANE_UNAVAILABLE') and not _renewed and callable(state.reconnect_callback):
        renewed=state.reconnect(state.reconnect_callback)
        if renewed:return json.dumps(renewed)
        return read_live(state,raw_request,start=start,count=count,refresh=refresh,_renewed=True)
    return json.dumps(error) if error else raw


def open_live(state,raw_request,args):
    if state.operation!='open' or args.get('url')!=state.requested_url:return json.dumps(failure('TARGET_MISMATCH'))
    if state.live_check is not None and not state.live_check():return json.dumps(failure('STALE_TARGET'))
    raw=raw_request({'url':state.requested_url,'label':args.get('label',''),'expected_binding':state.expected_page()})
    error=state.accept_page(parse_result(raw))
    return json.dumps(error) if error else raw


def act_live(state,raw_read,raw_act,payload,*,authorize_word_input=None,reserve_word_input=None):
    error=state.guard('drive_preview',payload)
    if error:return json.dumps(error)
    if payload.get('action')=='pin_word' and state.kind!='VISIBLE_PANE':return json.dumps(failure('WORD_INPUT_AUTHORITY_UNAVAILABLE'))
    is_word=payload.get('action')=='import_word'
    draft_verbs={'verify_word_preview','save_word_draft','observe_word_draft_listing','verify_word_draft_readback'}
    is_draft=payload.get('action') in draft_verbs
    if (is_word or is_draft) and (state.kind!='VISIBLE_PANE' or not callable(reserve_word_input)
            or ((is_word or payload.get('action')=='save_word_draft') and not callable(authorize_word_input))):
        return json.dumps(failure('WORD_INPUT_AUTHORITY_UNAVAILABLE'))
    is_inventory=payload.get('action')=='elements'
    raw=read_live(state,raw_read,refresh=is_inventory and state.preflight_complete)
    result=parse_result(raw)
    if not isinstance(result,dict) or result.get('success') is False:return raw
    error=state.guard('drive_preview',payload)
    if error:return json.dumps(error)
    revision=state.binding_revision
    if is_draft:
        return _observe_or_save_word_draft(state,raw_read,raw_act,payload,revision,
            authorize_word_input,reserve_word_input)
    action_payload=dict(payload)
    if state.binding_revision and action_payload.get('ref'):
        action_payload['ref']=action_payload['ref'].removeprefix(f'binding:{state.binding_revision}:')
    if is_word:
        from tools.drive_preview_tool import valid_word_input
        pin=payload.get('word_input')
        if not valid_word_input(pin) or set(payload)!={'action','word_input'}:
            return json.dumps(failure('INVALID_WORD_INPUT_PIN'))
        url=urlsplit(state.current_url)
        query=parse_qs(url.query,keep_blank_values=True)
        if url.scheme!='https' or url.netloc!='mp.weixin.qq.com' or url.path!='/cgi-bin/appmsg' or query.get('action')!=['edit'] or query.get('isNew')!=['1']:
            return json.dumps(failure('WORD_TARGET_MISMATCH'))
        expected=state.expected_page()
        if not expected or not expected.get('profile_id') or state.inventory!=(state.binding.guest_id,state.binding.page_epoch):
            return json.dumps(failure('STALE_TARGET'))
        # Only the existing exact human-approval owner can authorize egress.
        # Do not hold the turn lock across human input; re-read after approval.
        with state._lock:
            if any(r.get('phase')=='word_input_reserved' for r in state.receipts):
                return json.dumps({**failure('WORD_INPUT_OUTCOME_UNKNOWN'),'retryable':False})
        if authorize_word_input(pin,expected) is not True:
            return json.dumps(failure('USER_INTENT_REQUIRED'))
        reread=read_live(state,raw_read,refresh=False)
        verified=parse_result(reread)
        if not isinstance(verified,dict) or verified.get('success') is False or revision!=state.binding_revision or expected!=state.expected_page():
            return json.dumps(failure('STALE_TARGET'))
        # The existing signed Core Work owner is the durable reservation. A
        # missing/uncertain response is never permission to issue native input.
        try:
            reservation=reserve_word_input(pin,expected)
        except PermissionError:
            return json.dumps(failure('WORD_INPUT_AUTHORITY_UNAVAILABLE'))
        except Exception:
            return json.dumps({**failure('WORD_INPUT_OUTCOME_UNKNOWN'),'retryable':False})
        if not isinstance(reservation,dict) or reservation.get('dispatch') is not True:
            return json.dumps({**failure('WORD_INPUT_OUTCOME_UNKNOWN'),'retryable':False,
                'work_ref':reservation.get('work_ref') if isinstance(reservation,dict) else None})
        work_ref=reservation.get('work_ref')
        if (reservation.get('status')!='IMPORT_UNKNOWN' or not isinstance(work_ref,str)
                or not work_ref.startswith('social-draft-') or revision!=state.binding_revision
                or expected!=state.expected_page() or (state.live_check and not state.live_check())):
            return json.dumps({**failure('WORD_INPUT_OUTCOME_UNKNOWN'),'retryable':False,'work_ref':work_ref})
        with state._lock:
            if any(r.get('phase')=='word_input_reserved' for r in state.receipts):
                return json.dumps({**failure('WORD_INPUT_OUTCOME_UNKNOWN'),'retryable':False,'work_ref':work_ref})
            state.receipts.append({'phase':'word_input_reserved','artifact_sha256':pin['artifactSha256'],'binding':expected,'work_ref':work_ref})
        action_payload['word_input_authorized']=True
        action_payload['word_input_receipt']=work_ref
    result=raw_act({**action_payload,'expected_binding':state.expected_page()})
    if revision != state.binding_revision:return json.dumps(failure('STALE_TARGET'))
    value=parse_result(result)
    if is_word:
        if not isinstance(value,dict) or value.get('code')=='WORD_INPUT_OUTCOME_UNKNOWN':
            return json.dumps({**failure('WORD_INPUT_OUTCOME_UNKNOWN'),'retryable':False,'work_ref':work_ref})
        # A native input delivery is not a save or preview acceptance. Retain
        # the one exact owner reference for independent read-only reconciliation.
        value={**value,'work_ref':work_ref}
        result=json.dumps(value)
    if isinstance(value,dict) and value.get('success') is False and (value.get('code') in ('INVALID_ELEMENT_REF', 'INVALID_SELECTOR') or (value.get('code') == 'INVALID_ARGUMENT' and value.get('path') == 'arguments.selector')):
        with state._lock:
            state.inventory = None
            state.discovery_failures += 1
    if is_inventory and isinstance(value,dict) and value.get('success') is True:
        if state.discovery_failures:state.recovery_inventories += 1
        state.mark_inventory()
        state.preflight_complete = True
    if isinstance(value, dict) and state.binding_revision:
        def scope_refs(item):
            if isinstance(item, dict):
                return {key: (f'binding:{state.binding_revision}:'+entry if key == 'ref' and isinstance(entry, str) else scope_refs(entry)) for key, entry in item.items()}
            if isinstance(item, list):return [scope_refs(entry) for entry in item]
            return item
        result=json.dumps(scope_refs(value))
    return result


def _observe_or_save_word_draft(state,raw_read,raw_act,payload,revision,authorize,reserve):
    """Only trusted native renderer observations can advance the durable owner.

    No model-supplied witness or platform identity, no generic click, and no
    repeated native save on a missing or uncertain acknowledgement.
    """
    from tools.drive_preview_tool import valid_word_input
    verb=payload.get('action'); pin=payload.get('word_input')
    def refuse(code,**extra):return json.dumps({**failure(code),**extra})
    if set(payload)!={'action','word_input'} or not valid_word_input(pin):return refuse('INVALID_WORD_INPUT_PIN')
    url=urlsplit(state.current_url); query=parse_qs(url.query,keep_blank_values=True)
    if url.scheme!='https' or url.netloc!='mp.weixin.qq.com' or url.path!='/cgi-bin/appmsg':return refuse('WORD_TARGET_MISMATCH')
    if verb=='observe_word_draft_listing':
        if query.get('action')!=['list']:return refuse('WORD_TARGET_MISMATCH')
    elif verb=='verify_word_draft_readback':
        if query.get('action')!=['edit'] or '1' in query.get('isNew',[]) or len(query.get('appmsgid',[]))!=1 or not re.fullmatch(r'[0-9]{1,32}',query['appmsgid'][0]):return refuse('WORD_TARGET_MISMATCH')
    elif query.get('action')!=['edit'] or query.get('isNew')!=['1']:
        return refuse('WORD_TARGET_MISMATCH')
    expected=state.expected_page()
    def current():return revision==state.binding_revision and expected==state.expected_page() and (not state.live_check or state.live_check())
    if not expected or not expected.get('profile_id') or not current():return refuse('STALE_TARGET')
    mode='verify_word_preview' if verb=='save_word_draft' else verb
    try:
        actual=parse_result(raw_act({'action':mode,'word_input':pin,'expected_binding':expected}))
    except Exception:return refuse('NATIVE_DRAFT_OBSERVATION_UNAVAILABLE')
    if not current():return refuse('STALE_TARGET')
    if not isinstance(actual,dict) or actual.get('success') is not True:
        return json.dumps(actual) if isinstance(actual,dict) else refuse('NATIVE_DRAFT_OBSERVATION_UNAVAILABLE')
    witness=actual.get('document_witness'); draft=actual.get('draft_ref')
    expected_code={'verify_word_preview':'DRAFT_PREVIEW_OBSERVATION','observe_word_draft_listing':'DRAFT_LIST_IDENTITY_VERIFIED','verify_word_draft_readback':'DRAFT_COLD_OBSERVATION'}[mode]
    if actual.get('code')!=expected_code or not isinstance(witness,str) or not re.fullmatch(r'sha256:[a-f0-9]{64}',witness):return refuse('DRAFT_OBSERVATION_INVALID')
    if mode!='verify_word_preview' and (not isinstance(draft,str) or not re.fullmatch(r'[0-9]{1,32}',draft)):return refuse('DRAFT_OBSERVATION_INVALID')
    if mode=='verify_word_draft_readback' and draft!=query['appmsgid'][0]:return refuse('DRAFT_OBSERVATION_INVALID')
    transition={'verify_word_preview':'attest_prefilled','observe_word_draft_listing':'attest_listing','verify_word_draft_readback':'attest_readback'}[mode]
    try: retained=reserve(pin,expected,transition,witness=witness,draft_ref=draft)
    except Exception:return refuse('SOCIAL_DRAFT_RECEIPT_UNQUALIFIED')
    work=retained.get('work_ref') if isinstance(retained,dict) else None
    if not isinstance(work,str) or not re.fullmatch(r'social-draft-[a-f0-9]{64}',work) or not current():return refuse('SOCIAL_DRAFT_RECEIPT_UNQUALIFIED')
    if verb!='save_word_draft':
        return json.dumps({'success':True,'code':retained.get('status'),'work_ref':work,'draft_ref':draft,
            'lifecycle_pending':bool(retained.get('lifecycle_pending'))})
    if retained.get('status')!='PREFILLED':return refuse('SAVE_OUTCOME_UNKNOWN',retryable=False,work_ref=work)
    if state.inventory!=(state.binding.guest_id,state.binding.page_epoch):return refuse('STALE_TARGET')
    if authorize(pin,expected,'reserve_save') is not True:return refuse('USER_INTENT_REQUIRED')
    checked=parse_result(read_live(state,raw_read,refresh=False))
    if not isinstance(checked,dict) or checked.get('success') is False or not current():return refuse('STALE_TARGET')
    try: reservation=reserve(pin,expected,'reserve_save',witness=witness)
    except Exception:return refuse('SAVE_OUTCOME_UNKNOWN',retryable=False,work_ref=work)
    if not isinstance(reservation,dict) or reservation.get('status')!='SAVE_UNKNOWN' or reservation.get('dispatch') is not True or reservation.get('work_ref')!=work or not current():
        return refuse('SAVE_OUTCOME_UNKNOWN',retryable=False,work_ref=work)
    try:
        raw_act({'action':'save_word_draft','word_input':pin,'expected_binding':expected,
            'word_input_authorized':True,'word_input_receipt':work,'word_draft_witness':witness})
    except Exception:pass
    # Even an acknowledged native click cannot be credited as a persisted
    # draft. Only exact independent listing and cold content verification can.
    return refuse('SAVE_OUTCOME_UNKNOWN',retryable=False,work_ref=work)


def close_live(state,raw_read,raw_close,args,*,authorize=None):
    # Authorization is supplied by the owning host, never by tool arguments or
    # element-discovery failures. Verify liveness before requesting user intent.
    if state.live_check is not None and not state.live_check():return json.dumps(failure('STALE_TARGET'))
    if authorize is None or authorize(state.expected_page()) is not True:
        return json.dumps(failure('USER_INTENT_REQUIRED'))
    if args.get('url') and args['url'] not in (state.current_url,state.requested_url):return json.dumps(failure('TARGET_MISMATCH'))
    checked=read_live(state,raw_read,refresh=False)
    value=parse_result(checked)
    if not isinstance(value,dict) or value.get('success') is False:return checked
    result=raw_close({'expected_binding':state.expected_page()})
    value=parse_result(result)
    if isinstance(value,dict) and value.get('success') is True:state.closed=True
    return result
