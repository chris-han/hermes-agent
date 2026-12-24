import json
from dataclasses import replace
from agent.desktop_browser_target import BrowserTurnState
from gateway.desktop_browser_turn import act_live
from tools.drive_preview_tool import drive_preview_tool, valid_word_input

PIN={"accountName":"系统之美","artifactSha256":"sha256:"+"a"*64,"byteLength":4,"taskRevision":3,
     "selection":{"kind":"file","projectId":"p_1234abcd","bindingRevision":2,"scopeEpoch":1,"relativePath":"article.docx","name":"article.docx"}}
PAYLOAD={"action":"import_word","word_input":PIN}
WORK="social-draft-"+"c"*64
RESERVE=lambda pin,target:{"dispatch":True,"status":"IMPORT_UNKNOWN","work_ref":WORK}
URL="https://mp.weixin.qq.com/cgi-bin/appmsg?action=edit&isNew=1"
B={"session_id":"s1","profile_id":"default","user_selection":1,"window_id":"w","tab_id":"t","guest_id":2,"page_epoch":3}


def fixture(*,url=URL,kind="VISIBLE_PANE"):
    state=BrowserTurnState(session_id="s1",generation=1,turn_id="m1",target_kind=kind,live_check=lambda:True)
    assert state.accept_page({"success":True,"url":url,"binding":B}) is None
    state.mark_inventory()
    calls=[]
    def read(_p):return json.dumps({"success":True,"url":url,"binding":B})
    def act(p):
        calls.append(p)
        return json.dumps({"success":True,"code":"NATIVE_WORD_INPUT_DELIVERED"})
    return state,read,act,calls


def test_tool_requires_exact_scope_pin_and_only_passes_the_pin_to_existing_owner():
    calls=[]
    cb=lambda p:calls.append(p) or "{}"
    assert valid_word_input(PIN)
    assert "error" in json.loads(drive_preview_tool(action="import_word",callback=cb))
    assert "error" in json.loads(drive_preview_tool(action="import_word",word_input={**PIN,"selection":{**PIN["selection"],"relativePath":"../article.docx"}},callback=cb))
    assert "error" in json.loads(drive_preview_tool(action="import_word",word_input=PIN,selector="input[type=file]",callback=cb))
    assert "error" in json.loads(drive_preview_tool(action="click",word_input=PIN,ref="anything",callback=cb))
    assert calls==[]
    drive_preview_tool(action="import_word",word_input=PIN,callback=cb)
    assert calls==[PAYLOAD]


def test_import_is_never_dispatched_without_actual_native_authority_or_correct_origin():
    for url in [URL,"https://example.com/cgi-bin/appmsg?action=edit&isNew=1"]:
        state,read,act,calls=fixture(url=url)
        result=json.loads(act_live(state,read,act,PAYLOAD))
        assert not result["success"] and calls==[]
        result=json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=lambda pin,target:False,reserve_word_input=RESERVE))
        assert not result["success"] and calls==[]
    state,read,act,calls=fixture(kind="NONE")
    assert not json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=lambda p,b:True,reserve_word_input=RESERVE))["success"]
    assert calls==[]


def test_approval_is_bound_to_exact_current_guest_and_cannot_be_replayed_in_turn():
    state,read,act,calls=fixture()
    approved=[]
    def authorize(pin,target):
        approved.append((pin,target))
        return True
    result=json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=authorize,reserve_word_input=RESERVE))
    assert result["code"]=="NATIVE_WORD_INPUT_DELIVERED"
    assert approved==[(PIN,B)]
    assert calls==[{**PAYLOAD,"expected_binding":B,"word_input_authorized":True,"word_input_receipt":WORK}]
    result=json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=authorize,reserve_word_input=RESERVE))
    assert result["code"]=="WORD_INPUT_OUTCOME_UNKNOWN" and not result["retryable"]
    assert len(calls)==1 and len(approved)==1


def test_switching_guest_during_approval_refuses_before_any_dispatch():
    state,read,act,calls=fixture()
    def authorize(pin,target):
        state.binding=replace(state.binding,page_epoch=4)
        return True
    result=json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=authorize,reserve_word_input=RESERVE))
    assert not result["success"]
    assert calls==[]


def test_missing_native_return_requires_readback_not_retry():
    state,read,_,calls=fixture()
    def unknown(p):
        calls.append(p)
        return ""
    result=json.loads(act_live(state,read,unknown,PAYLOAD,authorize_word_input=lambda p,b:True,reserve_word_input=RESERVE))
    assert result["code"]=="WORD_INPUT_OUTCOME_UNKNOWN" and not result["retryable"]
    result=json.loads(act_live(state,read,unknown,PAYLOAD,authorize_word_input=lambda p,b:True,reserve_word_input=RESERVE))
    assert result["code"]=="WORD_INPUT_OUTCOME_UNKNOWN" and len(calls)==1


def test_signed_human_approval_without_durable_owner_cannot_dispatch():
    state,read,act,calls=fixture()
    result=json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=lambda p,b:True))
    assert not result["success"] and calls==[]
    result=json.loads(act_live(state,read,act,PAYLOAD,authorize_word_input=lambda p,b:True,
        reserve_word_input=lambda p,b:{"dispatch":False,"status":"IMPORT_UNKNOWN","work_ref":WORK}))
    assert result["code"]=="WORD_INPUT_OUTCOME_UNKNOWN" and result["work_ref"]==WORK and calls==[]


def test_pin_word_is_read_only_and_uses_exact_native_selected_owner():
    source={"accountName":PIN["accountName"],"artifactSha256":PIN["artifactSha256"],
        "byteLength":PIN["byteLength"],"relativePath":PIN["selection"]["relativePath"]}
    calls=[]
    assert "error" in json.loads(drive_preview_tool(action="pin_word",word_source={**source,"relativePath":"C:/article.docx"},callback=lambda p:calls.append(p)))
    drive_preview_tool(action="pin_word",word_source=source,callback=lambda p:calls.append(p) or "{}")
    assert calls==[{"action":"pin_word","word_source":source}]
    state,read,act,calls=fixture()
    act_live(state,read,act,{"action":"pin_word","word_source":source})
    assert calls==[{"action":"pin_word","word_source":source,"expected_binding":B}]


WITNESS="sha256:"+"d"*64

def test_draft_save_requires_native_fidelity_separate_grant_and_one_durable_reservation():
    state,read,_,calls=fixture()
    transitions=[]; granted=[]; saved=False
    def act(p):
        calls.append(p)
        if p["action"]=="verify_word_preview":return json.dumps({"success":True,"code":"DRAFT_PREVIEW_OBSERVATION","document_witness":WITNESS})
        assert p["action"]=="save_word_draft" and p["word_input_authorized"] is True
        assert p["word_draft_witness"]==WITNESS and p["word_input_receipt"]==WORK
        return "" # uncertain after native click
    def reserve(pin,target,action,*,witness,draft_ref=None):
        nonlocal saved
        transitions.append((action,witness,target))
        if action=="attest_prefilled":return {"status":"SAVE_UNKNOWN" if saved else "PREFILLED","work_ref":WORK}
        assert action=="reserve_save" and not saved;saved=True
        return {"status":"SAVE_UNKNOWN","work_ref":WORK,"dispatch":True}
    def authorize(pin,target,action):granted.append((pin,target,action));return True
    payload={"action":"save_word_draft","word_input":PIN}
    result=json.loads(act_live(state,read,act,{**payload,"document_witness":WITNESS},authorize_word_input=authorize,reserve_word_input=reserve))
    assert result["success"] is False and not calls and not transitions
    result=json.loads(act_live(state,read,act,payload,authorize_word_input=lambda *a:False,reserve_word_input=reserve))
    assert result["code"]=="USER_INTENT_REQUIRED" and len(calls)==1 and len(transitions)==1
    result=json.loads(act_live(state,read,act,payload,authorize_word_input=authorize,reserve_word_input=reserve))
    assert result["code"]=="SAVE_OUTCOME_UNKNOWN" and result["retryable"] is False
    assert granted==[(PIN,B,"reserve_save")]
    assert [x["action"] for x in calls]==["verify_word_preview","verify_word_preview","save_word_draft"]
    result=json.loads(act_live(state,read,act,payload,authorize_word_input=authorize,reserve_word_input=reserve))
    assert result["retryable"] is False and len(granted)==1
    assert [x["action"] for x in calls].count("save_word_draft")==1


def test_native_preview_failure_never_reserves_or_requests_save_grant():
    state,read,_,calls=fixture()
    def act(p):calls.append(p);return json.dumps({"success":False,"code":"DRAFT_STRUCTURE_MISMATCH"})
    def forbidden(*a,**k):raise AssertionError("must not request effect")
    result=json.loads(act_live(state,read,act,{"action":"save_word_draft","word_input":PIN},authorize_word_input=forbidden,reserve_word_input=forbidden))
    assert result["code"]=="DRAFT_STRUCTURE_MISMATCH" and len(calls)==1


def test_list_and_cold_read_use_independent_native_receipts_not_model_ids():
    for verb,url,code,transition,out in [
        ("observe_word_draft_listing","https://mp.weixin.qq.com/cgi-bin/appmsg?action=list","DRAFT_LIST_IDENTITY_VERIFIED","attest_listing","SAVE_UNKNOWN"),
        ("verify_word_draft_readback","https://mp.weixin.qq.com/cgi-bin/appmsg?action=edit&isNew=0&appmsgid=1234","DRAFT_COLD_OBSERVATION","attest_readback","DRAFT_SAVED_VERIFIED")]:
        state,read,_,calls=fixture(url=url); calls.clear(); transitions=[]
        def reserve(pin,target,action,*,witness,draft_ref):
            transitions.append((pin,target,action,witness,draft_ref));return {"status":out,"work_ref":WORK}
        def act(p):calls.append(p);return json.dumps({"success":True,"code":code,"document_witness":WITNESS,"draft_ref":"1234"})
        result=json.loads(act_live(state,read,act,{"action":verb,"word_input":PIN},reserve_word_input=reserve))
        assert result["success"] and result["code"]==out and result["draft_ref"]=="1234"
        assert transitions==[(PIN,B,transition,WITNESS,"1234")] and len(calls)==1
        forged=json.loads(act_live(state,read,act,{"action":verb,"word_input":PIN,"draft_ref":"9999"},reserve_word_input=reserve))
        assert not forged["success"] and len(transitions)==1 and len(calls)==1
    assert "error" in json.loads(drive_preview_tool(action="publish",callback=lambda _:None))
