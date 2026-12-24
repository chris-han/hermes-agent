import json
from agent.desktop_browser_target import BrowserTurnState
from gateway.desktop_browser_turn import act_live
from tools.drive_preview_tool import drive_preview_tool,valid_word_source,ACTIONS

SOURCE={"accountName":"系统之美","artifactSha256":"sha256:"+"a"*64,"byteLength":4,"relativePath":"outbox/article.docx"}
URL="https://mp.weixin.qq.com/cgi-bin/appmsg?action=edit&isNew=1"
B={"session_id":"s1","profile_id":"default","user_selection":1,"window_id":"w","tab_id":"t","guest_id":2,"page_epoch":3}


def fixture(kind="VISIBLE_PANE"):
    state=BrowserTurnState(session_id="s1",generation=1,turn_id="m1",target_kind=kind,live_check=lambda:True)
    assert state.accept_page({"success":True,"url":URL,"binding":B}) is None
    state.mark_inventory()
    calls=[]
    def read(_p):return json.dumps({"success":True,"url":URL,"binding":B})
    def act(p):
        calls.append(p)
        return json.dumps({"success":True,"code":"WORD_INPUT_PIN_READY"})
    return state,read,act,calls


def test_pin_word_requires_exact_scope_and_read_only_action():
    calls=[]
    assert valid_word_source(SOURCE)
    for path in ("../article.docx","C:/article.docx","/article.docx","a\\article.docx","article.pdf"):
        assert not valid_word_source({**SOURCE,"relativePath":path})
    assert "error" in json.loads(drive_preview_tool(action="pin_word",word_source={**SOURCE,"relativePath":"C:/article.docx"},callback=lambda p:calls.append(p)))
    assert "error" in json.loads(drive_preview_tool(action="click",ref="any",word_source=SOURCE,callback=lambda p:calls.append(p)))
    drive_preview_tool(action="pin_word",word_source=SOURCE,callback=lambda p:calls.append(p) or "{}")
    assert calls==[{"action":"pin_word","word_source":SOURCE}]
    state,read,act,calls=fixture()
    result=json.loads(act_live(state,read,act,{"action":"pin_word","word_source":SOURCE}))
    assert result["code"]=="WORD_INPUT_PIN_READY"
    assert calls==[{"action":"pin_word","word_source":SOURCE,"expected_binding":B}]


def test_legacy_or_independent_context_cannot_resolve_hosted_pin():
    for kind in ("NONE","INDEPENDENT"):
        state,read,act,calls=fixture(kind)
        result=json.loads(act_live(state,read,act,{"action":"pin_word","word_source":SOURCE}))
        assert not result["success"] and calls==[]


def test_complete_draft_effect_is_really_disabled_not_just_hidden_in_skill():
    state,read,act,calls=fixture()
    for verb in ("import_word","save_word_draft","publish"):
        assert verb not in ACTIONS
        result=json.loads(drive_preview_tool(action=verb,callback=lambda p:calls.append(p)))
        assert "error" in result and calls==[]
    for verb in ("import_word","save_word_draft"):
        result=json.loads(act_live(state,read,act,{"action":verb}))
        assert result["code"]=="WORD_DRAFT_FLOW_UNQUALIFIED" and calls==[]
