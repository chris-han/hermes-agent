"""Only synthetic inputs. Intercept at HTTPSConnection before any socket."""
import hashlib
import json
from dataclasses import replace

import pytest

from agent import wechat_official as api
from agent.vault_store import PublishingScope, VaultStore


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def rig(tmp_path, monkeypatch):
    store = VaultStore(tmp_path / "private")
    scope = PublishingScope("connection", "default", "actor", "org", "workspace",
                            "wechat-official", "chris-han/semantier-skills/plugins/wechat_article_generation",
                            "0.6.1", "012882c6679cf024d3af7dd11ac4a311c013e44357ca07f46e59b7c554324383", "install")
    app = "wx" + digest("synthetic")[:16]
    secret = digest("fixture")[:32]
    target = api.Account(scope, "official", digest(app), "p_12345678", 1, digest("session"), api._RELEASE, api._ENTRY,
                         "desktop_local", digest("device"), digest("route"))
    article = api.Article("unique", "<p>approved</p>", "media_cover", digest("cover"), digest("source"))
    live = [target]
    calls = []
    replies = []
    class HTTPS:
        def __init__(self, host, **kwargs):
            assert host == "api.weixin.qq.com"
        def set_debuglevel(self, level):
            assert level == 0
        def request(self, method, path, body, headers):
            assert method == "POST"
            calls.append((path.split("?")[0], json.loads(body)))
        def getresponse(self):
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        def close(self):
            pass

    monkeypatch.setattr(api.http.client, "HTTPSConnection", HTTPS)
    return store, target, article, live, calls, replies, app, secret


class Reply:
    def __init__(self, data, status=200):
        self.data, self.status = data, status

    def read(self, limit):
        return json.dumps(self.data).encode()


def test_setup_and_unbound_pair_denied(rig):
    store, account, _, live, calls, _, app, secret = rig
    assert store.set_publishing_pair(account.scope, app, secret) == "set"
    assert api.check(store, api.Approval(account,"check","legacy"), lambda: live[0]).status == "UNAVAILABLE"
    assert not api.bind(store, account, lambda: None, app, secret)
    assert not api.bind(store, account, lambda: account, "wx"+"b"*16, secret)
    assert not calls


class Cover:
    status = 200
    def read(self, limit):
        return b"\xff\xd8\xffsynthetic"


def ready(rig, purpose="draft_only"):
    store, target, article, live, _, _, app, secret = rig
    rev = api.bind(store, target, lambda: api.Approval(target, "bind", ""), app, secret)
    assert rev and store.list_items() == []
    a = replace(article, cover_hash=hashlib.sha256(Cover().read(0)).hexdigest())
    approval = api.Approval(target, purpose, rev, None if purpose == "check" else a)
    live[0] = approval
    return approval


def listing(item=None):
    rows = [] if item is None else [{"media_id": "draft_1", "content": {"news_item": [item]}}]
    return Reply(dict(total_count=len(rows), item_count=len(rows), item=rows))


def token():
    return Reply({"access_token": "synthetic_token"})


@pytest.mark.parametrize("code,status", [(40164, "EGRESS_DENIED"), (48001, "CAPABILITY_DENIED"),
                                         (40125, "INVALID_SECRET"), (45009, "RATE_LIMITED")])
def test_private_errors(rig, code, status, caplog):
    store, _, _, live, calls, replies, app, secret = rig
    a = ready(rig, "check")
    replies.append(Reply(dict(errcode=code, errmsg="invalid ip 8.8.8.8, not in whitelist rid: mock")))
    out = api.check(store, a, lambda: live[0])
    assert out == api.Result(status, "8.8.8.8" if code == 40164 else None)
    assert len(calls) == 1 and secret not in caplog.text and app not in caplog.text


def test_guide_confirms_same_ip_and_rechecks(rig):
    store, _, _, live, _, replies, *_ = rig
    a = ready(rig, "check")
    replies.extend([Reply(dict(errcode=40164, errmsg="invalid ip 8.8.8.8, not in whitelist")) for _ in range(2)])
    observed = []
    def pane(*args):
        observed.append(args)
        return True
    assert api.guide(store, a, lambda: live[0], "1.1.1.1", pane).status == "UNAVAILABLE"
    assert not observed
    assert api.guide(store, a, lambda: live[0], "8.8.8.8", pane).status == "AWAITING_OWNER_RECHECK"
    assert observed == [(a.account, "https://mp.weixin.qq.com", "8.8.8.8")]
    replies.extend([token(), listing()])
    assert api.check(store, a, lambda: live[0]).status == "DRAFT_READ_AVAILABLE"


def test_setup_stale_and_rotated_denied(rig):
    store, target, _, _, calls, _, *_ = rig
    a = ready(rig, "check")
    for value in [target, None, replace(a, purpose="bind"),
                  replace(a, account=replace(target, continuity=digest("switch")))]:
        assert api.check(store, a, lambda: value).status == "UNAVAILABLE"
    ready(rig, "check")
    assert api.check(store, a, lambda: a).status == "UNAVAILABLE"
    assert not calls


class Receipt:
    def __init__(self):
        self.events = []

    def __call__(self, **kw):
        first = not self.events
        self.events.append(kw)
        return dict(dispatch=first, status="DRAFT_SAVED_VERIFIED" if kw["action"] == "api_verified" else "SAVE_UNKNOWN")


def test_one_private_add(rig):
    store, _, _, live, calls, replies, *_ = rig
    a = ready(rig)
    row = a.article.payload()["articles"][0]
    replies.extend([token(), Cover(), listing(), Reply({"media_id": "draft_1"}), listing(row), Reply({"news_item": [row]})])
    owner = Receipt()
    assert api.draft(store, a, lambda: live[0], owner).status == "DRAFT_SAVED_VERIFIED"
    assert [x["action"] for x in owner.events] == ["reserve_api_draft","api_added","api_listed","api_verified"]
    assert [path for path, _ in calls] == ["/cgi-bin/"+name for name in
        ["stable_token","material/get_material","draft/batchget","draft/add","draft/batchget","draft/get"]]
    assert calls[3][1] == {"articles": [row]}
    assert not replies


def test_unknown_no_second_add(rig):
    store, _, _, live, calls, replies, *_ = rig
    a = ready(rig)
    owner = Receipt()
    replies.extend([token(), Cover(), listing(), TimeoutError("private"), token(), Cover(), listing()])
    assert api.draft(store, a, lambda: live[0], owner).status == "SAVE_UNKNOWN"
    assert api.draft(VaultStore(store._base), a, lambda: live[0], owner).status == "RECONCILE_ONLY"
    assert sum(path.endswith("/add") for path, _ in calls) == 1


@pytest.mark.parametrize("reason", ["redirect", "duplicate", "wrong_cover", "wrong_body", "refused_claim"])
def test_closed(rig, reason):
    store, _, _, live, calls, replies, *_ = rig
    a = ready(rig)
    row = a.article.payload()["articles"][0]
    replies.extend([Reply({}, 302) if reason == "redirect" else token(),
                    Reply({}) if reason == "wrong_cover" else Cover(),
                    listing(row if reason == "duplicate" else None),
                    Reply({"media_id": "draft_1"}), listing(row), Reply({"news_item": [dict(row, content="other")]})])
    owner = Receipt()
    if reason == "refused_claim":
        owner.events.append({})
    assert api.draft(store, a, lambda: live[0], owner).status != "DRAFT_SAVED_VERIFIED"
    assert sum(path.endswith("/add") for path, _ in calls) == int(reason == "wrong_body")


def test_session_switch_while_waiting_hides_old_ip(rig):
    store, _, _, live, _, replies, *_ = rig
    a = ready(rig, "check")
    class Switch(Reply):
        def read(self, limit):
            live[0] = None
            return super().read(limit)
    replies.append(Switch(dict(errcode=40164, errmsg="invalid ip 8.8.8.8, not in whitelist")))
    assert api.check(store, a, lambda: live[0]) == api.Result("UNAVAILABLE")


def test_new_grant_cannot_restore_old_pair_or_release(rig):
    store, target, _, _, calls, _, app, secret = rig
    for forged in [replace(target, entry=digest("other")), replace(target, package_ref="a"*40),
                   replace(target, scope=replace(target.scope, version="0.6.0"))]:
        assert not api.bind(store, forged, lambda: api.Approval(forged, "bind", ""), app, secret)
    grant = ready(rig, "check")
    for account in [replace(target, name="different"), replace(target, scope=replace(target.scope, actor="other"))]:
        other = replace(grant, account=account)
        assert api.check(store, other, lambda: other).status == "UNAVAILABLE"
    assert not calls


def test_switch_after_reservation_blocks_dispatch(rig):
    store, _, _, live, calls, replies, *_ = rig
    a = ready(rig)
    replies.extend([token(), Cover(), listing()])
    def switched(**kwargs):
        live[0] = None
        return dict(status="SAVE_UNKNOWN", dispatch=True)
    assert api.draft(store, a, lambda: live[0], switched).status == "SAVE_UNKNOWN"
    assert not any(path.endswith("/add") for path, _ in calls)


def test_reconcile_is_read_only_and_must_match_durable_identity(rig):
    store, _, _, live, calls, replies, *_ = rig
    a = ready(rig, "reconcile")
    row = a.article.payload()["articles"][0]
    def durable(**event):
        assert event["action"] in {"api_listed", "api_verified"}
        if event["draft_ref"] != "sha256:" + digest("draft_1"):
            raise ValueError
        return dict(status="DRAFT_SAVED_VERIFIED" if event["action"] == "api_verified" else "SAVE_UNKNOWN")
    replies.extend([token(), Cover(), listing(row), listing(row), Reply({"news_item":[row]})])
    assert api.draft(store, a, lambda: live[0], durable).status == "DRAFT_SAVED_VERIFIED"
    replies.extend([token(), Cover(), listing(row), listing(row)])
    def lost_ack(**event):
        raise PermissionError
    assert api.draft(store, a, lambda: live[0], lost_ack).status == "SAVE_UNKNOWN"
    assert not any(path.endswith("/add") for path, _ in calls)


def test_private_revocation_invalidates_grant(rig):
    store, _, _, _, calls, _, *_ = rig
    a = ready(rig, "check")
    denied = replace(a, purpose="clear", pair_revision="other")
    assert not api.clear(store, denied, lambda: denied)
    grant = replace(a, purpose="clear")
    assert api.clear(store, grant, lambda: grant)
    assert api.check(store, a, lambda: a).status == "UNAVAILABLE"
    assert not calls


@pytest.mark.parametrize("change", ["clear", "rotate"])
def test_token_refusal_after_local_change_hides_ip(rig, change):
    store, _, _, _, calls, replies, app, secret = rig
    approval = ready(rig, "check")

    class Changed(Reply):
        def read(self, limit):
            if change == "clear":
                revoke = replace(approval, purpose="clear")
                assert api.clear(store, revoke, lambda: revoke)
            else:
                bind = api.Approval(approval.account, "bind", "")
                assert api.bind(store, approval.account, lambda: bind, app, secret) != approval.pair_revision
            return super().read(limit)

    replies.append(Changed(dict(errcode=40164, errmsg="invalid ip 8.8.8.8, not in whitelist")))
    assert api.check(store, approval, lambda: approval) == api.Result("UNAVAILABLE")
    assert [path for path, _ in calls] == ["/cgi-bin/stable_token"]


@pytest.mark.parametrize("phase", ["before", "after"])
def test_guide_rechecks_local_pair_around_pane(rig, phase):
    store, _, _, _, calls, replies, *_ = rig
    approval = ready(rig, "check")
    revoke = replace(approval, purpose="clear")
    shown = []
    observations = []

    def observe():
        observations.append(True)
        if len(observations) == 3 and phase == "before":
            assert api.clear(store, revoke, lambda: revoke)
        return approval

    def pane(*args):
        shown.append(True)
        if phase == "after":
            assert api.clear(store, revoke, lambda: revoke)
        return True

    replies.append(Reply(dict(errcode=40164, errmsg="invalid ip 8.8.8.8, not in whitelist")))
    assert api.guide(store, approval, observe, "8.8.8.8", pane) == api.Result("UNAVAILABLE")
    assert shown == ([True] if phase == "after" else [])
    assert len(calls) == 1


def test_executor_and_route_must_remain_current(rig):
    store, target, _, _, calls, _, *_ = rig
    a = ready(rig, "check")
    for changed in [replace(target, executor="geo_worker"), replace(target, executor_id=digest("other")),
                    replace(target, egress_epoch=digest("other"))]:
        assert api.check(store, a, lambda: replace(a, account=changed)).status == "UNAVAILABLE"
    assert not calls


def test_other_executor_cannot_reuse_local_binding(rig):
    store, account, _, _, calls, _, *_ = rig
    grant = ready(rig, "check")
    for kind in ["browser", "diagnostic", "geo_worker"]:
        other = replace(grant, account=replace(account, executor=kind))
        assert api.check(store, other, lambda: other).status == "UNAVAILABLE"
    assert not calls


def test_egress_switch_during_read_drops_result(rig):
    store, account, _, live, calls, replies, *_ = rig
    a = ready(rig, "check")
    class Switched(Reply):
        def read(self, limit):
            live[0] = replace(a, account=replace(account, egress_epoch=digest("changed")))
            return super().read(limit)
    replies.append(Switched(dict(errcode=40164, errmsg="invalid ip 8.8.8.8, not in whitelist")))
    assert api.check(store, a, lambda: live[0]) == api.Result("UNAVAILABLE")
    assert len(calls) == 1
