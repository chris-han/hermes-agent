"""Only the official connector's synthetic HTTPS boundary. No credentials or network."""
import hashlib
from io import BytesIO

import pytest
from PIL import Image

from agent import wechat_official as api
from tests.agent import test_wechat_official as official

rig = official.rig
ready = official.ready


def png():
    out = BytesIO()
    Image.new("RGB", (7, 4), "navy").save(out, "PNG")
    return out.getvalue()


def test_cover_bytes_and_explicit_selection_precede_provider(rig):
    store, target, _, live, calls, *_ = rig
    original = ready(rig, "material")
    raw = png()

    def forbidden(*args):
        pytest.fail("invalid selections cannot reserve")

    desired = api.CoverImage("1" * 64, hashlib.sha256(raw).hexdigest(), True)
    for data in (raw + b"unapproved", b"not png", raw[:32], b"", raw + b"x" * 10_000_001):
        altered = api.CoverImage("1" * 64, hashlib.sha256(data).hexdigest(), True)
        for selection in (desired, altered, original.article):
            grant = api.Approval(target, "material", original.pair_revision, selection)
            live[0] = grant
            assert api.material(store, grant, lambda: live[0], data, forbidden)[1] is None
    for purpose in ("draft_only", "check", "reconcile"):
        grant = api.Approval(target, purpose, original.pair_revision, desired)
        assert api.material(store, grant, lambda: grant, raw, forbidden)[1] is None
    assert not calls


@pytest.mark.parametrize("reason", ["ambiguous", "truncated", "changed", "oversized", "not_image", "unstable"])
def test_cover_inventory_cannot_turn_uncertainty_into_add(rig, monkeypatch, reason):
    store, target, _, live, *_ = rig
    rev = ready(rig, "material").pair_revision
    raw = png()
    sha = hashlib.sha256(raw).hexdigest()
    desired = api.CoverImage("1" * 64, sha, True)
    live[0] = api.Approval(target, "material", rev, desired)
    events = []
    requests = []

    def post(route, payload, token=None):
        requests.append(route.value)
        if route == api.Route.TOKEN:
            return {"access_token": "fixture"}
        if route == api.Route.COVER:
            if reason == "not_image":
                return {}
            if reason in ("changed", "unstable"):
                return "f" * 64
            return sha
        assert route == api.Route.IMAGES
        media = ["file1", "file2"] if reason == "ambiguous" else ["file1"]
        if reason == "unstable" and requests.count(route.value) > 1:
            media = ["file3"]
        if reason == "changed" and requests.count(route.value) > 1:
            return {"item": [], "total_count": 0, "item_count": 0}
        total = {"truncated": 2, "oversized": 100000}.get(reason, len(media))
        return {"item": [{"media_id": value} for value in media], "item_count": len(media),
                "total_count": total}

    monkeypatch.setattr(api, "_post", post)
    status, ref = api.material(store, live[0], lambda: live[0], raw, lambda *event: events.append(event))
    assert status not in {"COVER_VERIFIED", "MATERIAL_VERIFIED"} and ref is None
    assert "material/add_material" not in requests and not events
    assert "material/batchget_material" in requests


@pytest.mark.parametrize("cause", ["revoked", "held", "receipt_conflict", "lost"])
def test_image_send_requires_current_grant_and_durable_permit(rig, monkeypatch, cause):
    store, account, _, live, *_ = rig
    rev = ready(rig, "material").pair_revision
    raw = png()
    sha = hashlib.sha256(raw).hexdigest()
    grant = api.Approval(account, "material", rev, api.CoverImage("1" * 64, sha, True))
    live[0] = grant
    events, posts = [], []

    def post(route, payload, token=None):
        if route == api.Route.TOKEN:
            return {"access_token": "fixture"}
        if route == api.Route.COVER:
            return sha
        if route == api.Route.IMAGES:
            rows = [{"media_id": "foreign"}] if posts else []
            return {"item": rows, "item_count": len(rows), "total_count": len(rows)}
        assert route == api.Route.ADD_IMAGE and payload == raw
        posts.append(route)
        if cause == "lost":
            raise TimeoutError
        return {"media_id": "original"}

    def record(action, media):
        events.append((action, media))
        if cause == "revoked":
            live[0] = None
        return dict(status="MATERIAL_UNKNOWN", dispatch=cause != "held")

    monkeypatch.setattr(api, "_post", post)
    assert api.material(store, grant, lambda: live[0], raw, record) == ("MATERIAL_UNKNOWN", None)
    assert len(posts) == int(cause in {"receipt_conflict", "lost"})
    assert events[0] == ("reserve_material", None)
    assert events[1:] == ([("material_added", "original")] if cause == "receipt_conflict" else [])


def test_no_write_when_cold_readback_would_exceed_inventory_budget(rig, monkeypatch):
    store, account, _, live, *_ = rig
    revision = ready(rig, "material").pair_revision
    raw = png()
    image = api.CoverImage("1" * 64, hashlib.sha256(raw).hexdigest(), True)
    live[0] = api.Approval(account, "material", revision, image)
    offsets = []

    def post(route, payload, token=None):
        if route == api.Route.TOKEN:
            return {"access_token": "fixture"}
        if route == api.Route.COVER:
            return "f" * 64
        if route != api.Route.IMAGES:
            pytest.fail("unexpected write")
        start = payload["offset"]
        offsets.append(start)
        rows = [dict(media_id=f"existing_{i}") for i in range(start, start + 20)]
        return {"item": rows, "item_count": 20, "total_count": 200}

    monkeypatch.setattr(api, "_post", post)
    result = api.material(store, live[0], lambda: live[0], raw, lambda *args: pytest.fail("unexpected reservation"))
    assert result == ("UNAVAILABLE", None)
    assert offsets == list(range(0, 200, 20)) * 2
