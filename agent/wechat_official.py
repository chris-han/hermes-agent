"""Private Social Publishing adapter, never a model tool, IPC handler or network proxy.

Only the existing signed owner can supply live Account/Approval observations,
a same-account cover pin and a fenced Core Work receipt callback. No public
registration. Setup-only snapshots and unbound legacy pairs are insufficient.
"""
from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
import http.client
import ipaddress
import json
import re
import secrets
from urllib.parse import urlencode

from agent.vault_store import PublishingScope, _valid_publishing_pair, _publishing_boundary, _PublishingFailure

_RELEASE = "6a8ae1f583da81b7c81418291507a66aee0e9e05"
_ENTRY = "314aae6b141f2ac5c4146c5e64649bf4e24b468872e98724a9796fb54fc64165"
_TREE = "012882c6679cf024d3af7dd11ac4a311c013e44357ca07f46e59b7c554324383"
_HEX = re.compile("[0-9a-f]{64}")
_MEDIA = re.compile("[A-Za-z0-9_-]{1,256}")
_LIMIT = 4 * 1024 * 1024
_IMAGE_LIMIT = 10_000_000


class Route(StrEnum):
    TOKEN = "stable_token"
    COVER = "material/get_material"
    IMAGES = "material/batchget_material"
    ADD_IMAGE = "material/add_material"
    LIST = "draft/batchget"
    ADD = "draft/add"
    GET = "draft/get"


@dataclass(frozen=True, repr=False)
class Account:
    scope: PublishingScope
    name: str
    app_digest: str
    project: str
    revision: int
    continuity: str
    package_ref: str
    entry: str
    # Resolved from the protected execution lease. Never from pane/network hints.
    executor: str
    executor_id: str
    egress_epoch: str

    def valid(self):
        return (type(self.scope) is PublishingScope and self.scope.valid()
                and self.scope.adapter == "chris-han/semantier-skills/plugins/wechat_article_generation"
                and self.scope.version == "0.6.1" and self.scope.tree == _TREE
                and self.package_ref == _RELEASE and self.entry == _ENTRY and self.scope.profile == "default"
                and type(self.name) is str and self.name.isprintable()
                and 0 < len(self.name) <= 128 and self.name.strip() == self.name
                and type(self.revision) is int and 0 < self.revision < 2**53
                and re.fullmatch("p_[0-9a-f]{8}", self.project)
                and self.executor in ("desktop_local", "geo_worker")
                and all(_HEX.fullmatch(x) for x in (
                    self.app_digest, self.entry, self.continuity, self.executor_id, self.egress_epoch)))

    def partition(self):
        return {**vars(self.scope), "official_account": self.name, "app_digest": self.app_digest,
                "package_ref": self.package_ref, "entry": self.entry,
                "executor": self.executor, "executor_id": self.executor_id}


@dataclass(frozen=True, repr=False)
class Article:
    title: str
    content: str
    cover_id: str
    cover_hash: str
    source_hash: str

    def payload(self):
        if not (self.title.strip() and len(self.title) <= 64 and self.content.strip()
                and len(self.content.encode()) <= 1_000_000 and _MEDIA.fullmatch(self.cover_id)
                and _HEX.fullmatch(self.cover_hash) and _HEX.fullmatch(self.source_hash)):
            raise ValueError
        return {"articles": [dict(title=self.title, content=self.content, thumb_media_id=self.cover_id)]}


@dataclass(frozen=True, repr=False)
class CoverImage:
    """One approved Project PNG, scoped to the article. Matching is the default."""
    source_hash: str
    cover_hash: str
    upload_if_missing: bool = False

    def valid(self):
        return (type(self.upload_if_missing) is bool and
                all(type(x) is str and _HEX.fullmatch(x) for x in (self.source_hash, self.cover_hash)))


@dataclass(frozen=True, repr=False)
class Approval:
    account: Account
    purpose: str
    pair_revision: str
    article: Article | CoverImage | None = None


@dataclass(frozen=True)
class Result:
    status: str
    address: str | None = None


def _digest(raw):
    return sha256(raw).hexdigest()


def _encode(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def _require(condition):
    if not condition:
        raise PermissionError


def _fresh(expected, observe):
    actual = observe()
    _require(type(actual) is Approval and actual == expected and expected.account.valid())


def bind(store, account, observe, app_id, secret):
    """Manual owner only. Require independently confirmed account/AppID, never upgrade legacy rows."""
    try:
        with _publishing_boundary():
            pair = dict(app_id=app_id, app_secret=secret)
            _require(_valid_publishing_pair(pair) and _digest(app_id.encode()) == account.app_digest)
            _require(type(account) is Account and account.valid())
            expected = Approval(account, "bind", "")
            _fresh(expected, observe)
            return store._bind_official_pair(account.partition(), pair, lambda: _fresh(expected, observe))
    except _PublishingFailure:
        return None


def clear(store, approval, observe):
    """Revoke one exact account revision. Never erase other scopes or legacy rows."""
    try:
        with _publishing_boundary():
            _require(type(approval) is Approval and approval.purpose == "clear"
                     and approval.article is None and approval.pair_revision)
            _fresh(approval, observe)
            return store._bind_official_pair(
                approval.account.partition(), None, lambda: _fresh(approval, observe),
                clear_revision=approval.pair_revision,
            ) is True
    except _PublishingFailure:
        return False


def _unique(entries):
    obj = dict(entries)
    _require(len(obj) == len(entries))
    return obj


def _image_body(data):
    boundary = secrets.token_hex(24)
    head = (f'--{boundary}\r\nContent-Disposition: form-data; name="media"; filename="cover.png"\r\n'
            'Content-Type: image/png\r\n\r\n')
    return head.encode() + data + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def _post(route, payload, token=None):
    _require(type(route) is Route and (route == Route.TOKEN) == (token is None))
    path = "/cgi-bin/" + route.value
    if token is not None:
        path += "?" + urlencode({"access_token": token})
    if route == Route.ADD_IMAGE:
        path += "&type=image"
        body, content_type = _image_body(payload)
    else:
        body, content_type = _encode(payload), "application/json"
    # No redirects, retries, environment proxy, request logging or arbitrary destination.
    conn = http.client.HTTPSConnection("api.weixin.qq.com", timeout=12)
    try:
        conn.set_debuglevel(0)
        conn.request("POST", path, body, {"Content-Type": content_type})
        response = conn.getresponse()
        _require(response.status == 200)
        limit = _IMAGE_LIMIT if route == Route.COVER else _LIMIT
        data = response.read(limit + 1)
        _require(0 < len(data) <= limit)
        if route == Route.COVER and data.startswith((b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n")):
            return _digest(data)
        obj = json.loads(data.decode(), object_pairs_hook=_unique)
        _require(type(obj) is dict and type(obj.get("errcode", 0)) is int)
        if obj.get("errcode"):
            raise _Denied(_diagnostic(obj))
        return obj
    finally:
        conn.close()


class _Denied(Exception):
    pass


def _closed(exc):
    # Never log an owner exception. HTTP diagnostics have already been reduced.
    cause = exc.__cause__
    if type(cause) is _Denied and len(cause.args) == 1 and type(cause.args[0]) is Result:
        return cause.args[0]
    return Result("UNAVAILABLE")


def _diagnostic(obj):
    code = obj["errcode"]
    if code != 40164:
        return Result({40013: "INVALID_APP_ID", 40125: "INVALID_SECRET", 48001: "CAPABILITY_DENIED",
                       45009: "RATE_LIMITED", 40014: "TOKEN_INVALID", 42001: "TOKEN_EXPIRED",
                       40007: "COVER_UNAVAILABLE"}.get(code, "UNAVAILABLE"))
    message = obj.get("errmsg")
    denied = Result("EGRESS_DENIED")
    if type(message) is not str or len(message) > 512:
        return denied
    match = re.fullmatch(r"invalid ip ([0-9a-fA-F:.]+)(?: ipv6 ([0-9a-fA-F:.]+))?,? not in whitelist"
                         r"(?: rid: ?[a-zA-Z0-9_-]+)?", message)
    if match:
        try:
            ip = ipaddress.ip_address(match[1])
            if match[2] and ipaddress.IPv6Address(match[2]).ipv4_mapped != ip:
                return denied
            if ip.is_global and not ip.is_multicast and not ip.is_reserved:
                return Result("EGRESS_DENIED", str(ip))
        except ValueError:
            pass
    return denied


def _current_pair(store, approval, observe, *, issue=False):
    _fresh(approval, observe)
    return store._official_pair_current(approval.account.partition(), approval.pair_revision, issue=issue)


def _session(store, approval, observe):
    def current(*, issue=False):
        return _current_pair(store, approval, observe, issue=issue)

    try:
        response = current(issue=True)
    finally:
        current()
    token = response["access_token"]
    _require(type(token) is str and 0 < len(token) <= 2048 and token.isascii() and token.isprintable())

    def request(route, payload):
        if route in (Route.IMAGES, Route.ADD_IMAGE):
            image = approval.article
            _require(approval.purpose == "material" and type(image) is CoverImage and image.valid())
            if route == Route.ADD_IMAGE:
                _require(image.upload_if_missing is True and _digest(payload) == image.cover_hash)
        current()
        try:
            result = _post(route, payload, token)
        finally:
            current()
        return result
    return request


def check(store, approval, observe):
    """Only a successful draft list read proves read capability. Never grant a write."""
    try:
        with _publishing_boundary():
            _require(type(approval) is Approval and approval.purpose == "check" and approval.article is None)
            request = _session(store, approval, observe)
            _page(request, 0)
            return Result("DRAFT_READ_AVAILABLE")
    except _PublishingFailure as exc:
        return _closed(exc)


def guide(store, approval, observe, expected_ip, show_existing_pane):
    """Native owner supplies the already leased, identity-checked guest. No edit or submit."""
    try:
        with _publishing_boundary():
            blocked = check(store, approval, observe)
            _require(blocked.status == "EGRESS_DENIED" and blocked.address and blocked.address == expected_ip)
            _current_pair(store, approval, observe)
            try:
                _require(show_existing_pane(approval.account, "https://mp.weixin.qq.com", blocked.address) is True)
            finally:
                _current_pair(store, approval, observe)
            return Result("AWAITING_OWNER_RECHECK")
    except _PublishingFailure:
        return Result("UNAVAILABLE")


def _approved_png(approval, data):
    from io import BytesIO

    from PIL import Image

    _require(type(approval) is Approval and approval.purpose == "material")
    image = approval.article
    _require(type(image) is CoverImage and image.valid())
    _require(type(data) is bytes and 0 < len(data) <= _IMAGE_LIMIT and _digest(data) == image.cover_hash)
    _require(data.endswith(bytes.fromhex("0000000049454e44ae426082")))
    with Image.open(BytesIO(data), formats=["PNG"]) as png:
        _require(not png.is_animated and png.width * png.height <= 16_000_000)
        png.verify()
    with Image.open(BytesIO(data), formats=["PNG"]) as png:
        png.load()
    return image


def _image_ids(request):
    ids = []
    total = None
    while True:
        page = request(Route.IMAGES, {"type": "image", "offset": len(ids), "count": 20})
        size, count, rows = page["total_count"], page["item_count"], page["item"]
        _require(type(size) is int and 0 <= size <= 200 and (total is None or size == total))
        total = size
        _require(type(count) is int and type(rows) is list and count == len(rows) == min(20, size - len(ids)))
        for row in rows:
            media = row["media_id"]
            _require(type(media) is str and _MEDIA.fullmatch(media) and media not in ids)
            ids.append(media)
        if len(ids) == total:
            return ids


def _image_match(request, digest):
    # Names and provider URLs are not identity. A partial or changing inventory cannot prove absence.
    ids = _image_ids(request)
    matches = []
    for media in ids:
        actual = request(Route.COVER, {"media_id": media})
        _require(type(actual) is str and _HEX.fullmatch(actual))
        if actual == digest:
            matches.append(media)
    _require(len(matches) <= 1 and _image_ids(request) == ids)
    # An add at capacity could not be reconciled through the same bounded listing.
    _require(matches or len(ids) < 200)
    return matches[0] if matches else None


def material(store, approval, observe, data, record):
    """No retries. One fenced private add, followed by independent inventory and byte readback."""
    uncertain = False
    try:
        with _publishing_boundary():
            image = _approved_png(approval, data)
            request = _session(store, approval, observe)
            media = _image_match(request, image.cover_hash)
            if media is None:
                if not image.upload_if_missing:
                    return "COVER_UNAVAILABLE", None
                uncertain = True
                claim = record("reserve_material", None)
                _require(claim["dispatch"] is True and claim["status"] == "MATERIAL_UNKNOWN")
                media = request(Route.ADD_IMAGE, data)["media_id"]
                _require(type(media) is str and _MEDIA.fullmatch(media))
                record("material_added", media)
                _require(_image_match(request, image.cover_hash) == media)
            record("material_listed", media)
            _require(request(Route.COVER, {"media_id": media}) == image.cover_hash)
            proof = record("material_verified", media)
            if uncertain or proof is not None:
                _require(proof["status"] == "MATERIAL_VERIFIED")
            _fresh(approval, observe)
            return "COVER_VERIFIED", media
    except _PublishingFailure as exc:
        return ("MATERIAL_UNKNOWN" if uncertain else _closed(exc).status), None


def _page(request, offset):
    page = request(Route.LIST, {"offset": offset, "count": 20, "no_content": 0})
    total, count, rows = page["total_count"], page["item_count"], page["item"]
    _require(type(total) is int and 0 <= total <= 200 and type(count) is int
             and type(rows) is list and len(rows) == count == min(20, total - offset))
    return total, rows


def _matches(request, title):
    seen, matches = set(), []
    total, rows = _page(request, 0)
    while True:
        for row in rows:
            media = row["media_id"]
            _require(_MEDIA.fullmatch(media) and media not in seen)
            seen.add(media)
            articles = row["content"]["news_item"]
            _require(type(articles) is list and articles)
            for item in articles:
                _require(type(item["title"]) is str)
                if item["title"] == title:
                    matches.append(media)
        if len(seen) == total:
            return matches
        latest, rows = _page(request, len(seen))
        _require(latest == total)


def _pin(account, article):
    return dict(account=account.name, source="sha256:" + article.source_hash,
                body="sha256:" + _digest(_encode(article.payload())), cover="sha256:" + article.cover_hash,
                project=account.project, revision=account.revision)


def _target(approval):
    account = approval.account
    return "sha256:" + _digest(_encode([account.partition(), account.egress_epoch, approval.pair_revision]))


def _record(owner, approval, observe, action, media=None):
    _fresh(approval, observe)
    account = approval.account
    pin = _pin(account, approval.article)
    ref = "sha256:" + _digest(media.encode()) if media else None
    result = owner(pin=pin, action=action, target=_target(approval), witness=pin["body"], draft_ref=ref)
    _fresh(approval, observe)
    return result


def _verify(request, approval, observe, owner, media):
    article = approval.article
    _require(_matches(request, article.title) == [media])
    _record(owner, approval, observe, "api_listed", media)
    rows = request(Route.GET, {"media_id": media})["news_item"]
    _require(type(rows) is list and len(rows) == 1 and rows[0].get("article_type", "news") == "news")
    _require(rows[0].get("is_deleted", 0) == 0 and all(
        rows[0].get(k) == v for k, v in article.payload()["articles"][0].items()))
    result = _record(owner, approval, observe, "api_verified", media)
    _require(result["status"] == "DRAFT_SAVED_VERIFIED")
    return Result("DRAFT_SAVED_VERIFIED")


def draft(store, approval, observe, owner):
    """Trusted local owner only. Lost add acknowledgments never infer an ID from title alone."""
    uncertain = False
    try:
        with _publishing_boundary():
            _require(type(approval) is Approval and approval.purpose in ("draft_only", "reconcile"))
            article = approval.article
            _require(type(article) is Article)
            payload = article.payload()
            request = _session(store, approval, observe)
            _require(request(Route.COVER, {"media_id": article.cover_id}) == article.cover_hash)
            matches = _matches(request, article.title)
            if approval.purpose == "reconcile":
                uncertain = True
                _require(len(matches) == 1)
                return _verify(request, approval, observe, owner, matches[0])
            if matches:
                return Result("RECONCILE_ONLY")
            uncertain = True
            claim = _record(owner, approval, observe, "reserve_api_draft")
            if claim["dispatch"] is not True or claim["status"] != "SAVE_UNKNOWN":
                return Result("RECONCILE_ONLY")
            media = request(Route.ADD, payload)["media_id"]
            _require(_MEDIA.fullmatch(media))
            _record(owner, approval, observe, "api_added", media)
            return _verify(request, approval, observe, owner, media)
    except _PublishingFailure as exc:
        return Result("SAVE_UNKNOWN") if uncertain else _closed(exc)
