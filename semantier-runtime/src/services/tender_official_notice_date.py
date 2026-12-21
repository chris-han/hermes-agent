"""Resolve an exact, dated official amendment and its attached DOCX.

This is evidence of the publisher's calendar day and the exact amended wording.
It is not the creation date or a publication of the local review draft.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse
import re

from services import tender_zhejiang_notice as zhejiang
from eos.legal_source_acquisition import OfficialSourceAcquisitionAdapter
from semantier.knowledge_feature_packs.canonical_source_ir_adapter import adapt_docx_bytes

_DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
_CCGP = "www.ccgp.gov.cn"
_ATTACHMENT_HOSTS = (_CCGP, "zcy-gov-open-doc.oss-cn-north-2-gov-1.aliyuncs.com")
_NOTICE_PATH = re.compile(r"/cggg/(?:dfgg|zygg)/(gkzb|gzgg|zbgg)/\d{6}/t\d{8}_\d+\.htm")
_PROJECT = re.compile(r"(?:[一二三四五六七八九十]+、\s*)?(?:原公告的采购项目编号|项目编号|采购项目编号)\s*[:：]\s*([A-Za-z0-9][A-Za-z0-9_.-]{5,119})")
_ISSUE_META = re.compile(r"(\d{4}-\d{2}-\d{2})\s+([0-2]\d:[0-5]\d)(?::[0-5]\d)?")
_ISSUE_LABEL = re.compile(r"(\d{4})年(\d{2})月(\d{2})日\s+([0-2]\d:[0-5]\d)(?::[0-5]\d)?")
_NOTICE_LIMIT = 2_000_000
_ATTACHMENT_LIMIT = 20_000_000


def digest(raw: bytes) -> str:
    return "sha256:" + sha256(raw).hexdigest()


def _validate_url(uri: str, hosts: tuple[str, ...]) -> str:
    try:
        parsed = urlparse(uri)
        if (parsed.scheme == "https" and parsed.hostname in hosts
                and parsed.netloc == parsed.hostname and not parsed.params
                and not parsed.query and not parsed.fragment
                and not re.search(r"[\s\\\x00-\x1f\x7f]", unquote(parsed.path))
                and not any(piece in {".", ".."} for piece in unquote(parsed.path).split("/"))):
            return parsed.path
    except ValueError:
        pass
    raise ValueError("OFFICIAL_TENDER_SOURCE_URL_INVALID")


def _notice_kind(uri: str) -> str:
    match = _NOTICE_PATH.fullmatch(_validate_url(uri, (_CCGP,)))
    if not match:
        raise ValueError("OFFICIAL_TENDER_NOTICE_REQUIRED")
    return match[1]


def _attachment_path(uri: str) -> str:
    path = _validate_url(uri, _ATTACHMENT_HOSTS)
    if not path.lower().endswith(".docx"):
        raise ValueError("OFFICIAL_TENDER_DOCX_ATTACHMENT_REQUIRED")
    return path


@dataclass(frozen=True)
class OfficialAmendment:
    project_id: str
    published_day: str
    attachment_uri: str


def _day(metadata: str, heading: str) -> str:
    meta, visible = _ISSUE_META.fullmatch(metadata), _ISSUE_LABEL.fullmatch(heading)
    if not meta or not visible:
        raise ValueError("OFFICIAL_TENDER_PUBLICATION_DATE_UNKNOWN")
    year, month, day, clock = visible.groups()
    try:
        shown = date(int(year), int(month), int(day)).isoformat()
        published = date.fromisoformat(meta[1]).isoformat()
    except ValueError:
        raise ValueError("OFFICIAL_TENDER_PUBLICATION_DATE_UNKNOWN") from None
    if (shown, clock) != (published, meta[2]) or int(clock[:2]) > 23:
        raise ValueError("OFFICIAL_TENDER_PUBLICATION_DATE_CONFLICT")
    return published


class _NoticeFields(HTMLParser):
    """Only recognized publisher fields; other timestamps and labels are ignored."""
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.meta, self.headings, self.project_rows, self.links = [], [], [], []
        self.in_head = self.in_body = False
        self.paragraph = None
        self.tc = self.first_span = False
        self.span_seen = 0
        self.heading = []

    def handle_starttag(self, tag, attrs):
        attr = dict(attrs)
        if tag == "head":
            self.in_head = True
        elif tag == "body":
            self.in_body = True
        elif tag == "meta" and self.in_head and (attr.get("name") or "").casefold() == "pubdate":
            self.meta.append((attr.get("content") or "").strip())
        elif tag == "a" and self.in_body:
            self.links.append(attr.get("href"))
        elif tag == "p" and self.in_body:
            self.paragraph = []
            self.tc = "tc" in (attr.get("class") or "").split()
            self.first_span = False
            self.span_seen = 0
            self.heading = []
        elif tag == "span" and self.tc:
            self.span_seen += 1
            self.first_span = self.span_seen == 1

    def handle_endtag(self, tag):
        if tag == "head":
            self.in_head = False
        elif tag == "body":
            self.in_body = False
        elif tag == "span" and self.tc:
            self.first_span = False
        elif tag == "p" and self.paragraph is not None:
            text = "".join(self.paragraph).strip()
            if self.tc and "来源" in text:
                self.headings.append("".join(self.heading).strip())
            match = _PROJECT.fullmatch(text)
            if match:
                self.project_rows.append(match[1])
            self.paragraph = None
            self.tc = self.first_span = False

    def handle_data(self, data):
        if self.paragraph is not None:
            self.paragraph.append(data)
            if self.first_span:
                self.heading.append(data)


def _parse_notice(*, notice_uri: str, attachment_uri: str, notice: bytes, roles: set[str]):
    if _notice_kind(notice_uri) not in roles:
        raise ValueError("OFFICIAL_TENDER_NOTICE_ROLE_MISMATCH")
    _attachment_path(attachment_uri)
    if not 0 < len(notice) <= _NOTICE_LIMIT:
        raise ValueError("OFFICIAL_TENDER_NOTICE_SIZE_INVALID")
    try:
        # Decode strictly; do not silently alter publication or project text.
        page = _NoticeFields()
        page.feed(notice.decode("utf-8-sig"))
        page.close()
    except ValueError as exc:
        raise ValueError("OFFICIAL_TENDER_NOTICE_INVALID") from exc
    candidates, dates, headings = page.project_rows, page.meta, page.headings
    if len(candidates) != 1:
        raise ValueError("OFFICIAL_TENDER_NOTICE_PROJECT_AMBIGUOUS")
    if page.links.count(attachment_uri) != 1:
        raise ValueError("OFFICIAL_TENDER_ATTACHMENT_LINK_MISMATCH")
    if roles == {"gzgg"}:
        if len(dates) != 1 or len(headings) != 1:
            raise ValueError("OFFICIAL_TENDER_PUBLICATION_DATE_AMBIGUOUS")
        return OfficialAmendment(candidates[0], _day(dates[0], headings[0]), attachment_uri)
    # An award page may host the original file, but its date is never used.
    return candidates[0]


def parse_official_amendment(*, notice_uri: str, attachment_uri: str, notice: bytes) -> OfficialAmendment:
    return _parse_notice(notice_uri=notice_uri, attachment_uri=attachment_uri, notice=notice, roles={"gzgg"})


def verify_amendment_attachment(*, amendment: OfficialAmendment, attachment: bytes, exact_quote: str) -> None:
    """Verify the exact evaluated occurrence in the publisher's dated attachment."""
    _verify_attachment(project_id=amendment.project_id, attachment=attachment, exact_quote=exact_quote)


def _verify_attachment(*, project_id: str, attachment: bytes, exact_quote: str) -> None:
    if not 0 < len(attachment) <= _ATTACHMENT_LIMIT:
        raise ValueError("OFFICIAL_TENDER_ATTACHMENT_SIZE_INVALID")
    try:
        document = adapt_docx_bytes(attachment, source_identity_ref="ccgp-attachment:" + digest(attachment))
    except (ValueError, OSError) as exc:
        raise ValueError("OFFICIAL_TENDER_ATTACHMENT_INVALID") from exc
    blocks = [block.content for block in document.blocks if isinstance(block.content, str)]
    projects = {m[1] for text in blocks if (m := _PROJECT.fullmatch(text.strip()))}
    if projects != {project_id}:
        raise ValueError("OFFICIAL_TENDER_ATTACHMENT_PROJECT_MISMATCH")
    if not exact_quote.strip() or sum(text.count(exact_quote) for text in blocks) != 1:
        raise ValueError("OFFICIAL_TENDER_ATTACHMENT_OCCURRENCE_MISMATCH")


def acquire_official_tender_source(*, notice_uri: str, attachment_uri: str, exact_quote: str, amendment: bool):
    """Read an exact public publisher page and one verified direct attachment."""
    _attachment_path(attachment_uri)
    if notice_uri.startswith(zhejiang.DETAIL):
        zhejiang.article_id(notice_uri)
        notice = OfficialSourceAcquisitionAdapter(
            official_domain_allowlist=[zhejiang.HOST], mime_allowlist=["application/json"],
            max_artifact_bytes=_NOTICE_LIMIT, max_redirects=0, timeout_seconds=10,
        ).fetch(notice_uri)
        if notice.uri != notice_uri:
            raise ValueError("OFFICIAL_TENDER_NOTICE_ORIGIN_CHANGED")
        project, _, _, day = zhejiang.notice(notice_uri, attachment_uri, notice.content, amendment=amendment)
        observed = OfficialAmendment(project, day, attachment_uri) if amendment else project
    else:
        roles = {"gzgg"} if amendment else {"gkzb", "zbgg"}
        if _notice_kind(notice_uri) not in roles:
            raise ValueError("OFFICIAL_TENDER_NOTICE_ROLE_MISMATCH")
        notice = OfficialSourceAcquisitionAdapter(
            official_domain_allowlist=[_CCGP], mime_allowlist=["text/html"],
            max_artifact_bytes=_NOTICE_LIMIT, max_redirects=0, timeout_seconds=10,
        ).fetch(notice_uri)
        if notice.uri != notice_uri:
            raise ValueError("OFFICIAL_TENDER_NOTICE_ORIGIN_CHANGED")
        observed = _parse_notice(notice_uri=notice_uri, attachment_uri=attachment_uri, notice=notice.content, roles=roles)
    attachment = OfficialSourceAcquisitionAdapter(
        official_domain_allowlist=list(_ATTACHMENT_HOSTS), mime_allowlist=[_DOCX, "application/octet-stream"],
        max_artifact_bytes=_ATTACHMENT_LIMIT, max_redirects=0, timeout_seconds=15,
    ).fetch(attachment_uri)
    if attachment.uri != attachment_uri:
        raise ValueError("OFFICIAL_TENDER_ATTACHMENT_ORIGIN_CHANGED")
    if notice_uri.startswith(zhejiang.DETAIL) and amendment:
        # This appendix is authenticated as a before/after pair during replay.
        return observed, notice.content, attachment.content
    project_id = observed.project_id if amendment else observed
    _verify_attachment(project_id=project_id, attachment=attachment.content, exact_quote=exact_quote)
    return observed, notice.content, attachment.content


def replay_official_tender_pair(*, urls: tuple[str, str, str, str], sources: tuple[bytes, bytes, bytes, bytes],
                                previous: str, proposed: str) -> OfficialAmendment:
    """Replay the original occurrence and dated changed occurrence in the same official project."""
    if any(uri.startswith(zhejiang.DETAIL) for uri in urls[::2]):
        for uri in urls[1::2]:
            _attachment_path(uri)
        if (previous == proposed or urls[1] == urls[3] or sources[1] == sources[3]
                or any(not 0 < len(raw) <= _NOTICE_LIMIT for raw in sources[::2])
                or not 0 < len(sources[3]) <= _ATTACHMENT_LIMIT):
            raise ValueError("OFFICIAL_TENDER_CHANGED_OCCURRENCE_REQUIRED")
        project, day = zhejiang.verify_pair(urls, sources, previous, proposed)
        _verify_attachment(project_id=project, attachment=sources[1], exact_quote=previous)
        return OfficialAmendment(project, day, urls[3])
    original_notice, original_docx, amended_notice, amended_docx = urls
    prior_notice, prior_docx, following_notice, following_docx = sources
    project = _parse_notice(notice_uri=original_notice, attachment_uri=original_docx,
                            notice=prior_notice, roles={"gkzb", "zbgg"})
    amended = parse_official_amendment(notice_uri=amended_notice, attachment_uri=amended_docx,
                                      notice=following_notice)
    if amended.project_id != project:
        raise ValueError("OFFICIAL_TENDER_NOTICE_PROJECT_MISMATCH")
    if prior_docx == following_docx or previous == proposed:
        raise ValueError("OFFICIAL_TENDER_CHANGED_OCCURRENCE_REQUIRED")
    _verify_attachment(project_id=project, attachment=prior_docx, exact_quote=previous)
    verify_amendment_attachment(amendment=amended, attachment=following_docx, exact_quote=proposed)
    return amended


def _owner_bytes(service, ctx, pins, hashes):
    from storage.workspace_artifact_blob_store import WorkspaceArtifactBlobStore

    blobs = WorkspaceArtifactBlobStore(ctx=ctx, max_bytes=service._artifacts._max_bytes)
    chunks = []
    for pin, expected in zip(pins, hashes, strict=True):
        artifact = service._artifacts.resolve(ctx=ctx, artifact_pin=pin)
        if artifact.content_hash != expected:
            raise ValueError("OFFICIAL_TENDER_CUSTODY_HASH_MISMATCH")
        with blobs.exact_get(byte_owner_ref=artifact.byte_owner_ref, expected_hash=expected,
                             expected_size=artifact.byte_size) as stream:
            chunks.append(stream.read())
    return tuple(chunks)


def verify_owner_binding(service, ctx, *, binding, prepared, identity, occurrence, proposal):
    """Validate the exact signed derivative and its replayable publisher evidence."""
    from contracts.tender_document_date_observation import TenderOfficialNoticeDateBindingV1

    binding = TenderOfficialNoticeDateBindingV1.model_validate(binding.model_dump(mode="json"))
    proof_scope = (binding.organization_id, binding.workspace_id, binding.session_ref, binding.actor_id)
    if proof_scope != (ctx.organization_id, ctx.workspace_id, service._session, ctx.user_id):
        raise PermissionError("OFFICIAL_TENDER_DATE_BINDING_SCOPE_MISMATCH")
    if ((binding.draft_source_ref, binding.draft_source_hash, binding.draft_artifact,
         binding.draft_preparation.artifact_ref, binding.draft_preparation.artifact_hash,
         binding.draft_preparation_revision, binding.canonical_source_ir, binding.quote_hash) !=
            (identity.source_identity_ref, identity.source_hash, prepared.artifact_pin,
             prepared.preparation_ref, prepared.preparation_hash, prepared.revision, prepared.canonical_source_ir_pin,
             digest(occurrence.encode())) or binding.proposal_record != proposal.pin()
            or binding.target_artifact != proposal.target_artifact_pin
            or binding.target_preparation != proposal.preparation_pin
            or occurrence != proposal.proposed_replacement):
        raise ValueError("OFFICIAL_TENDER_DATE_BINDING_TARGET_MISMATCH")
    if binding.publisher_urls[0].startswith(zhejiang.DETAIL) and binding.publisher_hashes[1] != proposal.source_hash:
        raise ValueError("OFFICIAL_TENDER_ORIGINAL_PIN_MISMATCH")
    amended = replay_official_tender_pair(urls=binding.publisher_urls,
        sources=_owner_bytes(service, ctx, binding.publisher_artifacts, binding.publisher_hashes),
        previous=proposal.exact_quote, proposed=occurrence)
    if (amended.project_id, amended.published_day) != (binding.project_id, binding.publication_day.isoformat()):
        raise ValueError("OFFICIAL_TENDER_DATE_BINDING_REPLAY_MISMATCH")
    return binding


def capture_owner_binding(service, *, ctx, draft_artifact_pin, draft_preparation_pin, publisher_urls, project_id, **inputs):
    """Capture exact official issue evidence at the existing signed draft owner; never apply."""
    from contracts.ontology_workbench_context import UploadWorkspaceArtifactCommandV1
    from contracts.tender_document_date_observation import TenderOfficialNoticeDateBindingV1
    from io import BytesIO

    def current():
        return service._current_draft_proposal(ctx=ctx, **inputs)

    _, target, proposal = current()
    staged = service.prepare_exact_draft_successor(ctx=ctx, **inputs)
    if (draft_artifact_pin, draft_preparation_pin) != (staged["draft_artifact_pin"], staged["draft_preparation_pin"]):
        raise ValueError("OFFICIAL_TENDER_STALE_DRAFT")
    prepared = service._preparation.resolve(ctx=ctx, artifact_pin=draft_artifact_pin,
                                            preparation_pin=draft_preparation_pin, purpose="RUNTIME_TARGET")
    identity, document = service._preparation.resolve_runtime_target(ctx=ctx, artifact_pin=draft_artifact_pin,
                                                                    preparation_pin=draft_preparation_pin)
    quote = proposal.proposed_replacement
    service._successor_item(target, proposal, identity, document, prepared)
    retained = verified_binding_for_target(service, ctx, prepared=prepared, identity=identity,
                                            occurrence=quote, proposal=proposal)
    if retained is not None:
        if (retained.project_id, retained.publisher_urls) != (project_id, publisher_urls):
            raise ValueError("OFFICIAL_TENDER_DATE_BINDING_CONFLICT")
        current()
        return {"official_notice_date_binding": retained.pin(), "project_id": project_id,
                "publication_day": retained.publication_day, "target_effect": "NONE"}
    original, original_notice, original_attachment = acquire_official_tender_source(
        notice_uri=publisher_urls[0], attachment_uri=publisher_urls[1], exact_quote=proposal.exact_quote, amendment=False)
    if publisher_urls[0].startswith(zhejiang.DETAIL) and digest(original_attachment) != proposal.source_hash:
        raise ValueError("OFFICIAL_TENDER_ORIGINAL_PIN_MISMATCH")
    if original != project_id:
        raise ValueError("OFFICIAL_TENDER_NOTICE_PROJECT_MISMATCH")
    amended, amendment_notice, amendment_attachment = acquire_official_tender_source(
        notice_uri=publisher_urls[2], attachment_uri=publisher_urls[3], exact_quote=quote, amendment=True)
    if amended.project_id != original or original_attachment == amendment_attachment:
        raise ValueError("OFFICIAL_TENDER_NOTICE_PROJECT_MISMATCH")
    provincial = publisher_urls[0].startswith(zhejiang.DETAIL)
    if provincial or publisher_urls[2].startswith(zhejiang.DETAIL):
        replay_official_tender_pair(urls=publisher_urls,
            sources=(original_notice, original_attachment, amendment_notice, amendment_attachment),
            previous=proposal.exact_quote, proposed=quote)
    notice_suffix, notice_type = (".txt", "text/plain") if provincial else (".html", "text/html")
    pins, hashes = [], []
    for i, raw in enumerate((original_notice, original_attachment, amendment_notice, amendment_attachment)):
        current()
        projection = service._artifacts.list(ctx=ctx)
        source_hash = digest(raw)
        name = "official-tender-" + source_hash[7:] + (".docx" if i % 2 else notice_suffix)
        existing = [entry.artifact for entry in projection.artifacts if entry.access_state == "AVAILABLE"
                    and entry.artifact.original_name == name and entry.artifact.content_hash == source_hash]
        if len(existing) > 1:
            raise ValueError("OFFICIAL_TENDER_SOURCE_CUSTODY_AMBIGUOUS")
        if existing:
            from contracts.artifact_pin import ArtifactPinV1

            artifact = existing[0]
            pin = ArtifactPinV1(artifact_kind="workspace_artifact", artifact_ref=artifact.artifact_ref,
                                artifact_hash=artifact.artifact_hash)
        else:
            request = "tender-official-notice:" + source_hash[7:]
            pin = service._artifacts.upload(ctx=ctx, command=UploadWorkspaceArtifactCommandV1(
                schema_version="upload_workspace_artifact_command.v1", request_id=request, idempotency_key=request,
                expected_collection_revision=projection.collection_revision, original_name=name,
                declared_media_type=_DOCX if i % 2 else notice_type, byte_length=len(raw), byte_hash=source_hash,
                ingress="DIRECT"), byte_stream=BytesIO(raw)).artifact_pin
        pins.append(pin)
        hashes.append(source_hash)
    binding = TenderOfficialNoticeDateBindingV1.create(
        organization_id=ctx.organization_id, workspace_id=ctx.workspace_id, session_ref=service._session, actor_id=ctx.user_id,
        target_artifact=proposal.target_artifact_pin, target_preparation=proposal.preparation_pin, proposal_record=proposal.pin(),
        draft_artifact=draft_artifact_pin, draft_preparation=draft_preparation_pin, draft_source_ref=identity.source_identity_ref,
        draft_source_hash=identity.source_hash, draft_preparation_revision=prepared.revision,
        canonical_source_ir=prepared.canonical_source_ir_pin, quote_hash=digest(quote.encode()),
        project_id=project_id, publication_day=date.fromisoformat(amended.published_day), publisher_urls=publisher_urls,
        publisher_artifacts=tuple(pins), publisher_hashes=tuple(hashes))
    verify_owner_binding(service, ctx, binding=binding, prepared=prepared, identity=identity, occurrence=quote, proposal=proposal)
    current()
    service._store.put_many((binding,))
    return {"official_notice_date_binding": binding.pin(), "project_id": project_id,
            "publication_day": binding.publication_day, "target_effect": "NONE"}


def verified_binding_for_target(service, ctx, *, prepared, identity, occurrence, proposal):
    from contracts.tender_document_date_observation import TenderOfficialNoticeDateBindingV1
    from storage.hosted_postgres import sql_query

    scope = dict(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)
    rows = service._store._connection.execute(sql_query(
        "SELECT artifact_ref,artifact_hash FROM ontology_build_artifacts WHERE organization_id=? AND workspace_id=? "
        "AND schema_version='tender_official_notice_date_binding.v1' AND "
        "json_extract(payload_json,'$.session_ref')=? AND json_extract(payload_json,'$.proposal_record.artifact_ref')=? "
        "AND json_extract(payload_json,'$.draft_preparation.artifact_ref')=? LIMIT 2",
        "SELECT artifact_ref,artifact_hash FROM ontology_build_artifacts WHERE organization_id=%s AND workspace_id=%s "
        "AND schema_version='tender_official_notice_date_binding.v1' AND "
        "payload_json::jsonb->>'session_ref'=%s AND payload_json::jsonb #>> '{proposal_record,artifact_ref}'=%s "
        "AND payload_json::jsonb #>> '{draft_preparation,artifact_ref}'=%s LIMIT 2"),
        (ctx.organization_id, ctx.workspace_id, service._session, proposal.record_ref, prepared.preparation_ref)).fetchall()
    if len(rows) > 1:
        raise ValueError("OFFICIAL_TENDER_DATE_BINDING_AMBIGUOUS")
    if not rows:
        return None
    ref, expected_hash = rows[0]
    binding = service._store.get(**scope, artifact_ref=ref, contract_type=TenderOfficialNoticeDateBindingV1)
    if binding is None or binding.receipt_hash != expected_hash:
        raise ValueError("OFFICIAL_TENDER_DATE_BINDING_HASH_MISMATCH")
    return verify_owner_binding(service, ctx, binding=binding, prepared=prepared, identity=identity,
                                occurrence=occurrence, proposal=proposal)


def observation_from_binding(*, binding, source_identity, schema, target, observed_at):
    from contracts.artifact_pin import ArtifactPinV1
    from contracts.tender_document_date_observation import TenderDocumentDateObservationV1
    from eos.artifact_hashing import content_hash

    definition = next((item for item in schema.fact_definitions or () if item.fact_ref == "fact.document_date"), None)
    if definition is None or definition.value_type != "date":
        raise ValueError("DOCUMENT_DATE_DEFINITION_REQUIRED")

    def pin(kind, ref, h):
        return ArtifactPinV1(artifact_kind=kind, artifact_ref=ref, artifact_hash=h)

    def hashed(value):
        return "sha256:" + content_hash(value)

    definition_hash = hashed(definition.model_dump(mode="json", by_alias=True, exclude_none=False))
    return TenderDocumentDateObservationV1.create(
        organization_id=binding.organization_id, workspace_id=binding.workspace_id, status="OBSERVED",
        reason=None, normalized_value=binding.publication_day.isoformat(), raw_values=(binding.publication_day.isoformat(),),
        source_identity=pin("source_identity", source_identity.source_identity_ref,
                            hashed(source_identity.model_dump(mode="json", by_alias=True, exclude_none=False))),
        canonical_source_ir=binding.canonical_source_ir,
        normative_schema=pin("normative_schema_contract", schema.schema_ref, schema.schema_hash),
        target_evidence=(target,),
        fact_definition=pin("normative_fact_definition", "normative-fact-definition:fact.document_date", definition_hash),
        fact_definition_hash=definition_hash, selector=pin("source_document_date_selector",
            "source-document-date-selector:ccgp-exact-amendment.v1", hashed({"source": "CCGP", "event": "amendment"})),
        normalizer=pin("source_document_date_normalizer", "source-document-date-normalizer:ccgp-calendar-day.v1",
                       hashed({"day": "YYYY-MM-DD", "requires_matching_publisher_fields": True})),
        producer=binding.pin(), official_notice_binding=binding.pin(), observed_at=observed_at,
    )
