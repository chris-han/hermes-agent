"""Candidate professional advice over original sources; no normative activation."""
from datetime import datetime, timezone
from uuid import uuid4
from hashlib import sha256
import json
from contracts.tender_review import TenderProfessionalAssessmentV1, TenderProfessionalRequestV1, TenderProfessionalResponseV1
from eos.artifact_hashing import content_hash

BUDGET_REF = 'tender-first-complete-user-journey-mvl-v1-original-usd4-4'


def source_packet(finding, target, screening, basis):
    def document(identity, ir, pin, role):
        return dict(identity=identity.model_dump(mode='json', by_alias=True),
            canonical_source_ir=pin.model_dump(mode='json'), authority=role,
            blocks=[dict(block_ref=b.block_id, kind=b.block_type, text=b.content, structure=b.structure)
                    for b in ir.blocks])
    return json.dumps(dict(
        tender=document(finding.source.identity, target, finding.source.canonical_source_ir_pin, 'ORIGINAL_SOURCE_NOT_LAW'),
        screening=document(finding.screening.identity, screening, finding.screening.canonical_source_ir_pin, 'POC_SCREENING_GUIDANCE_NOT_LAW'),
        focal_source=dict(evidence_ref=finding.source.evidence.evidence_ref, quote=finding.source.exact_quote),
        focal_screening=dict(evidence_ref=finding.screening.evidence.evidence_ref, quote=finding.screening.exact_quote),
        original_context=[c.exact_quote for c in finding.supporting_context],
        candidate_graph_pin=dict(artifact_id=finding.graph_artifact_id,version=finding.graph_version,hash=finding.graph_hash,selection_hash=finding.selection_hash),
        candidate_decision_basis=basis), ensure_ascii=False, sort_keys=True)


def validate_assessment(finding, value):
    result=TenderProfessionalAssessmentV1.model_validate(value)
    if (result.source_evidence_ref, result.source_quote, result.screening_evidence_ref, result.screening_quote) != (
        finding.source.evidence.evidence_ref, finding.source.exact_quote,
        finding.screening.evidence.evidence_ref, finding.screening.exact_quote):
        raise ValueError('UNSUPPORTED_PROFESSIONAL_CITATION')
    context=[c.exact_quote for c in finding.supporting_context]
    if any(not quote or not any(quote in original for original in context) for quote in result.treatment_examples):
        raise ValueError('UNSUPPORTED_TREATMENT_EXAMPLE')
    if result.requirement_type == 'technical_material' and not result.treatment_examples:
        raise ValueError('ORIGINAL_TREATMENT_CONTEXT_REQUIRED')
    return result


def requests(store, scope, budget_ref=BUDGET_REF):
    rows=[]
    for pin in store.list_artifact_pins(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],schema_version='tender_professional_request.v1'):
        value=store.get(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalRequestV1)
        if value.actor_ref == scope['user_id'] and value.run_id == budget_ref:
            rows.append(value)
    return rows


def reserve_dispatch(*, store, scope, review_key, request, budget_ref=BUDGET_REF, max_requests=4,
                    operation='TENDER_PROFESSIONAL_ORIGINAL_BUDGET_SLOT'):
    """A committed claim is consumed even if its process dies before/after sending.

    Fixed original-run slots span sessions. The existing unique operation key
    makes concurrent claimants contend on the same slot; only its new pin wins.
    No pending claim is resumed as another network send.
    """
    prior=requests(store,scope,budget_ref)
    if any(r.request_id == review_key for r in prior):
        return None
    if len(prior) >= max_requests:
        raise ValueError('PROFESSIONAL_REVIEW_BUDGET_EXHAUSTED')
    value=TenderProfessionalRequestV1.create(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],
        run_id=budget_ref,request_id=review_key,actor_ref=scope['user_id'],session_ref=scope['session_ref'],
        claim_token=uuid4().hex,reserved_at=datetime.now(timezone.utc),wire=request)
    winner=store.put_many_with_operation_result(artifacts=(value,), organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],
        actor_ref=scope['user_id'],operation=operation,
        request_id=budget_ref+':slot:'+str(len(prior)),request_hash='sha256:'+content_hash(dict(review_key=review_key,request=request)),result_pin=value.pin())
    return value if winner == value.pin() else None


def _scope(ctx, session_ref):
    return dict(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,user_id=ctx.user_id,session_ref=session_ref)


def _responses(store,scope):
    for pin in store.list_artifact_pins(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],schema_version='tender_professional_response.v1'):
        value=store.get(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalResponseV1)
        if value.actor_ref==scope['user_id'] and value.session_ref==scope['session_ref']:
            yield value


def _successor_parent_pin(owner, ctx, value, request, scope):
    from contracts.runtime_judgment_execution import messages_texts

    if request is None:
        return None
    if (value.run_id != SCOPED_BUDGET_REF or value.outcome != 'INVALID_OUTPUT'
            or value.raw_response.get('http_status') != 200
            or requests(owner._store, scope, SCOPED_SUCCESSOR_BUDGET_REF)):
        return None
    read_scoped_response(owner, ctx, value)
    body = json.loads(request.wire['request_body'])
    packet = None
    for text in messages_texts(body):
        try:
            candidate = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict) and candidate.get('mode') == 'SOURCE_ADVISORY':
            packet = candidate
            break
    if packet is None:
        return None
    source_hashes = {packet['source_hash']}
    source_hashes.update(item['source_hash'] for item in packet['references'])
    source_hashes.update(item['source_hash'] for item in packet.get('design_source_documents', ()))
    if not _profile_qualified(ctx, SCOPED_SUCCESSOR_BUDGET_REF, source_hashes):
        return None
    return value.pin().model_dump(mode='json')


def _profile_qualified(ctx, budget_ref, source_hashes):
    from hermes_cli.config import read_user_config_raw, _CONFIG_LOCK
    from runtime_paths import bind_workspace_env
    from agents.launcher import _workspace_bootstrap_lock
    from agents.tender_professional_model import profile_qualification_matches
    with _workspace_bootstrap_lock(ctx.hermes_home), bind_workspace_env(ctx.hermes_home), _CONFIG_LOCK:
        config = read_user_config_raw()
    model = config.get('model') or {}
    base_url = model.get('base_url') or ''
    return profile_qualification_matches(ctx, budget_ref=budget_ref,
        source_hashes=source_hashes, config=config, base_url=base_url, now=datetime.now(timezone.utc))


def read_response(owner,ctx,value,*,historical=False):
    if value.review_pin.artifact_kind == "tender_scoped_review_context":
        return read_scoped_response(owner, ctx, value, historical=historical)
    from services.tender_poc_review import read
    scope=_scope(ctx,owner._session)
    if (value.organization_id,value.workspace_id,value.actor_ref,value.session_ref)!=(ctx.organization_id,ctx.workspace_id,ctx.user_id,owner._session):
        raise PermissionError('PROFESSIONAL_REVIEW_SCOPE_MISMATCH')
    request=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        artifact_ref=value.request_pin.artifact_ref,contract_type=TenderProfessionalRequestV1)
    if (request is None or request.pin()!=value.request_pin or request.request_id!=value.review_pin.artifact_ref
        or request.actor_ref!=ctx.user_id or request.session_ref!=owner._session
        or request.wire.get('review_pin')!=value.review_pin.model_dump(mode='json')):
        raise ValueError('PROFESSIONAL_REVIEW_REQUEST_PIN_MISMATCH')
    if (request.run_id!=value.run_id or value.run_id!=BUDGET_REF
        or 'sha256:'+sha256(request.wire['request_body'].encode()).hexdigest()!=request.wire['request_sha256']):
        raise ValueError('PROFESSIONAL_WIRE_BINDING_MISMATCH')
    raw=value.raw_response
    if raw and 'sha256:'+sha256(raw['body'].encode()).hexdigest()!=raw['sha256']:
        raise ValueError('PROFESSIONAL_RESPONSE_BYTES_MISMATCH')
    review=read(owner,ctx,value.review_pin)
    if value.outcome=='COMPLETE':
        if value.assessment is None:
            raise ValueError('PROFESSIONAL_ASSESSMENT_MISSING')
        validate_assessment(review.findings[0],value.assessment)
        if raw.get('http_status')!=200:
            raise ValueError('PROFESSIONAL_RESPONSE_NOT_SUCCESSFUL')
        parsed=json.loads(json.loads(raw['body'])['choices'][0]['message']['content'])
        if TenderProfessionalAssessmentV1.model_validate(parsed)!=value.assessment:
            raise ValueError('PROFESSIONAL_RESPONSE_INTERPRETATION_MISMATCH')
    return value


def projection(owner,ctx,reviews):
    scope=_scope(ctx,owner._session);refs={r['review_ref'] for r in reviews}
    results=[];unavailable=[]
    for r in _responses(owner._store,scope):
        if r.review_pin.artifact_ref not in refs:
            continue
        try:
            result = read_response(owner,ctx,r).model_dump(mode='json')
            request = owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
                artifact_ref=r.request_pin.artifact_ref,contract_type=TenderProfessionalRequestV1)
            try:
                result['professional_successor_parent_pin'] = _successor_parent_pin(owner, ctx, r, request, scope)
            except (ValueError,KeyError,TypeError,PermissionError,OSError):
                result['professional_successor_parent_pin'] = None
            results.append(result)
        except (ValueError,KeyError,TypeError,PermissionError,OSError):
            # Bad model evidence must not prevent ordinary original reading.
            unavailable.append(r.review_pin.artifact_ref)
    response_slots={(response.review_pin.artifact_ref,response.run_id) for response in _responses(owner._store,scope)}
    pending_slots=[dict(review_ref=r.request_id,run_id=r.run_id) for budget in
        (BUDGET_REF,SCOPED_BUDGET_REF,SCOPED_SUCCESSOR_BUDGET_REF,SCOPED_RECHECK_BUDGET_REF)
        for r in requests(owner._store,scope,budget)
        if r.session_ref==owner._session and r.request_id in refs
        and (r.request_id,r.run_id) not in response_slots]
    pending=[item['review_ref'] for item in pending_slots if item['run_id'] != SCOPED_SUCCESSOR_BUDGET_REF]
    return dict(professional_reviews=results,professional_pending=pending,
        professional_pending_slots=pending_slots,professional_unavailable=unavailable,
        professional_recheck_options=_recheck_options(owner, ctx, scope, reviews))


def create(owner,ctx,*,review_pin,cursor_ref,expected_material_context_revision,generator):
    from pathlib import Path
    from services.tender_poc_review import read, _repository
    from semantier.knowledge_feature_packs.tender_reasoning import candidate_decision_basis
    review=read(owner,ctx,review_pin);scope=_scope(ctx,owner._session)
    for result in _responses(owner._store,scope):
        if result.review_pin==review_pin:
            return read_response(owner,ctx,result)
    if any(r.request_id==review.review_ref for r in requests(owner._store,scope)):
        raise ValueError('PROFESSIONAL_ATTEMPT_RETAINED_NO_AUTOMATIC_RETRY')
    cursor=owner._cursor(ctx,cursor_ref)
    if cursor.revision!=expected_material_context_revision:
        raise ValueError('STALE_MATERIAL_CONTEXT')
    target=owner._target(ctx,cursor)
    if target is None or target[0].artifact_pin!=review.target_artifact_pin:
        raise ValueError('STALE_PROFESSIONAL_TARGET')
    _identity,document=owner._preparation.resolve_runtime_target(ctx=ctx,artifact_pin=review.target_artifact_pin,preparation_pin=review.preparation_pin)
    _rule,rule_doc=owner._preparation.resolve_design_source(ctx=ctx,artifact_pin=review.screening_artifact_pin,preparation_pin=review.screening_preparation_pin)
    finding=review.findings[0]
    basis=candidate_decision_basis(repository=_repository(ctx),artifact_id=finding.graph_artifact_id,
        graph_version=finding.graph_version,graph_hash=finding.graph_hash,clause_id='clause')
    packet=source_packet(finding,document,rule_doc,basis)
    instructions=(Path(__file__).resolve().parents[1]/'prompts'/'tender_professional_review_v1.txt').read_text(encoding='utf-8')
    capture={};assessment=None;outcome='PROVIDER_FAILURE';failure=None
    def before_send(wire):
        read(owner,ctx,review_pin)
        current=owner._cursor(ctx,cursor_ref)
        if current.cursor_head_hash!=cursor.cursor_head_hash:
            raise ValueError('STALE_MATERIAL_CONTEXT')
        return reserve_dispatch(store=owner._store,scope=scope,review_key=review.review_ref,
            request={**wire,'review_pin':review_pin.model_dump(mode='json')})
    try:
        result=generator(ctx,instructions=instructions,input_text=packet,json_schema=TenderProfessionalAssessmentV1.model_json_schema(),before_send=before_send,capture=capture)
        outcome='INVALID_OUTPUT'
        assessment=validate_assessment(finding,result.parsed)
        raw=capture.get('raw_response',{})
        parsed=json.loads(json.loads(raw['body'])['choices'][0]['message']['content'])
        if raw.get('http_status')!=200 or TenderProfessionalAssessmentV1.model_validate(parsed)!=assessment:
            raise ValueError('PROFESSIONAL_RESPONSE_INTERPRETATION_MISMATCH')
        outcome='COMPLETE'
    except Exception as exc:
        if 'request' not in capture:
            raise
        assessment=None
        failure=type(exc).__name__
        if capture.get('raw_response',{}).get('http_status')==200:
            outcome='INVALID_OUTPUT'
    value=TenderProfessionalResponseV1.create(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,run_id=BUDGET_REF,
        actor_ref=ctx.user_id,session_ref=owner._session,request_pin=capture['request'].pin(),review_pin=review_pin,
        completed_at=datetime.now(timezone.utc),outcome=outcome,assessment=assessment,provider='alibaba',model='qwen3.5-plus',
        provider_request_id=capture.get('provider_request_id'),raw_response=capture.get('raw_response',{}),usage=capture.get('usage',{}),failure_type=failure)
    owner._store.put(value)
    return read_response(owner,ctx,value)


def read_persisted(owner,ctx,pin,*,historical=False):
    value=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalResponseV1)
    if value is None:
        raise KeyError('PROFESSIONAL_REVIEW_NOT_FOUND')
    if value.pin()!=pin:
        raise ValueError('PROFESSIONAL_RESPONSE_PIN_MISMATCH')
    return read_response(owner,ctx,value,historical=historical)


# U41 is a separate source-derived correction, with no provider dispatch path.
# The original BUDGET_REF, request slots and raw response validation stay intact.
CORRECTION_BUDGET_REF = 'tender-professional-correction-u41-v1-usd2-2'


def _correction_profile():
    from pathlib import Path
    return json.loads((Path(__file__).resolve().parents[1]/'prompts'/'tender_professional_correction_u41.json').read_text(encoding='utf-8'))


def correction_analysis(finding, document):
    from services.tender_poc_review import occurrence
    profile=_correction_profile()
    case=next((key for key,value in profile.items() if value['source_hash']==finding.source.identity.source_hash),None)
    if case is None:
        raise ValueError('CORRECTION_SOURCE_OUT_OF_SCOPE')
    context=list(finding.supporting_context)
    if case=='case01':
        refs={c.evidence.evidence_ref for c in context}
        for block in document.blocks:
            if isinstance(block.content,str) and 'GB50222' in block.content:
                item=occurrence(finding.source.identity,document,finding.source.canonical_source_ir_pin,block)
                if item.evidence.evidence_ref not in refs:
                    context.append(item);refs.add(item.evidence.evidence_ref)
    return dict(classification=finding.status,source=finding.source,screening=finding.screening,
        supporting_context=tuple(context),rationale=finding.why_this_matters,conditions=finding.conditions,
        uncertainties=tuple(profile[case].get('uncertainties',finding.unknowns)),next_action=profile[case]['next_action'],
        legal_validity='UNKNOWN',rule_applicability='NOT_ESTABLISHED',
        field_origins=dict(source='AUTHENTICATED_NATIVE_SOURCE',screening='AUTHENTICATED_NATIVE_SOURCE',
            supporting_context='AUTHENTICATED_NATIVE_SOURCE',rationale='REVALIDATED_SOURCE_BASED_ANALYSIS',
            conditions='REVALIDATED_SOURCE_BASED_ANALYSIS',uncertainties='EXPLICIT_NOT_ESTABLISHED',
            next_action='SOURCE_BASED_PROFESSIONAL_FACT_CHECK'))


def persist_correction(store,request,result):
    """Atomic zero-spend case slot; duplicate calls recover the original new pin."""
    return store.put_many_with_operation_result(artifacts=(request,result),
        organization_id=result.organization_id,workspace_id=result.workspace_id,actor_ref=result.actor_ref,
        operation='TENDER_PROFESSIONAL_U41_SOURCE_CORRECTION',
        request_id=CORRECTION_BUDGET_REF+':'+result.case_id,
        request_hash='sha256:'+content_hash(dict(run_id=CORRECTION_BUDGET_REF,
            parent=result.parent_response_pin.model_dump(mode='json'),review=result.review_pin.model_dump(mode='json'))),
        result_pin=result.pin())


def read_correction(owner,ctx,pin):
    from contracts.tender_review import TenderProfessionalCorrectionV1,TenderProfessionalCorrectionRequestV1
    from services.tender_poc_review import read
    value=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalCorrectionV1)
    if value is None:
        raise KeyError('CORRECTION_NOT_FOUND')
    if value.pin()!=pin:
        raise ValueError('CORRECTION_PIN_MISMATCH')
    if (value.actor_ref,value.session_ref)!=(ctx.user_id,owner._session):
        raise PermissionError('CORRECTION_SCOPE_MISMATCH')
    request=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        artifact_ref=value.request_pin.artifact_ref,contract_type=TenderProfessionalCorrectionRequestV1)
    if (request is None or request.pin()!=value.request_pin or request.parent_response_pin!=value.parent_response_pin
        or request.review_pin!=value.review_pin or request.actor_ref!=value.actor_ref or request.session_ref!=value.session_ref
        or request.case_id!=value.case_id):
        raise ValueError('CORRECTION_REQUEST_BINDING_MISMATCH')
    parent=read_persisted(owner,ctx,value.parent_response_pin)
    review=read(owner,ctx,value.review_pin)
    if parent.review_pin!=review.pin() or value.original_outcome!=parent.outcome:
        raise ValueError('CORRECTION_PARENT_BINDING_MISMATCH')
    profile=_correction_profile()[value.case_id]
    if parent.artifact_ref!=profile['parent_response_ref'] or review.source_hash!=profile['source_hash']:
        raise ValueError('CORRECTION_PARENT_OUT_OF_SCOPE')
    _identity,document=owner._preparation.resolve_runtime_target(ctx=ctx,artifact_pin=review.target_artifact_pin,preparation_pin=review.preparation_pin)
    expected=correction_analysis(review.findings[0],document)
    # Immutable v1 projection is reproducible over pinned native IR, never inference.
    for field,content in expected.items():
        if getattr(value,field)!=content:
            raise ValueError('CORRECTION_SOURCE_PROJECTION_MISMATCH')
    return value


def create_correction(owner,ctx,command):
    from contracts.tender_review import TenderProfessionalCorrectionV1,TenderProfessionalCorrectionRequestV1
    from services.tender_poc_review import read
    parent=read_persisted(owner,ctx,command.parent_response_pin)
    review=read(owner,ctx,parent.review_pin)
    case=next((key for key,value in _correction_profile().items()
        if parent.artifact_ref==value['parent_response_ref'] and review.source_hash==value['source_hash']),None)
    if case is None:
        raise ValueError('CORRECTION_PARENT_OUT_OF_SCOPE')
    cursor=owner._cursor(ctx,command.cursor_ref)
    if cursor.revision!=command.expected_material_context_revision:
        raise ValueError('STALE_MATERIAL_CONTEXT')
    target=owner._target(ctx,cursor)
    if target is None or target[0].artifact_pin!=review.target_artifact_pin:
        raise ValueError('STALE_CORRECTION_TARGET')
    for pin in owner._store.list_artifact_pins(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,schema_version='tender_professional_correction.v1'):
        prior=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalCorrectionV1)
        if prior.actor_ref==ctx.user_id and prior.parent_response_pin==parent.pin():
            return read_correction(owner,ctx,prior.pin())
    _identity,document=owner._preparation.resolve_runtime_target(ctx=ctx,artifact_pin=review.target_artifact_pin,preparation_pin=review.preparation_pin)
    now=datetime.now(timezone.utc)
    req=TenderProfessionalCorrectionRequestV1.create(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        run_id=CORRECTION_BUDGET_REF,actor_ref=ctx.user_id,session_ref=owner._session,case_id=case,
        parent_response_pin=parent.pin(),review_pin=review.pin(),created_at=now)
    result=TenderProfessionalCorrectionV1.create(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        run_id=CORRECTION_BUDGET_REF,actor_ref=ctx.user_id,session_ref=owner._session,case_id=case,
        request_pin=req.pin(),parent_response_pin=parent.pin(),review_pin=review.pin(),recorded_at=now,
        original_outcome=parent.outcome,**correction_analysis(review.findings[0],document))
    return read_correction(owner,ctx,persist_correction(owner._store,req,result))


def correction_projection(owner,ctx,reviews):
    from contracts.tender_review import TenderProfessionalCorrectionV1
    refs={r['review_ref'] for r in reviews};results=[];unavailable=[]
    for pin in owner._store.list_artifact_pins(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,schema_version='tender_professional_correction.v1'):
        value=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalCorrectionV1)
        if value.actor_ref!=ctx.user_id or value.session_ref!=owner._session or value.review_pin.artifact_ref not in refs:
            continue
        try:results.append(read_correction(owner,ctx,value.pin()).model_dump(mode='json'))
        except (ValueError,KeyError):unavailable.append(pin.artifact_ref)
    present={r.artifact_ref for r in _responses(owner._store,_scope(ctx,owner._session)) if r.review_pin.artifact_ref in refs}
    return dict(professional_corrections=results,professional_corrections_unavailable=unavailable,
        professional_correction_eligible_parents=[v['parent_response_ref'] for v in _correction_profile().values() if v['parent_response_ref'] in present])


# The current product run has its own one-send envelope. Historical POC slots
# and response contracts remain unchanged.
SCOPED_BUDGET_REF = 'tender-user-journey-mvl-v1-usd1'
SCOPED_SUCCESSOR_BUDGET_REF = 'tender-user-journey-mvl-v1-output-successor-usd1'
SCOPED_RECHECK_BUDGET_REF = 'tender-user-journey-mvl-v1-a1-recheck-usd1'
SCOPED_SUCCESSOR_WIRE_SCHEMA = 'tender_scoped_advice_wire.v1'


def scoped_packet(review, citations, source_documents, *, recheck_basis=None):
    packet = dict(mode='SOURCE_ADVISORY', intent=review.intent,
        scope=review.scope.model_dump(mode='json'), source_hash=review.source_hash,
        source_identity_ref=review.source_identity_ref, source_version=review.source_version,
        packet_hash=review.packet_hash,
        positions=[p.model_dump(mode='json') for p in review.positions],
        references=[c.model_dump(mode='json') for c in citations])
    if source_documents is not None:
        packet['design_source_documents'] = list(source_documents)
    if recheck_basis is not None:
        packet['recheck_basis'] = recheck_basis
        packet['design_source_documents'] = [
            {**document, 'provisions': [
                {
                    'evidence_ref': provision['subject']['evidence_ref'],
                    'exact_quote': provision['exact_quote'],
                    'resolved_location': provision['resolved_location'],
                }
                for provision in document['provisions']
            ]}
            for document in source_documents
        ]
    return json.dumps(packet, ensure_ascii=False, sort_keys=True)


def _recheck_basis(owner, ctx, review, source_set, parent_pin):
    from services.tender_scoped_review import read_bound_review

    parent = owner._store.get(
        organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        artifact_ref=parent_pin.artifact_ref, contract_type=TenderProfessionalResponseV1,
    )
    if (parent is None or parent.pin() != parent_pin
            or parent.run_id not in (SCOPED_BUDGET_REF, SCOPED_SUCCESSOR_BUDGET_REF)
            or parent.outcome != 'COMPLETE' or parent.assessment is None
            or parent.review_pin == review.pin()):
        raise ValueError('PROFESSIONAL_RECHECK_PARENT_NOT_COMPLETE')
    read_scoped_response(owner, ctx, parent, historical=True)
    prior, prior_cursor, prior_set = read_bound_review(owner, ctx, parent.review_pin, historical=True)
    if (prior_cursor is None or source_set is None or prior.cursor_ref != review.cursor_ref
            or prior.material_context_revision >= review.material_context_revision
            or prior.target_artifact_pin != review.target_artifact_pin
            or prior.preparation_pin != review.preparation_pin
            or prior.scope != review.scope or prior.positions != review.positions):
        raise ValueError('PROFESSIONAL_RECHECK_TARGET_MISMATCH')
    if (prior_set.revision >= source_set.revision
            or not all(entry in source_set.entries for entry in prior_set.entries)):
        raise ValueError('PROFESSIONAL_RECHECK_SOURCE_SET_NOT_EXTENDED')
    added_refs = {entry.artifact_pin.artifact_ref for entry in source_set.entries if entry not in prior_set.entries}
    return dict(
        response_pin=parent_pin.model_dump(mode='json'),
        review_pin=parent.review_pin.model_dump(mode='json'),
        source_scope_binding_set_pin=prior.source_scope_binding_set_pin.model_dump(mode='json'),
        assessment=parent.assessment.model_dump(mode='json'),
    ), added_refs


def _validated_recheck_basis(owner, ctx, review, source_set, citations, parent_pin):
    basis, added_refs = _recheck_basis(owner, ctx, review, source_set, parent_pin)
    if not any(citation.artifact_pin.artifact_ref in added_refs for citation in citations):
        raise ValueError('PROFESSIONAL_RECHECK_ADDED_SOURCE_CITATION_REQUIRED')
    return basis


def _recheck_options(owner, ctx, scope, reviews):
    from contracts.tender_review import TenderScopedReviewContextV2
    from services.tender_scoped_review import read_bound_review, design_source_documents

    parents = [
        response.pin() for response in _responses(owner._store, scope)
        if response.run_id in (SCOPED_BUDGET_REF, SCOPED_SUCCESSOR_BUDGET_REF)
        and response.outcome == 'COMPLETE'
    ]
    if not parents:
        return []
    consumed = bool(requests(owner._store, scope, SCOPED_RECHECK_BUDGET_REF))
    options = []
    for raw in reviews:
        if raw.get('schema_version') != 'tender_scoped_review_context.v2':
            continue
        saved = TenderScopedReviewContextV2.model_validate(raw)
        try:
            review, cursor, source_set = read_bound_review(owner, ctx, saved.pin())
        except (ValueError, KeyError, PermissionError, OSError):
            continue
        eligible = []
        for parent_pin in parents:
            try:
                _recheck_basis(owner, ctx, review, source_set, parent_pin)
            except (ValueError, KeyError, TypeError, PermissionError, OSError):
                continue
            eligible.append(parent_pin)
        if len(eligible) != 1:
            continue
        qualified = False
        if not consumed:
            try:
                documents = design_source_documents(owner, ctx, cursor)
                hashes = {review.source_hash, *(item['source_hash'] for item in documents)}
                qualified = _profile_qualified(ctx, SCOPED_RECHECK_BUDGET_REF, hashes)
            except (ValueError, KeyError, TypeError, PermissionError, OSError):
                pass
        options.append(dict(
            review_ref=review.review_ref, parent_response_pin=eligible[0].model_dump(mode='json'),
            dispatch_available=qualified,
        ))
    return options


def validate_scoped_advice(review, citations, value):
    from contracts.tender_review import TenderScopedAdviceV1
    from services.tender_scoped_review import validate_citation
    result = TenderScopedAdviceV1.model_validate(value)
    allowed = {c.subject.evidence_ref for c in citations}
    for finding in result.findings:
        validate_citation(review, position=finding.source_position,
            evidence_ref=finding.source_evidence_ref, quote=finding.source_quote)
        if not set(finding.legal_evidence_refs) <= allowed:
            raise ValueError('UNSUPPORTED_PROFESSIONAL_LEGAL_CITATION')
    return result


def validate_scoped_advice_successor(review, citations, value):
    """Validate compact model content, then attach only packet-pinned evidence/policy fields."""
    from contracts.tender_review import (
        TenderScopedAdviceFindingV1, TenderScopedAdviceV1, TenderScopedAdviceWireV1,
    )
    from services.tender_scoped_review import validate_citation
    wire = TenderScopedAdviceWireV1.model_validate(value)
    position = next((item for item in review.positions if item.position == wire.finding.source_position), None)
    if position is None or position.occurrence is None:
        raise ValueError('UNSUPPORTED_PROFESSIONAL_SOURCE_POSITION')
    source_evidence_ref = position.occurrence.evidence.evidence_ref
    validate_citation(review, position=position.position,
        evidence_ref=source_evidence_ref, quote=position.text)
    allowed = {citation.subject.evidence_ref for citation in citations}
    if not set(wire.finding.legal_evidence_refs) <= allowed:
        raise ValueError('UNSUPPORTED_PROFESSIONAL_LEGAL_CITATION')
    finding = TenderScopedAdviceFindingV1(
        source_position=position.position,
        source_evidence_ref=source_evidence_ref,
        source_quote=position.text,
        legal_evidence_refs=wire.finding.legal_evidence_refs,
        classification=wire.finding.classification,
        rationale=wire.finding.rationale,
        conditions=wire.finding.conditions,
        uncertainties=wire.finding.uncertainties,
        next_action=wire.finding.next_action,
    )
    return TenderScopedAdviceV1(
        schema_version='tender_scoped_advice.v1',
        findings=(finding,),
        coverage='ONLY_SUPPLIED_SCOPE_NOT_WHOLE_DOCUMENT',
        legal_validity='UNKNOWN',
        rule_applicability='NOT_ESTABLISHED',
    )


def read_scoped_response(owner, ctx, value, *, historical=False):
    from contracts.tender_review import TenderScopedAdviceV1, TenderSupportingCitationV1, ArtifactPinV1
    from services.tender_scoped_review import read_bound_review, design_source_documents
    from contracts.runtime_judgment_execution import messages_texts
    if (value.organization_id, value.workspace_id, value.actor_ref, value.session_ref) != (
        ctx.organization_id, ctx.workspace_id, ctx.user_id, owner._session) or value.run_id not in (
            SCOPED_BUDGET_REF, SCOPED_SUCCESSOR_BUDGET_REF, SCOPED_RECHECK_BUDGET_REF):
        raise PermissionError('PROFESSIONAL_REVIEW_SCOPE_MISMATCH')
    request = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        artifact_ref=value.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
    if (request is None or request.pin() != value.request_pin or request.run_id != value.run_id
        or request.request_id != value.review_pin.artifact_ref or request.actor_ref != ctx.user_id
        or request.session_ref != owner._session or request.wire.get('review_pin') != value.review_pin.model_dump(mode='json')):
        raise ValueError('PROFESSIONAL_REVIEW_REQUEST_PIN_MISMATCH')
    review, cursor, source_set = read_bound_review(
        owner, ctx, value.review_pin, historical=historical
    )
    citations = tuple(TenderSupportingCitationV1.model_validate(c) for c in request.wire['supporting_citations'])
    if cursor is not None:
        owner._validate_supporting_citations(ctx, citations, design_source_set=source_set,
            target_artifact_pin=review.target_artifact_pin, target_preparation_pin=review.preparation_pin)
        source_documents = design_source_documents(owner, ctx, cursor)
    else:
        owner._validate_supporting_citations(ctx, citations)
        source_documents = None
    wire = request.wire
    recheck = value.run_id == SCOPED_RECHECK_BUDGET_REF
    recheck_basis = None
    if recheck:
        parent_pin = ArtifactPinV1.model_validate(wire.get('recheck_parent_response_pin'))
        if (wire.get('parent_response_pin') is not None
                or wire.get('response_wire_schema') != SCOPED_SUCCESSOR_WIRE_SCHEMA
                or parent_pin.artifact_kind != 'tender_professional_response'):
            raise ValueError('PROFESSIONAL_RECHECK_REQUEST_MISMATCH')
        recheck_basis = _validated_recheck_basis(owner, ctx, review, source_set, citations, parent_pin)
    elif wire.get('recheck_parent_response_pin') is not None:
        raise ValueError('PROFESSIONAL_REQUEST_SCHEMA_MISMATCH')
    if ('sha256:'+sha256(wire['request_body'].encode()).hexdigest() != wire['request_sha256']
        or scoped_packet(review, citations, source_documents, recheck_basis=recheck_basis)
        not in messages_texts(json.loads(wire['request_body']))):
        raise ValueError('PROFESSIONAL_WIRE_BINDING_MISMATCH')
    successor = value.run_id == SCOPED_SUCCESSOR_BUDGET_REF
    if successor:
        parent_pin = ArtifactPinV1.model_validate(wire.get('parent_response_pin'))
        if (wire.get('response_wire_schema') != SCOPED_SUCCESSOR_WIRE_SCHEMA
                or parent_pin.artifact_kind != 'tender_professional_response'):
            raise ValueError('PROFESSIONAL_SUCCESSOR_REQUEST_MISMATCH')
        parent = read_persisted(owner, ctx, parent_pin, historical=historical)
        if (parent.review_pin != value.review_pin or parent.run_id != SCOPED_BUDGET_REF
                or parent.outcome != 'INVALID_OUTPUT' or parent.raw_response.get('http_status') != 200):
            raise ValueError('PROFESSIONAL_SUCCESSOR_PARENT_NOT_INVALID')
        parent_request = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            artifact_ref=parent.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
        if parent_request.wire.get('supporting_citations') != wire.get('supporting_citations'):
            raise ValueError('PROFESSIONAL_SUCCESSOR_SELECTION_MISMATCH')
    elif not recheck and (wire.get('parent_response_pin') is not None or wire.get('response_wire_schema') is not None):
        raise ValueError('PROFESSIONAL_REQUEST_SCHEMA_MISMATCH')
    raw = value.raw_response
    if raw and 'sha256:'+sha256(raw['body'].encode()).hexdigest() != raw['sha256']:
        raise ValueError('PROFESSIONAL_RESPONSE_BYTES_MISMATCH')
    if value.outcome == 'COMPLETE':
        if successor or recheck:
            advice = validate_scoped_advice_successor(review, citations,
                json.loads(json.loads(raw['body'])['choices'][0]['message']['content']))
        else:
            advice = TenderScopedAdviceV1.model_validate(
                json.loads(json.loads(raw['body'])['choices'][0]['message']['content']))
            advice = validate_scoped_advice(review, citations, advice)
        if raw.get('http_status') != 200 or advice != value.assessment:
            raise ValueError('PROFESSIONAL_RESPONSE_INTERPRETATION_MISMATCH')
    return value


def create_scoped(owner, ctx, command, generator):
    from pathlib import Path
    from services.tender_scoped_review import read, _design_source_set, design_source_documents
    from contracts.tender_review import TenderScopedProfessionalCommandV1
    command = TenderScopedProfessionalCommandV1.model_validate(command.model_dump(mode='json'))
    owner._scope(ctx)
    review = read(owner, ctx, command.review_pin)
    cursor = owner._cursor(ctx, command.cursor_ref)
    if cursor.revision != command.expected_material_context_revision:
        raise ValueError('STALE_MATERIAL_CONTEXT')
    target = owner._target(ctx, cursor, review.target_artifact_pin, review.preparation_pin)
    source_set = _design_source_set(owner, ctx, cursor)
    if (getattr(review, 'source_scope_binding_set_pin', None) != cursor.design_binding_set_pin
            or getattr(review, 'source_scope_binding_set_revision', None) != source_set.revision):
        raise ValueError('STALE_SOURCE_SCOPE_BINDING_SET')
    owner._validate_supporting_citations(ctx, command.supporting_citations,
        design_source_set=source_set, target_artifact_pin=review.target_artifact_pin,
        target_preparation_pin=review.preparation_pin)
    source_documents = design_source_documents(owner, ctx, cursor)
    scope = _scope(ctx, owner._session)
    selected_citations = [c.model_dump(mode='json') for c in command.supporting_citations]
    matching = []
    for value in _responses(owner._store, scope):
        if value.review_pin == command.review_pin:
            prior_request = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                artifact_ref=value.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
            if prior_request.wire.get('supporting_citations') != selected_citations:
                raise ValueError('PROFESSIONAL_REFERENCE_SELECTION_CHANGED')
            matching.append((value, prior_request))
    recheck = command.recheck_parent_response_pin is not None
    recheck_basis = None
    if recheck:
        recheck_basis = _validated_recheck_basis(
            owner, ctx, review, source_set, command.supporting_citations, command.recheck_parent_response_pin
        )
        parent_serialized = command.recheck_parent_response_pin.model_dump(mode='json')
        for value, prior_request in matching:
            if prior_request.wire.get('recheck_parent_response_pin') == parent_serialized:
                return read_scoped_response(owner, ctx, value)
        if requests(owner._store, scope, SCOPED_RECHECK_BUDGET_REF):
            raise ValueError('PROFESSIONAL_RECHECK_SLOT_RETAINED_NO_RETRY')
        budget_ref = SCOPED_RECHECK_BUDGET_REF
        successor = False
    elif command.parent_response_pin is None:
        matching.sort(key=lambda item: item[0].run_id == SCOPED_SUCCESSOR_BUDGET_REF, reverse=True)
        if matching:
            return read_scoped_response(owner, ctx, matching[0][0])
        if requests(owner._store, scope, SCOPED_BUDGET_REF):
            raise ValueError('PROFESSIONAL_ATTEMPT_RETAINED_NO_AUTOMATIC_RETRY')
        budget_ref = SCOPED_BUDGET_REF
        successor = False
    else:
        parent = read_persisted(owner, ctx, command.parent_response_pin)
        if (parent.review_pin != command.review_pin or parent.run_id != SCOPED_BUDGET_REF
                or parent.outcome != 'INVALID_OUTPUT' or parent.raw_response.get('http_status') != 200):
            raise ValueError('PROFESSIONAL_SUCCESSOR_PARENT_NOT_INVALID')
        parent_request = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
            artifact_ref=parent.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
        if parent_request.wire.get('supporting_citations') != selected_citations:
            raise ValueError('PROFESSIONAL_SUCCESSOR_SELECTION_MISMATCH')
        parent_serialized = command.parent_response_pin.model_dump(mode='json')
        for value, prior_request in matching:
            if prior_request.wire.get('parent_response_pin') == parent_serialized:
                return read_scoped_response(owner, ctx, value)
        if requests(owner._store, scope, SCOPED_SUCCESSOR_BUDGET_REF):
            raise ValueError('PROFESSIONAL_SUCCESSOR_SLOT_RETAINED_NO_RETRY')
        budget_ref = SCOPED_SUCCESSOR_BUDGET_REF
        successor = True
    packet = scoped_packet(review, command.supporting_citations, source_documents, recheck_basis=recheck_basis)
    from contracts.tender_review import TenderScopedAdviceV1, TenderScopedAdviceWireV1
    if successor or recheck:
        prompt_dir = Path(__file__).resolve().parents[1] / 'prompts'
        instructions = (prompt_dir / 'tender_scoped_professional_successor_v1.txt').read_text()
        if recheck:
            instructions += '\n' + (prompt_dir / 'tender_scoped_professional_recheck_v1.txt').read_text()
        response_schema = TenderScopedAdviceWireV1.model_json_schema()
        response_wire_schema = SCOPED_SUCCESSOR_WIRE_SCHEMA
    else:
        instructions = (Path(__file__).resolve().parents[1]/'prompts/tender_scoped_professional_review_v2.txt').read_text()
        response_schema = TenderScopedAdviceV1.model_json_schema()
        response_wire_schema = None
    capture = {};assessment = None;outcome = 'PROVIDER_FAILURE';failure = None
    def before_send(wire):
        read(owner, ctx, command.review_pin)
        current = owner._cursor(ctx, command.cursor_ref)
        if current.cursor_head_hash != cursor.cursor_head_hash:
            raise ValueError('STALE_MATERIAL_CONTEXT')
        current_source_set = _design_source_set(owner, ctx, current)
        if (current.design_binding_set_pin != review.source_scope_binding_set_pin
                or current_source_set.revision != review.source_scope_binding_set_revision):
            raise ValueError('STALE_SOURCE_SCOPE_BINDING_SET')
        if design_source_documents(owner, ctx, current) != source_documents:
            raise ValueError('STALE_SOURCE_SCOPE_BINDING_SET')
        owner._validate_supporting_citations(ctx, command.supporting_citations,
            design_source_set=current_source_set, target_artifact_pin=review.target_artifact_pin,
            target_preparation_pin=review.preparation_pin)
        request = {
            **wire, 'review_pin': command.review_pin.model_dump(mode='json'),
            'supporting_citations': selected_citations,
            'response_wire_schema': response_wire_schema,
            'parent_response_pin': command.parent_response_pin.model_dump(mode='json') if successor else None,
        }
        operation = 'TENDER_PROFESSIONAL_SUCCESSOR_BUDGET_SLOT' if successor else 'TENDER_PROFESSIONAL_ORIGINAL_BUDGET_SLOT'
        if recheck:
            request['recheck_parent_response_pin'] = command.recheck_parent_response_pin.model_dump(mode='json')
            operation = 'TENDER_PROFESSIONAL_RECHECK_BUDGET_SLOT'
        return reserve_dispatch(store=owner._store, scope=scope, review_key=review.review_ref,
            request=request, budget_ref=budget_ref, max_requests=1, operation=operation)
    try:
        result = generator(ctx, instructions=instructions, input_text=packet,
            json_schema=response_schema, before_send=before_send,
            capture=capture, budget_ref=budget_ref)
        outcome = 'INVALID_OUTPUT'
        assessment = validate_scoped_advice_successor(review, command.supporting_citations, result.parsed) if successor or recheck else \
            validate_scoped_advice(review, command.supporting_citations, result.parsed)
        raw = capture.get('raw_response', {})
        raw_advice = json.loads(json.loads(raw['body'])['choices'][0]['message']['content'])
        raw_assessment = validate_scoped_advice_successor(review, command.supporting_citations, raw_advice) if successor or recheck else \
            validate_scoped_advice(review, command.supporting_citations, TenderScopedAdviceV1.model_validate(raw_advice))
        if raw.get('http_status') != 200 or raw_assessment != assessment:
            raise ValueError('PROFESSIONAL_RESPONSE_INTERPRETATION_MISMATCH')
        outcome = 'COMPLETE'
    except Exception as exc:
        if 'request' not in capture:
            raise
        assessment = None;failure = type(exc).__name__
        if capture.get('raw_response', {}).get('http_status') == 200:
            outcome = 'INVALID_OUTPUT'
    value = TenderProfessionalResponseV1.create(organization_id=ctx.organization_id,
        workspace_id=ctx.workspace_id, run_id=budget_ref, actor_ref=ctx.user_id,
        session_ref=owner._session, request_pin=capture['request'].pin(), review_pin=command.review_pin,
        completed_at=datetime.now(timezone.utc), outcome=outcome, assessment=assessment,
        provider='alibaba', model='qwen3.5-plus', provider_request_id=capture.get('provider_request_id'),
        raw_response=capture.get('raw_response', {}), usage=capture.get('usage', {}), failure_type=failure)
    owner._store.put(value)
    return read_scoped_response(owner, ctx, value)
