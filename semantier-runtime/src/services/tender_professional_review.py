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


def reserve_dispatch(*, store, scope, review_key, request, budget_ref=BUDGET_REF, max_requests=4):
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
        actor_ref=scope['user_id'],operation='TENDER_PROFESSIONAL_ORIGINAL_BUDGET_SLOT',
        request_id=budget_ref+':slot:'+str(len(prior)),request_hash='sha256:'+content_hash(dict(review_key=review_key,request=request)),result_pin=value.pin())
    return value if winner == value.pin() else None


def _scope(ctx, session_ref):
    return dict(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,user_id=ctx.user_id,session_ref=session_ref)


def _responses(store,scope):
    for pin in store.list_artifact_pins(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],schema_version='tender_professional_response.v1'):
        value=store.get(organization_id=scope['organization_id'],workspace_id=scope['workspace_id'],artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalResponseV1)
        if value.actor_ref==scope['user_id'] and value.session_ref==scope['session_ref']:
            yield value


def read_response(owner,ctx,value):
    if value.review_pin.artifact_kind == "tender_scoped_review_context":
        return read_scoped_response(owner, ctx, value)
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
            results.append(read_response(owner,ctx,r).model_dump(mode='json'))
        except (ValueError,KeyError,TypeError):
            # Bad model evidence must not prevent ordinary original reading.
            unavailable.append(r.review_pin.artifact_ref)
    done={r['review_pin']['artifact_ref'] for r in results}
    pending=[r.request_id for r in [*requests(owner._store,scope),*requests(owner._store,scope,SCOPED_BUDGET_REF)] if r.session_ref==owner._session and r.request_id in refs and r.request_id not in done]
    return dict(professional_reviews=results,professional_pending=pending,professional_unavailable=unavailable)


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


def read_persisted(owner,ctx,pin):
    value=owner._store.get(organization_id=ctx.organization_id,workspace_id=ctx.workspace_id,
        artifact_ref=pin.artifact_ref,contract_type=TenderProfessionalResponseV1)
    if value is None:
        raise KeyError('PROFESSIONAL_REVIEW_NOT_FOUND')
    if value.pin()!=pin:
        raise ValueError('PROFESSIONAL_RESPONSE_PIN_MISMATCH')
    return read_response(owner,ctx,value)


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


def scoped_packet(review, citations):
    return json.dumps(dict(mode='SOURCE_ADVISORY', intent=review.intent,
        scope=review.scope.model_dump(mode='json'), source_hash=review.source_hash,
        source_identity_ref=review.source_identity_ref, source_version=review.source_version,
        packet_hash=review.packet_hash,
        positions=[p.model_dump(mode='json') for p in review.positions],
        references=[c.model_dump(mode='json') for c in citations]), ensure_ascii=False, sort_keys=True)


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


def read_scoped_response(owner, ctx, value):
    from contracts.tender_review import TenderScopedAdviceV1, TenderSupportingCitationV1
    from services.tender_scoped_review import read
    from contracts.runtime_judgment_execution import messages_texts
    if (value.organization_id, value.workspace_id, value.actor_ref, value.session_ref, value.run_id) != (
        ctx.organization_id, ctx.workspace_id, ctx.user_id, owner._session, SCOPED_BUDGET_REF):
        raise PermissionError('PROFESSIONAL_REVIEW_SCOPE_MISMATCH')
    request = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
        artifact_ref=value.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
    if (request is None or request.pin() != value.request_pin or request.run_id != value.run_id
        or request.request_id != value.review_pin.artifact_ref or request.actor_ref != ctx.user_id
        or request.session_ref != owner._session or request.wire.get('review_pin') != value.review_pin.model_dump(mode='json')):
        raise ValueError('PROFESSIONAL_REVIEW_REQUEST_PIN_MISMATCH')
    review = read(owner, ctx, value.review_pin)
    citations = tuple(TenderSupportingCitationV1.model_validate(c) for c in request.wire['supporting_citations'])
    owner._validate_supporting_citations(ctx, citations)
    wire = request.wire
    if ('sha256:'+sha256(wire['request_body'].encode()).hexdigest() != wire['request_sha256']
        or scoped_packet(review, citations) not in messages_texts(json.loads(wire['request_body']))):
        raise ValueError('PROFESSIONAL_WIRE_BINDING_MISMATCH')
    raw = value.raw_response
    if raw and 'sha256:'+sha256(raw['body'].encode()).hexdigest() != raw['sha256']:
        raise ValueError('PROFESSIONAL_RESPONSE_BYTES_MISMATCH')
    if value.outcome == 'COMPLETE':
        advice = validate_scoped_advice(review, citations, value.assessment)
        if raw.get('http_status') != 200 or TenderScopedAdviceV1.model_validate(
            json.loads(json.loads(raw['body'])['choices'][0]['message']['content'])) != advice:
            raise ValueError('PROFESSIONAL_RESPONSE_INTERPRETATION_MISMATCH')
    return value


def create_scoped(owner, ctx, command, generator):
    from pathlib import Path
    from services.tender_scoped_review import read
    from contracts.tender_review import TenderScopedProfessionalCommandV1
    command = TenderScopedProfessionalCommandV1.model_validate(command.model_dump(mode='json'))
    owner._scope(ctx)
    review = read(owner, ctx, command.review_pin)
    cursor = owner._cursor(ctx, command.cursor_ref)
    if cursor.revision != command.expected_material_context_revision:
        raise ValueError('STALE_MATERIAL_CONTEXT')
    target = owner._target(ctx, cursor, review.target_artifact_pin, review.preparation_pin)
    owner._validate_supporting_citations(ctx, command.supporting_citations)
    scope = _scope(ctx, owner._session)
    for value in _responses(owner._store, scope):
        if value.review_pin == command.review_pin:
            request = owner._store.get(organization_id=ctx.organization_id, workspace_id=ctx.workspace_id,
                artifact_ref=value.request_pin.artifact_ref, contract_type=TenderProfessionalRequestV1)
            if request.wire.get('supporting_citations') != [c.model_dump(mode='json') for c in command.supporting_citations]:
                raise ValueError('PROFESSIONAL_REFERENCE_SELECTION_CHANGED')
            return read_scoped_response(owner, ctx, value)
    if requests(owner._store, scope, SCOPED_BUDGET_REF):
        raise ValueError('PROFESSIONAL_ATTEMPT_RETAINED_NO_AUTOMATIC_RETRY')
    packet = scoped_packet(review, command.supporting_citations)
    instructions = (Path(__file__).resolve().parents[1]/'prompts/tender_scoped_professional_review_v1.txt').read_text()
    capture = {};assessment = None;outcome = 'PROVIDER_FAILURE';failure = None
    def before_send(wire):
        read(owner, ctx, command.review_pin)
        if owner._cursor(ctx, command.cursor_ref).cursor_head_hash != cursor.cursor_head_hash:
            raise ValueError('STALE_MATERIAL_CONTEXT')
        owner._validate_supporting_citations(ctx, command.supporting_citations)
        return reserve_dispatch(store=owner._store, scope=scope, review_key=review.review_ref,
            request={**wire, 'review_pin':command.review_pin.model_dump(mode='json'),
                'supporting_citations':[c.model_dump(mode='json') for c in command.supporting_citations]},
            budget_ref=SCOPED_BUDGET_REF, max_requests=1)
    from contracts.tender_review import TenderScopedAdviceV1
    try:
        result = generator(ctx, instructions=instructions, input_text=packet,
            json_schema=TenderScopedAdviceV1.model_json_schema(), before_send=before_send,
            capture=capture, budget_ref=SCOPED_BUDGET_REF)
        outcome = 'INVALID_OUTPUT'
        assessment = validate_scoped_advice(review, command.supporting_citations, result.parsed)
        raw = capture.get('raw_response', {})
        if raw.get('http_status') != 200 or TenderScopedAdviceV1.model_validate(
            json.loads(json.loads(raw['body'])['choices'][0]['message']['content'])) != assessment:
            raise ValueError('PROFESSIONAL_RESPONSE_INTERPRETATION_MISMATCH')
        outcome = 'COMPLETE'
    except Exception as exc:
        if 'request' not in capture:
            raise
        assessment = None;failure = type(exc).__name__
        if capture.get('raw_response', {}).get('http_status') == 200:
            outcome = 'INVALID_OUTPUT'
    value = TenderProfessionalResponseV1.create(organization_id=ctx.organization_id,
        workspace_id=ctx.workspace_id, run_id=SCOPED_BUDGET_REF, actor_ref=ctx.user_id,
        session_ref=owner._session, request_pin=capture['request'].pin(), review_pin=command.review_pin,
        completed_at=datetime.now(timezone.utc), outcome=outcome, assessment=assessment,
        provider='alibaba', model='qwen3.5-plus', provider_request_id=capture.get('provider_request_id'),
        raw_response=capture.get('raw_response', {}), usage=capture.get('usage', {}), failure_type=failure)
    owner._store.put(value)
    return read_scoped_response(owner, ctx, value)
