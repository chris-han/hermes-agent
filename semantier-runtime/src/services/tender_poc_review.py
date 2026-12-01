"""Bounded advisory screening over exact native sources; never legal activation.

This source pattern prepares a review question, not a model verdict or full
procurement assessment. Retained reads validate pins without parsing/inference.
"""
from hashlib import sha256
import re
from uuid import uuid4

from contracts.tender_review import TenderPocReviewV1, TenderPocFindingV1, DocumentaryOccurrenceV1
from contracts.canonical_source_ir import content_hash
from semantier.knowledge_feature_packs.evidence_selector_builder import build_evidence_selector, evidence_ref_for_block
from semantier.knowledge_feature_packs.evidence_resolver import resolve_evidence_ref
from semantier.knowledge_feature_packs.tender_reasoning import candidate_decision_basis
from semantier.semantica_context_graph.artifact_repository import ContextGraphArtifactRepository


def occurrence(identity, document, pin, block, quote=None, role='source'):
    quote = block.content if quote is None else quote
    if not isinstance(block.content, str) or block.content.count(quote) != 1:
        raise ValueError('POC_SOURCE_QUOTE_NOT_UNIQUE')
    start = block.content.index(quote)
    selector = build_evidence_selector(document, block).model_copy(update={
        'exact_quote': quote, 'normalized_quote': ' '.join(quote.split()).casefold(),
        'prefix': block.content[max(0, start-48):start], 'suffix': block.content[start+len(quote):start+len(quote)+48]})
    evidence = evidence_ref_for_block(document, block, source_identity=identity,
        evidence_role=role, created_at=identity.created_at, selector=selector)
    evidence = evidence.model_copy(update={'provenance': {**evidence.provenance,
        'start_offset': start, 'end_offset': start+len(quote),
        'canonical_source_ir_ref': pin.artifact_ref, 'canonical_source_ir_hash': pin.artifact_hash,
        'source_version': identity.source_version}})
    result = resolve_evidence_ref(evidence, document, artifact_ref=pin.artifact_ref, selector_hash=evidence.selector_hash)
    if result.status != 'exact':
        raise ValueError('POC_EXACT_EVIDENCE_UNAVAILABLE')
    return DocumentaryOccurrenceV1(identity=identity, canonical_source_ir_pin=pin, evidence=evidence,
        location=result.location, exact_quote=quote, quote_hash='sha256:'+sha256(quote.encode()).hexdigest())


def select_source_patterns(identity, document, pin, rule_identity, rule_document, rule_pin):
    """Only source-supported bounded patterns; keyword presence never proves harm."""
    findings = []
    for block in document.blocks:
        if not isinstance(block.content, str):
            continue
        # Preserve the OR route and conditional authorization as one source span.
        match = re.search(r'2\.5\s*仅限于所投产品原厂商参与磋商或其授权的代理商参与磋商两种方式之一。供应商\s*如为代理商，需提供设备原厂商出具的针对本项目产品的授权书。', block.content)
        technical = block.content.startswith('墙面饰面等基层应选用') and 'B1' in block.content
        if not match and not technical:
            continue
        cells = [b for b in rule_document.blocks if b.block_type == 'cell' and isinstance(b.content,str)
                 and ('不接受代理商' if match else '不允许替代') in b.content
                 and b.structure.get('columnOrdinal') == 2]
        if len(cells) != 1:
            raise ValueError('POC_SCREENING_CELL_NOT_UNIQUE')
        source = occurrence(identity, document, pin, block, match.group() if match else block.content)
        screening = occurrence(rule_identity, rule_document, rule_pin, cells[0], role='reference_example')
        context = tuple(occurrence(identity, document, pin, b) for b in document.blocks
            if isinstance(b.content,str) and ('防火涂料' in b.content or '阻燃处理' in b.content or '防火处理' in b.content)) if technical else ()
        if match:
            preceding=block.content[:match.start()]
            start=preceding.find('二、供应商资格要求')
            if start >= 0:
                context=(occurrence(identity,document,pin,block,preceding[start:].rstrip()),)
        findings.append(dict(finding_id='supplier-participation' if match else 'fire-safety-material',
            title='Supplier Participation Requirement' if match else 'B1 Fire-safety Material Requirement',
            status='REVIEW_REQUIRED' if match else 'NOT_ESTABLISHED', source=source, screening=screening,
            supporting_context=context,
            why_this_matters=('Manufacturer authorization may warrant examination of its necessity and competitive impact. The screening cell mentions not accepting agents, while this tender permits authorized agents; these are not equivalent.' if match else
                'B1 is a technical fire-safety material requirement. Mandatory wording alone does not establish discriminatory supplier eligibility or illegality. Treatment examples in the source remain relevant.'),
            conditions=(('Manufacturer OR manufacturer-authorized agent may participate.', 'Agents require manufacturer authorization for this project’s products.') if match else
                ('This clause concerns material fire performance, not supplier identity.', 'Read the original treatment and material examples; they do not establish that every substitution is permitted.')),
            unknowns=('Applicable procurement regime and legal basis', 'Technical necessity and justification', 'Actual supplier and market facts', 'Validity and application of other eligibility conditions; further exceptions and alternative routes') if match else
                ('Applicable standard and current legal version', 'Technical necessity and scope of permitted treatment or alternatives', 'Other procurement conditions and supplier/market facts'),
            next_action=('Inspect the authorization requirement and determine whether it is necessary for this procurement.' if match else
                'Check the applicable fire-safety standard, technical necessity and the source’s specified treatment options before assessing competition effects.')))
    if not findings:
        raise ValueError('POC_PATTERN_NOT_COVERED_NO_COMPLIANCE_CONCLUSION')
    return findings


def _repository(ctx):
    from semantier.knowledge_feature_packs.semantica_adapter import _ensure_vendored_semantica_importable
    _ensure_vendored_semantica_importable()
    return ContextGraphArtifactRepository(ctx.workspace_root, organization_id=ctx.organization_id, workspace_id=ctx.workspace_id)


def _graph(ctx, finding):
    from semantier.knowledge_feature_packs.semantica_adapter import _ensure_vendored_semantica_importable
    _ensure_vendored_semantica_importable()
    from semantica.context import ContextGraph
    graph = ContextGraph(advanced_analytics=False)
    graph.graph_id = 'tender-sensitive'
    def node(key, content, refs=(), **properties):
        return dict(id=key, content=content, type='concept', properties={
            'evidence_refs':[r.model_dump(mode='json',by_alias=True) for r in refs],
            'binding':'SOURCE_BOUND' if refs else 'UNBOUND_CANDIDATE', **properties})
    target, rule = finding['source'].evidence, finding['screening'].evidence
    graph.add_nodes([node('clause', finding['source'].exact_quote, [target]),
        node('poc', finding['screening'].exact_quote, [rule], authority='POC_SCREENING_GUIDANCE_NOT_LAW'),
        node('question', finding['why_this_matters']),
        node('condition', ' '.join(finding['conditions']), [target], observation='technical_requirement' if finding['status']=='NOT_ESTABLISHED' else 'supplier_participation'),
        node('exceptions', ' '.join(finding['unknowns']), epistemic_status='UNKNOWN'),
        node('law', 'Legal applicability and validity not established', epistemic_status='UNKNOWN')])
    edges=[('screen','clause','poc','screened_by'),('question','clause','question','indicates'),
        ('condition','question','condition','conditioned_on'),('exceptions','question','exceptions','potentially_exempted_by'),
        ('law','question','law','needs_external_confirmation')]
    if finding['status']=='NOT_ESTABLISHED':
        edges.append(('technical-limit','question','condition','contradicted_or_limited_by'))
    graph.add_edges([dict(id=i,source=s,target=t,type=k,metadata={'binding':'CANDIDATE_SCREENING_ONLY'}) for i,s,t,k in edges])
    repo=_repository(ctx)
    meta=repo.create_checkpoint(graph, lineage_id='poc-'+finding['finding_id'], graph_id=graph.graph_id,
        graph_version='poc-'+uuid4().hex,
        artifact_kind='candidate',semantica_commit='vendored-local',
        source_manifest_hash='sha256:'+content_hash([finding['source'].identity.model_dump(mode='json'),finding['screening'].identity.model_dump(mode='json')]),created_by_user_id=ctx.user_id)
    basis=candidate_decision_basis(repository=repo,artifact_id=meta.artifact_id,graph_version=meta.graph_version,graph_hash=meta.content_hash,clause_id='clause')
    if basis['status'] != finding['status']:
        raise ValueError('POC_BASIS_STATUS_MISMATCH')
    return dict(graph_artifact_id=meta.artifact_id,graph_version=meta.graph_version,graph_hash=meta.content_hash,selection_hash=basis['selectionHash'])


def create(owner, ctx, command):
    cursor=owner._cursor(ctx,command.cursor_ref)
    if cursor.revision != command.expected_material_context_revision:
        raise ValueError('STALE_MATERIAL_CONTEXT')
    target=owner._target(ctx,cursor,command.target_artifact_pin,command.preparation_pin)
    _,prep,identity,document,_=target
    rule_identity,rule_document=owner._preparation.resolve_design_source(ctx=ctx,
        artifact_pin=command.screening_artifact_pin,preparation_pin=command.screening_preparation_pin)
    rule_prep=owner._preparation.resolve(ctx=ctx,artifact_pin=command.screening_artifact_pin,
        preparation_pin=command.screening_preparation_pin,purpose='DESIGN_SOURCE')
    if rule_identity.source_identity_ref == identity.source_identity_ref:
        raise ValueError('POC_SEPARATE_SCREENING_SOURCE_REQUIRED')
    for row in owner._rows(ctx, command.target_artifact_pin, 'tender_poc_review.v1', 100):
        previous = TenderPocReviewV1.model_validate_json(row[0])
        if (previous.preparation_pin, previous.screening_artifact_pin, previous.screening_preparation_pin) == (command.preparation_pin, command.screening_artifact_pin, command.screening_preparation_pin):
            return read(owner, ctx, previous.pin())
    selected=select_source_patterns(identity,document,prep.canonical_source_ir_pin,rule_identity,rule_document,rule_prep.canonical_source_ir_pin)
    findings=[TenderPocFindingV1(**f,**_graph(ctx,f)) for f in selected]
    # Recheck the selected material immediately before persistence.
    current=owner._cursor(ctx,command.cursor_ref)
    if current.cursor_head_hash != cursor.cursor_head_hash:
        raise ValueError('STALE_MATERIAL_CONTEXT')
    value=TenderPocReviewV1.create(**owner._basis(ctx,target),request_id='poc:'+content_hash(command.model_dump(mode='json')),
        idempotency_key='poc:'+content_hash(command.model_dump(mode='json')),
        screening_artifact_pin=command.screening_artifact_pin.model_dump(mode="json"),screening_preparation_pin=command.screening_preparation_pin.model_dump(mode="json"),
        findings=[f.model_dump(mode="json") for f in findings],limitations=('Bounded source screening; no model inference or full-document legal assessment.',
            'POC guidance is not statutory law. Candidate reasoning is not admitted or activated knowledge.'))
    owner._store.put(value)
    return value


def read(owner,ctx,pin):
    value=owner._get(ctx,pin,TenderPocReviewV1)
    # Exact historical preparations, never latest substitutions.
    target_identity,target_doc=owner._preparation.resolve_runtime_target(ctx=ctx,artifact_pin=value.target_artifact_pin,preparation_pin=value.preparation_pin)
    rule_identity,rule_doc=owner._preparation.resolve_design_source(ctx=ctx,artifact_pin=value.screening_artifact_pin,preparation_pin=value.screening_preparation_pin)
    target_prep=owner._preparation.resolve(ctx=ctx,artifact_pin=value.target_artifact_pin,preparation_pin=value.preparation_pin,purpose='RUNTIME_TARGET')
    rule_prep=owner._preparation.resolve(ctx=ctx,artifact_pin=value.screening_artifact_pin,preparation_pin=value.screening_preparation_pin,purpose='DESIGN_SOURCE')
    if (value.source_identity_ref,value.source_hash,value.canonical_source_ir_pin) != (target_identity.source_identity_ref,target_identity.source_hash,target_prep.canonical_source_ir_pin):
        raise ValueError('POC_TARGET_BINDING_MISMATCH')
    from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_pin
    repo=_repository(ctx)
    for finding in value.findings:
        for item,identity,document,role in [(finding.source,target_identity,target_doc,'source'),(finding.screening,rule_identity,rule_doc,'reference_example'),*((x,target_identity,target_doc,'source') for x in finding.supporting_context)]:
            if item.identity != identity or item.evidence is None or item.evidence.evidence_role != role or item.canonical_source_ir_pin != (rule_prep if role == 'reference_example' else target_prep).canonical_source_ir_pin:
                raise ValueError('POC_SOURCE_BINDING_MISMATCH')
            evidence_ref_pin(item.evidence)
            result=resolve_evidence_ref(item.evidence,document,artifact_ref=item.canonical_source_ir_pin.artifact_ref,selector_hash=item.evidence.selector_hash)
            if result.status != 'exact' or result.matched_text != item.exact_quote or result.location != item.location:
                raise ValueError('POC_EVIDENCE_BINDING_MISMATCH')
        basis=candidate_decision_basis(repository=repo,artifact_id=finding.graph_artifact_id,graph_version=finding.graph_version,graph_hash=finding.graph_hash,clause_id='clause')
        if basis['selectionHash'] != finding.selection_hash or basis['status'] != finding.status:
            raise ValueError('POC_GRAPH_BINDING_MISMATCH')
        expected={finding.source.evidence.evidence_ref,finding.screening.evidence.evidence_ref}
        if {r['evidenceRef'] for r in basis['evidenceRefs']} != expected:
            raise ValueError('POC_GRAPH_SOURCE_MISMATCH')
    return value
