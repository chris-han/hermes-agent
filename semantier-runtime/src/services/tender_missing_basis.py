"""Read-only explanation of frozen evaluator checks; never evaluates legal facts."""
from datetime import datetime
from contracts.ontology_building import ArtifactPinV1
from eos.artifact_hashing import content_hash
from contracts.evidence_location import EvidenceRef
from contracts.ontology_validation import RuntimeSemanticEvaluationBundleV1

VERSION = 'tender_missing_basis_projection.v1'


def project_missing_basis(raw):
    """Only owner-frozen references are eligible. Incomplete old bindings stay unlinked.

    The enclosing preview/report hash binds this projection to its saved source,
    scope, subject and evaluation. No candidate-provision inventory is consulted.
    """
    if hasattr(raw, 'model_dump'):
        raw = raw.model_dump(mode='json')
    pins = {k: raw[k] for k in ('organization_id', 'workspace_id', 'session_ref',
        'target_artifact_pin', 'preparation_pin', 'source_identity_ref', 'source_hash',
        'canonical_source_ir_pin', 'subject')}
    result = dict(schema_version=VERSION, status='UNLINKED', context=pins, rules=[],
        limitations=['DEVELOPMENT / NOT LEGALLY CERTIFIED', 'POLICY_ADOPTION_NOT_ESTABLISHED'])
    try:
        result['rules'] = _rules(raw)
        result['status'] = 'LINKED'
    except (KeyError, ValueError, TypeError, StopIteration) as exc:
        result['rules'] = []
        result['limitations'].append('RULE_PROOF_BINDING_UNAVAILABLE')
        if exc.args == ('PRECEDENCE_EXPLANATION_UNAVAILABLE',):
            result['limitations'].append('PRECEDENCE_EXPLANATION_UNAVAILABLE')
    return result


def _rules(raw):
    binding = dict(raw['model_binding'])
    digest = binding.pop('binding_hash')
    if digest != 'sha256:' + content_hash(binding):
        raise ValueError('binding hash')
    if binding.get('source_role') not in {None, 'screening_reference', 'proposed_institutional_policy'}:
        raise ValueError('unrecognized source role')
    evaluation = RuntimeSemanticEvaluationBundleV1.model_validate(raw['evaluation']).model_dump(mode='json')
    hash_basis = {k: evaluation[k] for k in ('execution_epoch_ref', 'plan_ref', 'plan_hash', 'result',
        'observed_facts', 'target_evidence_refs', 'candidate_rule_evaluations', 'justification')}
    if 'all_rule_justifications' in evaluation:
        hash_basis['all_rule_justifications'] = evaluation['all_rule_justifications']
    digest = content_hash(dict(hash_basis, evaluated_at=datetime.fromisoformat(evaluation['evaluated_at'].replace('Z', '+00:00')).isoformat()))
    if (evaluation['bundle_hash'], evaluation['bundle_ref']) != ('sha256:'+digest, 'runtime-semantic-evaluation:'+digest):
        raise ValueError('evaluation identity')
    if ((binding['organization_id'], binding['workspace_id']) != (raw['organization_id'], raw['workspace_id'])
        or (evaluation['organization_id'], evaluation['workspace_id']) != (raw['organization_id'], raw['workspace_id'])
        or binding['model_pin']['artifact_ref'] != evaluation['plan_ref']
        or binding['model_pin']['artifact_hash'] != evaluation['plan_hash']
        or evaluation['target_evidence_refs'] != [raw['subject']['evidence_ref']]
        or not binding['source_version']):
        raise ValueError('context binding')
    rules = {r['rule_id']: r for r in binding['rules']}
    proofs = evaluation.get('all_rule_justifications', [evaluation['justification']])
    checks = evaluation['candidate_rule_evaluations']
    if len(rules) != len(binding['rules']) or len(proofs) != len(checks) or set(rules) != {c['rule_id'] for c in checks}:
        raise ValueError('rule proof inventory')
    sources = {s['evidence']['evidenceRef']: s for s in binding['source_evidence']}
    if len(sources) != len(binding['source_evidence']):
        raise ValueError('duplicate source')
    definitions = {d['fact_ref']: d for d in binding['fact_definitions']}
    if len(definitions) != len(binding['fact_definitions']):
        raise ValueError('ambiguous fact vocabulary')
    output = []
    for check, proof in zip(checks, proofs, strict=True):
        rule = rules[check['rule_id']]
        body = {k: v for k, v in rule.items() if k not in {'rule_hash', 'frame_hash'}}
        if (rule['rule_hash'] != 'sha256:' + content_hash(body)
            or proof['rule_refs'] != [check['rule_id']] or proof['result'] != check['outcome']):
            raise ValueError('rule proof mismatch')
        if not set(rule['evidence_refs']).issubset(sources):
            raise ValueError('rule source inventory')
        for ref in rule['evidence_refs']:
            source = sources[ref]
            exact = EvidenceRef.model_validate(source['evidence'])
            identity = source['identity']
            ir = ArtifactPinV1.model_validate(source['canonical_source_ir'])
            if (source['status'] != 'exact' or ir.artifact_kind != 'canonical_source_ir'
                or exact.selector_hash != exact.selector.selector_hash()
                or identity['sourceIdentityRef'] != exact.source_identity_ref
                or identity['sourceHash'] != binding['source_hash']
                or identity.get('sourceVersion') != binding['source_version']
                or (identity['organizationId'], identity['workspaceId']) != (raw['organization_id'], raw['workspace_id'])
                or (exact.organization_id, exact.workspace_id) != (raw['organization_id'], raw['workspace_id'])):
                raise ValueError('source identity')
        reason = proof['reason_code']
        conditions = []
        selected = []
        if reason == 'QUALIFIED_INPUT_NOT_ESTABLISHED':
            selected = [p for p in check.get('input_requirement_results', []) if p['result'] != 'SATISFIED']
            expected = rule.get('input_requirements') or []
            if not selected or [p['predicate_id'] for p in check.get('input_requirement_results', [])] != [p['predicate_id'] for p in expected]:
                raise ValueError('qualification inventory')
        elif reason == 'MISSING_MATERIAL_INPUT':
            if any(p['result'] in {'UNKNOWN', 'UNSUPPORTED'} for relation in check.get('precedence_results', []) for p in relation['condition_results']):
                # This binding carries rule predicates, not a joined precedence
                # provision. Do not imply a complete ordinary-input inventory.
                raise ValueError('PRECEDENCE_EXPLANATION_UNAVAILABLE')
            # Only unresolved exception alternatives without a false conjunct
            # contribute to this reason; defeated groups are not missing evidence.
            exception_results = check['exception_results']
            if rule.get('exception_groups') is not None:
                by_id = {p['predicate_id']: p for p in exception_results}
                exception_results = [p for g in rule['exception_groups']
                    if not any(by_id[ref]['result'] == 'FAILED' for ref in g['predicate_ids'])
                    for ref in g['predicate_ids'] for p in [by_id[ref]]]
            selected = [p for p in (*check['predicate_results'], *exception_results) if p['result'] == 'UNKNOWN']
        if reason == 'MISSING_MATERIAL_INPUT' and not selected:
            raise ValueError('MATERIAL_INPUT_EXPLANATION_UNAVAILABLE')
        for p in selected:
            declared = next(x for x in (*rule['predicates'], *rule['exception_predicates'], *(rule.get('input_requirements') or [])) if x['predicate_id'] == p['predicate_id'])
            if any(declared.get(k) != p.get(k) for k in ('fact_ref', 'operator', 'ir_node_ref', 'evidence_refs', 'expected_value')):
                raise ValueError('predicate mismatch')
            definition = definitions[p['fact_ref']]
            refs = p['evidence_refs']
            if not definition['evidence_refs'] or not refs or not set(refs).issubset(rule['evidence_refs']) or not set(definition['evidence_refs']).issubset(sources):
                raise ValueError('fact source missing')
            linked = []
            for ref in refs:
                source = sources[ref]
                identity, evidence = source['identity'], source['evidence']
                exact = EvidenceRef.model_validate(evidence)
                if exact.selector_hash != exact.selector.selector_hash() or (exact.organization_id, exact.workspace_id) != (raw['organization_id'], raw['workspace_id']):
                    raise ValueError('selector or evidence scope')
                if (source['status'] != 'exact' or identity['sourceHash'] != binding['source_hash']
                    or identity['sourceIdentityRef'] != evidence['sourceIdentityRef']
                    or (identity['organizationId'], identity['workspaceId']) != (raw['organization_id'], raw['workspace_id'])
                    or not evidence['selector']['exactQuote'] or not source['canonical_source_ir']['artifact_hash']):
                    raise ValueError('exact source required')
                linked.append(source)
            conditions.append(dict(fact_ref=p['fact_ref'], predicate_id=p['predicate_id'],
                requirement_kind=('MANDATORY_QUALIFICATION' if reason == 'QUALIFIED_INPUT_NOT_ESTABLISHED' else 'EXCEPTION_INPUT' if p in check['exception_results'] else 'MATERIAL_INPUT'),
                observed_state='UNSUPPORTED' if p['result']=='UNSUPPORTED' else 'MISSING' if p['observed_value'] is None else 'NEEDS_REVIEW',
                check=p, definition=definition['definition'], sources=linked,
                effect=('Required before a qualified conclusion; establishing this condition alone does not settle the rule.' if reason == 'QUALIFIED_INPUT_NOT_ESTABLISHED' else 'This unresolved material check contributes to UNKNOWN; further exception or precedence checks may remain.'),
                recommended_evidence='Check source-backed material establishing this fact; no specific document type is established.'))
        output.append(dict(rule_id=check['rule_id'], rule_hash=rule['rule_hash'], outcome=check['outcome'],
            reason_code=reason, model_pin=binding['model_pin'], source_version=binding['source_version'],
            source_role=binding.get('source_role', 'DEVELOPMENT_SOURCE'), proof=proof,
            evaluation_pin=dict(artifact_ref=evaluation['bundle_ref'], artifact_hash=evaluation['bundle_hash']),
            jointly_required=reason == 'QUALIFIED_INPUT_NOT_ESTABLISHED', conditions=conditions))
    return output
