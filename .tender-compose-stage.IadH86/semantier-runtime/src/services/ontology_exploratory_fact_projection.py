"""Explicit, diagnostic source-only factual proposals and native A0 projection.

This conservative English grammar is deliberately incomplete. It never reads
reference artifacts and never asserts catalog admission. No model is invoked.
"""
from __future__ import annotations
import re
from itertools import permutations
from datetime import datetime
from contracts.ontology_building import ExploratoryGraphSnapshotV1
from contracts.ontology_artifact_integrity import create_exploratory_snapshot_integrity
from eos.artifact_hashing import content_hash

VERSION = 'lexical_explicit_org_facts.v1'
DEFINITIONS = {
    'core.located_in': {'meaning': 'Subject organization is explicitly located at object organization or place; no founding-location or country inference.', 'direction': 'organization_to_location', 'authority': 'canonical_identifier_only', 'profile_pins': None},
    'public_org.established_in_year': {'meaning': 'Subject organization explicitly came into existence in the object calendar year.', 'direction': 'organization_to_year', 'precision': 'YEAR', 'authority': 'proposed_only', 'admitted': False},
}
# A finite grammar, not broad NER or an assertion of general recall.
NAME = r'[A-Z][A-Za-z&-]*(?:\s+(?:[A-Z][A-Za-z&-]*|and|of|the|&))*'
CLAUSE = re.compile(r'\bEstablished\s+in\s+(?P<year>\d{4})\s*,\s*(?:the\s+)?(?P<org>'+NAME+r')\s*(?:\(\s*(?P<alias>[A-Z][A-Z0-9-]{1,15})\s*\))?\s+is\s+(?P<description>[^\n.!?]+)', re.ASCII)
LOCATION = re.compile(r'\blocated\s+at\s+(?:the\s+)?(?P<place>'+NAME+r')(?=\s*[.,;!?]|\s*$)', re.ASCII)
UNSAFE = re.compile(r'\b(not|never|plans?|planned|proposed|would|could|may|predecessor|relocat\w*|formerly)\b', re.I)

def produce(text: str) -> dict:
    entities=[]; mentions=[]; proposals=[]; unresolved=[]
    def entity(label,kind,alias=None):
        old=next((e for e in entities if e['label']==label and e['kind']==kind),None)
        if old: return old['entity_id']
        eid='entity:'+content_hash({'label':label,'kind':kind})
        aliases=[label]+([alias] if alias else [])
        entities.append({'entity_id':eid,'label':label,'kind':kind,'aliases':aliases,'precision':'YEAR' if kind=='TIME' else None})
        for value in aliases:
            for m in re.finditer(r'(?<!\w)'+re.escape(value)+r'(?!\w)',text):
                mentions.append({'mention_id':f'mention:{m.start()}:{m.end()}', 'entity_id':eid,'text':value,'start':m.start(),'end':m.end()})
        return eid
    for m in CLAUSE.finditer(text):
        quote=text[m.start():m.end()]
        if UNSAFE.search(quote):
            unresolved.append({'start':m.start(),'end':m.end(),'reason':'NONASSERTED_OR_AMBIGUOUS_CLAUSE','quote':quote});continue
        org=entity(m['org'].strip(),'ORG',m['alias']); year=entity(m['year'],'TIME')
        def propose(target,relation):
            proposals.append({'proposal_id':f'proposal:{len(proposals)}','subject_id':org,'object_id':target,'relation_type':relation,'start':m.start(),'end':m.end(),'quote':quote,'status':'PROPOSED','producer':VERSION,'precision':'YEAR' if relation.endswith('established_in_year') else None})
        propose(year,'public_org.established_in_year')
        loc=LOCATION.search(m['description'])
        if loc: propose(entity(loc['place'].strip(),'ORG'),'core.located_in')
    pairs=[{'pair_id':f'pair:{i}','subject_id':a['entity_id'],'object_id':b['entity_id']} for i,(a,b) in enumerate(permutations(entities,2))]
    for pair in pairs:
        pair['proposal_ids']=[p['proposal_id'] for p in proposals if (p['subject_id'],p['object_id'])==(pair['subject_id'],pair['object_id'])]
        pair['fate']='PROPOSED' if pair['proposal_ids'] else 'NOT_PROPOSED'
    return {'producer':VERSION,'producer_invocations':1,'source_hash':'sha256:'+__import__('hashlib').sha256(text.encode()).hexdigest(),'definitions':DEFINITIONS,'entities':entities,'mentions':mentions,'pairs':pairs,'proposals':proposals,'unresolved':unresolved,'rejected':[],'provider_attempts':[],'supplier_usd':0}

def project(*, text, output, document, evidence, identity, when: datetime):
    """Validate source binding and project actual proposals into the existing wire.

    Source-only caller owns IR and EvidenceRefs; this entry never accepts
    semantic_dimensions or reference triples. All stage outcomes are retained.
    """
    import hashlib
    from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_pin
    assert output['source_hash']==identity.source_hash=='sha256:'+hashlib.sha256(text.encode()).hexdigest()
    assert output['definitions']==DEFINITIONS and output['producer']==VERSION
    assert output['producer_invocations']==1 and not output['provider_attempts']
    assert len({e['entity_id'] for e in output['entities']})==len(output['entities'])
    assert len({(p['subject_id'],p['object_id']) for p in output['pairs']})==len(output['pairs'])
    assert len({p['proposal_id'] for p in output['proposals']})==len(output['proposals'])
    for entity in output['entities']:
        assert entity['entity_id']=='entity:'+content_hash({'label':entity['label'],'kind':entity['kind']})
        assert entity['precision']==('YEAR' if entity['kind']=='TIME' else None)
        if entity['kind']=='TIME': assert re.fullmatch(r'\d{4}',entity['label'],re.ASCII)
        assert entity['aliases'] and entity['aliases'][0]==entity['label']
    refs={}; judgments=[]
    for block,ev in zip(document.blocks,evidence,strict=True):
        evidence_ref_pin(ev)
        assert ev.source_identity_ref==identity.source_identity_ref
        assert (ev.organization_id,ev.workspace_id)==(identity.organization_id,identity.workspace_id)
        assert ev.selector.exact_quote==block.content
        assert ev.provenance['source_hash']==identity.source_hash
        assert text[block.structure['global_start_offset']:block.structure['global_end_offset']]==block.content
        refs[block.block_id]=ev.evidence_ref
    def anchor(start,end,quote):
        assert 0<=start<end<=len(text) and text[start:end]==quote
        matches=[b for b in document.blocks if b.structure['global_start_offset']<=start and end<=b.structure['global_end_offset']]
        assert len(matches)==1
        return refs[matches[0].block_id]
    node_refs={e['entity_id']:set() for e in output['entities']}
    for m in output['mentions']:
        node_refs[m['entity_id']].add(anchor(m['start'],m['end'],m['text']))
    # Reuse native exact-offset mention validation without widening Tender relations.
    from semantier.knowledge_feature_packs.relationship_extraction import validate_relationship_output
    native_mentions=[]
    for m in output['mentions']:
        block=next(b for b in document.blocks if b.structure['global_start_offset']<=m['start'] and m['end']<=b.structure['global_end_offset'])
        native_mentions.append({'mention_id':m['mention_id'],'element_anchor_id':block.block_id,'text':m['text'],'start_offset':m['start']-block.structure['global_start_offset'],'end_offset':m['end']-block.structure['global_start_offset'],'semantic_type':next(e['kind'] for e in output['entities'] if e['entity_id']==m['entity_id']),'confidence':1.0})
    validate_relationship_output({'mentions':native_mentions,'relations':[]},[{'anchor':{'anchor_id':b.block_id},'text':b.content} for b in document.blocks])
    edges=[]
    for p in output['proposals']:
        ref=anchor(p['start'],p['end'],p['quote'])
        subject=next(e for e in output['entities'] if e['entity_id']==p['subject_id'])
        target=next(e for e in output['entities'] if e['entity_id']==p['object_id'])
        assert subject['kind']=='ORG' and p['status']=='PROPOSED' and p['producer']==VERSION
        clause=CLAUSE.fullmatch(p['quote'])
        assert clause is not None and not UNSAFE.search(p['quote']) and clause['org'].strip()==subject['label']
        if p['relation_type']=='public_org.established_in_year':
            assert target['kind']=='TIME' and target['label']==clause['year'] and p['precision']=='YEAR'
        else:
            location=LOCATION.search(clause['description'])
            assert target['kind']=='ORG' and location is not None and location['place'].strip()==target['label'] and p['precision'] is None
        assert p['relation_type'] in DEFINITIONS and p['subject_id'] in node_refs and p['object_id'] in node_refs
        assert any((a['subject_id'],a['object_id'])==(p['subject_id'],p['object_id']) and p['proposal_id'] in a['proposal_ids'] for a in output['pairs'])
        judgments.append({'proposal_id':p['proposal_id'],'judgment':'EXACT_SPAN_VALID_NOT_ENTAILMENT','evidence_ref':ref})
        edges.append({'edge_id':p['proposal_id'],'source_node_id':p['subject_id'],'target_node_id':p['object_id'],'relation_type':p['relation_type'],'evidence_refs':(ref,)})
    nodes=[{'node_id':e['entity_id'],'node_kind':e['kind'],'label':e['label'],'evidence_refs':tuple(sorted(node_refs[e['entity_id']]))} for e in output['entities']]
    basis={'organization_id':identity.organization_id,'workspace_id':identity.workspace_id,'build_ref':'research:source-facts:'+output['source_hash'],'source_identity_ref':identity.source_identity_ref,'source_hash':identity.source_hash,'canonical_source_ir_ref':'research:ir:'+content_hash(document.model_dump(mode='json',by_alias=True)),'canonical_source_ir_hash':'sha256:'+content_hash(document.model_dump(mode='json',by_alias=True)),'nodes':nodes,'edges':edges,'unresolved_gap_ids':('diagnostic_grammar_incomplete','provisional_reference_no_human_truth'),'change_cause':'initial_exploration','triggering_ref':None}
    digest=content_hash(basis)
    snapshot=ExploratoryGraphSnapshotV1(snapshot_ref='exploratory-snapshot:'+digest,snapshot_hash='sha256:'+digest,created_at=when,**basis)
    integrity=create_exploratory_snapshot_integrity(snapshot=snapshot,producer_profile='source_first_build.v1',producer_version='semantier_source_first_exploratory_v3',recorded_at=when)
    return snapshot,integrity,judgments
