"""Research-scoped typed semantic proposal verification and native A0 projection.

Authoritative Tender relation schema remains closed. Deterministic grounding
checks syntax/identity witnesses, not entailment. Independent source audit owns
semantic quality. No provider is imported or called by this module.
"""
from __future__ import annotations
import hashlib,re,copy
from itertools import permutations
from datetime import datetime
from eos.artifact_hashing import content_hash
from services.ontology_exploratory_fact_projection import DEFINITIONS
VERSION='source_grounded_semantic_org_facts.v1'
VERIFIER_REVISION='research_semantic_grounding.v2'
def object_schema(properties):return {'type':'object','additionalProperties':False,'properties':properties,'required':list(properties)}
def array(items,max_items):return {'type':'array','items':items,'maxItems':max_items}
STR={'type':'string'};NULLSTR={'type':['string','null']};CONF={'type':'number','minimum':0,'maximum':1}
ENTITY=object_schema({'entity_id':STR,'label':STR,'type':{'enum':['ORG','LOC','TIME']},'aliases':array(STR,16),'identity_status':{'enum':['SOURCE_SUPPORTED','UNRESOLVED']},'precision':{'enum':['YEAR','NONE']},'confidence':CONF})
MENTION=object_schema({'mention_id':STR,'entity_id':STR,'paragraph':{'type':'integer','minimum':0},'text':STR,'source_quote':STR,'role':{'enum':['NAME','ALIAS','COREFERENCE']},'antecedent_id':NULLSTR})
EVIDENCE=object_schema({'paragraph':{'type':'integer','minimum':0},'quote':STR})
RELATION=object_schema({'relation_id':STR,'subject_id':STR,'object_id':STR,'relation_type':{'enum':list(DEFINITIONS)},'argument_mention_ids':array(STR,16),'evidence':array(EVIDENCE,8),'status':{'enum':['PROPOSED','REJECTED','ABSTAIN','UNRESOLVED']},'polarity':{'enum':['POSITIVE','NEGATIVE','HYPOTHETICAL','UNKNOWN']},'temporal_scope':{'enum':['CURRENT','HISTORICAL','FOUNDING_LOCATION','UNKNOWN']},'temporal_precision':{'enum':['YEAR','NONE','UNKNOWN']},'source_temporal_literal':NULLSTR,'confidence':CONF,'reason':STR})
SCHEMA=object_schema({'entities':array(ENTITY,48),'mentions':array(MENTION,120),'relations':array(RELATION,48),'unresolved_notes':array(STR,24)})
PRONOUN=re.compile(r'^(it|its|they|their|them|he|she|this|that|the (company|school|organization|organisation|institute|fund))$',re.I)
TRAILING_DISAMBIGUATOR=re.compile(r'^\s*,\s*[A-Z](?:\.[A-Z])+\s*\.')

def input_text(document):
 """Original full paragraphs and stable ordinal only; no labels/reference data."""
 import json
 return json.dumps({'paragraphs':[{'paragraph':b.ordinal,'text':b.content} for b in document.blocks],'relation_definitions':DEFINITIONS},ensure_ascii=False,sort_keys=True)

def verify(raw,*,text,document):
 import jsonschema
 jsonschema.validate(raw,SCHEMA)
 blocks={b.ordinal:b for b in document.blocks};rejected=[];unresolved=[];valid_mentions={};raw_mentions={};bad_entities={};entities=[]
 def reject(kind,rid,reason,record):rejected.append({'candidate_id':rid,'kind':kind,'reason':reason,'status':'REJECTED','raw':copy.deepcopy(record)})
 def span(paragraph,quote,needle=None):
  if paragraph not in blocks or not quote:raise ValueError('SOURCE_PARAGRAPH_OR_QUOTE_MISSING')
  block=blocks[paragraph];body=block.content;pos=body.find(quote)
  if pos<0:raise ValueError('QUOTE_NOT_IN_SOURCE')
  if body.find(quote,pos+1)>=0:raise ValueError('AMBIGUOUS_QUOTE')
  end=pos+len(quote)
  if needle is not None:
   off=quote.find(needle)
   if not needle or off<0:raise ValueError('MENTION_NOT_IN_QUOTE')
   if quote.find(needle,off+1)>=0:raise ValueError('AMBIGUOUS_MENTION')
   pos+=off;end=pos+len(needle)
  start=block.structure['global_start_offset']+pos;finish=block.structure['global_start_offset']+end
  if text[start:finish]!=(needle if needle is not None else quote):raise ValueError('GLOBAL_OFFSET_MISMATCH')
  return {'start':start,'end':finish,'block_id':block.block_id,'paragraph':paragraph}
 raw_entities={}
 for e in raw['entities']:
  if e['entity_id'] in raw_entities:raise ValueError('DUPLICATE_ENTITY_ID')
  raw_entities[e['entity_id']]=e
 for m in raw['mentions']:
  if m['mention_id'] in raw_mentions:raise ValueError('DUPLICATE_MENTION_ID')
  raw_mentions[m['mention_id']]=m
  try:
   if m['entity_id'] not in raw_entities:raise ValueError('ENTITY_ENDPOINT_MISSING')
   bound=span(m['paragraph'],m['source_quote'],m['text'])
   valid_mentions[m['mention_id']]={**m,**bound}
  except ValueError as exc:reject('mention',m['mention_id'],str(exc),m)
 for e in raw['entities']:
  eid=e['entity_id'];ms=[m for m in valid_mentions.values() if m['entity_id']==eid];reason=None
  if e['identity_status']!='SOURCE_SUPPORTED':reason='ENTITY_IDENTITY_UNRESOLVED'
  elif not any(m['role']=='NAME' and m['text']==e['label'] for m in ms):reason='NAME_IDENTITY_NOT_GROUNDED'
  elif PRONOUN.fullmatch(e['label']):reason='PRONOUN_IS_NOT_NAMED_ENTITY'
  elif e['type']=='TIME' and (not re.fullmatch(r'\d{4}',e['label']) or e['precision']!='YEAR'):reason='INVALID_YEAR_PRECISION'
  elif e['type']!='TIME' and e['precision']!='NONE':reason='INVENTED_ENTITY_PRECISION'
  elif e['type']=='LOC' and any(TRAILING_DISAMBIGUATOR.match(text[m['end'] : m['end']+24]) for m in ms if m['role']=='NAME'):reason='TRUNCATED_GEOGRAPHIC_IDENTITY'
  if reason:bad_entities[eid]=reason;reject('entity',eid,reason,e);continue
  aliases=[]
  for alias in e['aliases']:
   if alias==e['label']:continue
   ams=[m for m in ms if m['role']=='ALIAS' and m['text']==alias];named=[m for m in ms if m['role']=='NAME' and m['text']==e['label']]
   explicit=any(a['paragraph']==n['paragraph'] and (re.search(re.escape(e['label'])+r'\s*\(\s*'+re.escape(alias)+r'\s*\)',blocks[a['paragraph']].content) or re.search(re.escape(e['label'])+r'\s*,\s*'+re.escape(alias)+r'\s*,',blocks[a['paragraph']].content) or ('also known as' in blocks[a['paragraph']].content.lower() and abs(a['start']-n['start'])<200)) for a in ams for n in named)
   if explicit:aliases.append(alias)
   else:unresolved.append({'kind':'alias','entity_id':eid,'text':alias,'reason':'ALIAS_IDENTITY_NOT_EXPLICIT'})
  entities.append({'entity_id':eid,'label':e['label'],'kind':e['type'],'aliases':[e['label']]+aliases,'precision':'YEAR' if e['type']=='TIME' else None,'confidence':e['confidence']})
 accepted_ids={e['entity_id'] for e in entities};mentions=[];seen_spans=set()
 for mid,m in valid_mentions.items():
  try:
   if m['entity_id'] not in accepted_ids:raise ValueError('ENTITY_REJECTED')
   e=next(e for e in entities if e['entity_id']==m['entity_id'])
   if m['role']=='ALIAS' and m['text'] not in e['aliases']:raise ValueError('UNSUPPORTED_ALIAS')
   if m['role']=='COREFERENCE':
    ant=valid_mentions.get(m['antecedent_id'])
    if ant is None or ant['entity_id']!=m['entity_id'] or ant['role'] not in ['NAME','ALIAS'] or ant['start']>=m['start'] or ant['text'] not in e['aliases']:raise ValueError('UNSUPPORTED_COREFERENCE_ANTECEDENT')
   elif m['role']=='ALIAS' and m['antecedent_id'] is not None:
    ant=valid_mentions.get(m['antecedent_id'])
    if ant is None or ant['entity_id']!=m['entity_id'] or ant['role']!='NAME':raise ValueError('UNSUPPORTED_ALIAS_ANTECEDENT')
   elif m['antecedent_id'] is not None:raise ValueError('UNEXPECTED_ANTECEDENT')
   if (m['start'],m['end']) in seen_spans:raise ValueError('DUPLICATE_MENTION_SPAN')
   seen_spans.add((m['start'],m['end']));mentions.append({'mention_id':mid,'entity_id':m['entity_id'],'text':m['text'],'start':m['start'],'end':m['end'],'role':m['role'],'antecedent_id':m['antecedent_id'],'block_id':m['block_id']})
  except ValueError as exc:reject('mention',mid,str(exc),m)
 grounded_ids={m['entity_id'] for m in mentions}
 for e in entities:
  if e['entity_id'] not in grounded_ids:reject('entity',e['entity_id'],'ALL_MENTIONS_REJECTED',e)
 entities=[e for e in entities if e['entity_id'] in grounded_ids];accepted_ids &= grounded_ids
 mids={m['mention_id']:m for m in mentions};proposals=[];relations_seen=set();dispositions=[]
 for r in raw['relations']:
  rid=r['relation_id']
  if rid in relations_seen:raise ValueError('DUPLICATE_RELATION_ID')
  relations_seen.add(rid)
  try:
   if r['status']!='PROPOSED':raise ValueError('MODEL_'+r['status'])
   if r['polarity']!='POSITIVE':raise ValueError('NON_POSITIVE_OR_UNCERTAIN')
   if r['temporal_scope'] in ['FOUNDING_LOCATION','UNKNOWN']:raise ValueError('FOUNDING_LOCATION_OR_TEMPORAL_UNCERTAINTY')
   if r['subject_id'] not in accepted_ids or r['object_id'] not in accepted_ids:raise ValueError('RELATION_ENDPOINT_REJECTED')
   if r['subject_id']==r['object_id']:raise ValueError('SELF_RELATION')
   sub=next(e for e in entities if e['entity_id']==r['subject_id']);tar=next(e for e in entities if e['entity_id']==r['object_id'])
   if sub['kind']!='ORG':raise ValueError('DIRECTION_DOMAIN_NOT_ORGANIZATION')
   if r['relation_type']=='public_org.established_in_year':
    if tar['kind']!='TIME' or tar['precision']!='YEAR' or r['temporal_precision']!='YEAR':raise ValueError('DIRECTION_RANGE_OR_YEAR_PRECISION')
   elif tar['kind'] not in ['ORG','LOC'] or r['temporal_precision']!='NONE':raise ValueError('DIRECTION_RANGE_OR_LOCATION_PRECISION')
   if not r['evidence']:raise ValueError('RELATION_EVIDENCE_MISSING')
   spans=[{**span(x['paragraph'],x['quote']),'quote':x['quote']} for x in r['evidence']]
   evidence_text=' '.join(s['quote'] for s in spans)
   if re.search(r'\b(?:not|never)\s+(?:founded|established|formed|created|located|based|headquartered|situated)\b|\b(?:plans? to|would be|may be|could be)\b',evidence_text,re.I):raise ValueError('SOURCE_NEGATION_OR_MODALITY')
   if r['relation_type']=='core.located_in' and re.search(r'\b(?:founded|established|created|formed)\b',evidence_text,re.I) and not re.search(r'\b(?:located|based|headquartered|situated|home)\b',evidence_text,re.I):raise ValueError('FOUNDING_LOCATION_NOT_CURRENT_LOCATION')
   args=[mids[x] for x in r['argument_mention_ids'] if x in mids and mids[x]['entity_id'] in {r['subject_id'],r['object_id']}]
   if not {r['subject_id'],r['object_id']}<={a['entity_id'] for a in args}:raise ValueError('ARGUMENT_IDENTITY_WITNESS_MISSING')
   if any(not any(e['start']<=a['start']<a['end']<=e['end'] for e in spans) for a in args):raise ValueError('ARGUMENT_OUTSIDE_EVIDENCE')
   for a in args:
    if a['role']=='COREFERENCE':
     ant=valid_mentions[a['antecedent_id']];witness={**span(ant['paragraph'],ant['source_quote']),'quote':ant['source_quote']}
     if witness not in spans:spans.append(witness)
   if r['source_temporal_literal'] and not any(r['source_temporal_literal'] in e['quote'] for e in spans):raise ValueError('INVENTED_TEMPORAL_LITERAL')
   p={'proposal_id':rid,'subject_id':r['subject_id'],'object_id':r['object_id'],'relation_type':r['relation_type'],'start':min(s['start'] for s in spans),'end':max(s['end'] for s in spans),'quote':text[min(s['start'] for s in spans):max(s['end'] for s in spans)],'evidence_spans':spans,'argument_mention_ids':[a['mention_id'] for a in args],'context_mention_ids':[mid for mid in r['argument_mention_ids'] if mid not in {a['mention_id'] for a in args}],'status':'PROPOSED','producer':VERSION,'precision':'YEAR' if tar['kind']=='TIME' else None,'scope':'HISTORICAL' if r['temporal_scope']=='HISTORICAL' else None,'source_temporal_literal':r['source_temporal_literal'],'confidence':r['confidence'],'semantic_support':'MODEL_HYPOTHESIS_NOT_ENTAILMENT_PROOF'}
   proposals.append(p);dispositions.append({'relation_id':rid,'fate':'EMITTED_FOR_EXPLORATION','reason':'DETERMINISTIC_GROUNDING_VALID_NOT_ENTAILMENT'})
  except ValueError as exc:
   reject('relation',rid,str(exc),r);dispositions.append({'relation_id':rid,'fate':'REJECTED_OR_ABSTAINED','reason':str(exc)})
 for note in raw['unresolved_notes']:unresolved.append({'kind':'model_note','reason':note})
 pairs=[{'pair_id':f'pair:{i}','subject_id':a['entity_id'],'object_id':b['entity_id'],'proposal_ids':[p['proposal_id'] for p in proposals if (p['subject_id'],p['object_id'])==(a['entity_id'],b['entity_id'])]} for i,(a,b) in enumerate(permutations(entities,2))]
 for pair in pairs:pair['fate']='PROPOSED' if pair['proposal_ids'] else 'NOT_PROPOSED'
 return {'producer':VERSION,'verifier_revision':VERIFIER_REVISION,'producer_invocations':1,'source_hash':'sha256:'+hashlib.sha256(text.encode()).hexdigest(),'definitions':copy.deepcopy(DEFINITIONS),'entities':entities,'mentions':mentions,'pairs':pairs,'proposals':proposals,'rejected':rejected,'unresolved':unresolved,'relation_dispositions':dispositions,'raw_counts':{k:len(raw[k]) for k in ['entities','mentions','relations','unresolved_notes']}}

def project(*,text,output,document,evidence,identity,when:datetime):
 from contracts.ontology_building import ExploratoryGraphSnapshotV1
 from contracts.ontology_artifact_integrity import create_exploratory_snapshot_integrity
 from semantier.knowledge_feature_packs.evidence_selector_builder import evidence_ref_pin
 from semantier.knowledge_feature_packs.relationship_extraction import validate_relationship_output
 if output['source_hash']!=identity.source_hash or output['definitions']!=DEFINITIONS:raise ValueError('SOURCE_OR_DEFINITION_MISMATCH')
 evmap={}
 for b,e in zip(document.blocks,evidence,strict=True):
  evidence_ref_pin(e)
  if (e.organization_id,e.workspace_id,e.source_identity_ref)!=(identity.organization_id,identity.workspace_id,identity.source_identity_ref) or e.selector.exact_quote!=b.content or e.provenance['source_hash']!=identity.source_hash:raise ValueError('EVIDENCE_SOURCE_MISMATCH')
  evmap[b.block_id]=e.evidence_ref
 def for_span(start,end,quote):
  blocks=[b for b in document.blocks if b.structure['global_start_offset']<=start<end<=b.structure['global_end_offset']]
  if len(blocks)!=1 or text[start:end]!=quote:raise ValueError('EXACT_SOURCE_SPAN_INVALID')
  return blocks[0]
 node_refs={e['entity_id']:set() for e in output['entities']};native=[]
 for m in output['mentions']:
  b=for_span(m['start'],m['end'],m['text']);node_refs[m['entity_id']].add(evmap[b.block_id]);base=b.structure['global_start_offset']
  native.append({'mention_id':m['mention_id'],'element_anchor_id':b.block_id,'text':m['text'],'start_offset':m['start']-base,'end_offset':m['end']-base,'semantic_type':next(e['kind'] for e in output['entities'] if e['entity_id']==m['entity_id']),'confidence':1.0})
 validate_relationship_output({'mentions':native,'relations':[]},[{'anchor':{'anchor_id':b.block_id},'text':b.content} for b in document.blocks])
 edges=[];judgments=[]
 for p in output['proposals']:
  refs=tuple(dict.fromkeys(evmap[for_span(s['start'],s['end'],s['quote']).block_id] for s in p['evidence_spans']))
  if p['subject_id'] not in node_refs or p['object_id'] not in node_refs:raise ValueError('MISSING_GRAPH_ENDPOINT')
  edges.append({'edge_id':p['proposal_id'],'source_node_id':p['subject_id'],'target_node_id':p['object_id'],'relation_type':p['relation_type'],'evidence_refs':refs})
  judgments.append({'proposal_id':p['proposal_id'],'judgment':'EXACT_SPAN_VALID_NOT_ENTAILMENT','evidence_refs':refs})
 nodes=[{'node_id':e['entity_id'],'node_kind':e['kind'],'label':e['label'],'evidence_refs':tuple(sorted(node_refs[e['entity_id']]))} for e in output['entities'] if node_refs[e['entity_id']]]
 basis={'organization_id':identity.organization_id,'workspace_id':identity.workspace_id,'build_ref':'research:semantic-org-v1:'+output['source_hash'],'source_identity_ref':identity.source_identity_ref,'source_hash':identity.source_hash,'canonical_source_ir_ref':'research:ir:'+content_hash(document.model_dump(mode='json',by_alias=True)),'canonical_source_ir_hash':'sha256:'+content_hash(document.model_dump(mode='json',by_alias=True)),'nodes':nodes,'edges':edges,'unresolved_gap_ids':('provisional_semantic_hypotheses','source_audit_required'),'change_cause':'initial_exploration','triggering_ref':None}
 digest=content_hash(basis);snapshot=ExploratoryGraphSnapshotV1(snapshot_ref='exploratory-snapshot:'+digest,snapshot_hash='sha256:'+digest,created_at=when,**basis)
 integrity=create_exploratory_snapshot_integrity(snapshot=snapshot,producer_profile='source_first_build.v1',producer_version='semantier_source_first_exploratory_v3',recorded_at=when)
 return snapshot,integrity,judgments
