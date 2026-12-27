import { createHash } from 'node:crypto'

/** First independently bounded stage of the canonical Tender Workbench port.
 * No generic BFF proxy, source-file path, arbitrary HTTP verb, or Local inference.
 * User-facing route activation waits for the complete journey contract. */
const prefix = '/api/semantier-proxy/api/tender-review'
export type TenderWorkbenchReadResult = { status:number; body:unknown }

/** IPC JSON response envelope; no cookies or arbitrary response headers leave Main. */
export async function readTenderWorkbenchResult(response: Response): Promise<TenderWorkbenchReadResult> {
  const limit = 16 * 1024 * 1024

  if (!response.headers.get('content-type')?.toLowerCase().includes('application/json')) {
    return {status:response.ok ? 502 : response.status,body:{detail:'DOCUMENTARY_HTTP_ERROR'}}
  }

  const reader = response.body?.getReader()

  if (!reader) {return {status:response.status,body:null}}
  const decoder = new TextDecoder('utf-8',{fatal:true})
  let text = '', size = 0

  try {
    for (;;) {
      const part = await reader.read()

      if (part.done) {break}
      size += part.value.byteLength

      if (size > limit) {throw new Error('Tender Workbench response exceeds the bounded JSON limit.')}
      text += decoder.decode(part.value,{stream:true})
    }

    text += decoder.decode()

    return {status:response.status,body:JSON.parse(text)}
  } catch (error) {
    await reader.cancel().catch(()=>{})

    if (response.ok) {throw error}

    return {status:response.status,body:{detail:'DOCUMENTARY_HTTP_ERROR'}}
  } finally {
    reader.releaseLock()
  }
}

const reviewLabels = new Set(['Tender document review','招标文件审阅','Custom tender review','自定义招标审查'])

export function normalizeTenderWorkbenchCreate(label:string, requestIdentity:string) {
  if (!reviewLabels.has(label) || typeof requestIdentity!=='string' || !/^[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}$/i.test(requestIdentity)) {
    throw new Error('Exact new Tender review identity required.')
  }

  return {label,purpose:'tender-review',requestIdentity}
}

// Exact canonical Tender owner interface, not a general BFF allowlist. Dynamic
// references are opaque encoded identities, never path/tenant/URL authority.
const tenderRef = '[A-Za-z0-9_.:%-]{1,512}'
const jsonCommands = new Set(['records','reports','draft-successors','candidate-reports','docx','owner-adoption-proposals','owner-adoptions','owner-adoptions/revoke','poc-reviews','professional-reviews','professional-corrections','dev-previews','dev-scenario-comparison','dev-scenario-comparison/save','dev-judge-reviews','dev-policy-compilations','published-packs/import','custom-review','custom-review/reference','custom-review/export'])

const jsonReads = new Map<string, readonly string[]>([
  ['context',['cursor_ref','journey_ref','episode_ref','include_prior_proposals','include_prior_reports','include_unlinked_target_text']],
  ['records',['target_artifact_ref','target_artifact_hash','limit','continuation']],
  ['dev-models',[]],['dev-previews',['preview_ref','hash']],['dev-scenario-comparison',['preview_ref','hash']],
  ['dev-model-execution',['preview_ref','hash']],['dev-policy-candidates',[]],
  ['default-law-pack',[]],['admitted-law-packs',[]],
  ['custom-review',['case']],['custom-review/project-deliveries',['case']],
])

const binaryReads = new Map<string, readonly string[]>([
  ['custom-review/reference',['case','ref','hash']],['custom-review/export',['case','revision','report','format']],
  ['custom-review/file',['case','ref','report']],
])

export function normalizeTenderWorkbenchOperation(path:string,method:string,session?:string) {
  if (typeof path!=='string'||!path.startsWith('/')||path.startsWith('//')||path.length>8192||/[#\\\0]/.test(path)) {throw Error('Unsupported Tender Workbench request.')}
  const uri=new URL(path,'https://tender.invalid')

  if(uri.origin!=='https://tender.invalid'||path.split('?')[0]!==uri.pathname) {throw Error('Unsupported Tender Workbench request.')}

  for(const segment of uri.pathname.split('/').slice(1)){
    let value:string

    try{value=decodeURIComponent(segment)}catch{throw Error('Invalid Tender reference.')}

    if(!value||value==='.'||value==='..'||/[\\/\0\r\n]/.test(value)){throw Error('Invalid Tender reference.')}
  }

  let keys:readonly string[]|undefined,needsSession=true,binary=false,artifactUpload=false
  const suffix=uri.pathname.startsWith(prefix+'/')?uri.pathname.slice(prefix.length+1):null

  if(suffix!==null&&method==='GET'){
    if(suffix==='history'){keys=['q','cursor'];needsSession=false}
    else if(suffix==='custom-review/catalogue'){keys=[];needsSession=false}
    else if(jsonReads.has(suffix)){keys=jsonReads.get(suffix)}
    else if(binaryReads.has(suffix)){keys=binaryReads.get(suffix);binary=true}
    else if(new RegExp('^(records|reports|poc-reviews|professional-reviews)/'+tenderRef+'$').test(suffix)){keys=suffix.startsWith('reports/')?['hash','include_source']:['hash']}
    else if(new RegExp('^reports/'+tenderRef+'/export$').test(suffix)){keys=['hash','format'];binary=true}
    else if(new RegExp('^(docx|published-packs)/'+tenderRef+'/download$').test(suffix)){keys=['hash'];binary=true}
  }else if(suffix!==null&&method==='POST'&&jsonCommands.has(suffix)){keys=suffix.startsWith('custom-review')?['case']:[]}

  // Only the ordinary review's current-session material owner: no workspace
  // selection, unrelated document operations, or general Workbench proxy.
  const materials='/api/semantier-proxy/api/workbench'

  if(keys===undefined&&uri.pathname===materials+'/artifacts'){
    if(method==='GET'){keys=['cursor_ref']}
    else if(method==='POST'){keys=[];artifactUpload=true}
  }

  if(keys===undefined&&uri.pathname===materials+'/artifacts/prepare'&&method==='POST'){keys=[]}

  if(keys===undefined&&uri.pathname===materials+'/artifact-bindings/RUNTIME/TARGET'&&['PUT','DELETE'].includes(method)){keys=[]}

  if(keys===undefined&&uri.pathname==='/api/source-evidence/viewer-config'&&method==='GET'){keys=[];needsSession=false}

  if(keys===undefined&&new RegExp('^/api/contextgraph/source-documents/'+tenderRef+'/content$').test(uri.pathname)&&['GET','HEAD'].includes(method)){keys=['representation'];needsSession=false;binary=method==='GET'}

  if(keys===undefined&&uri.pathname==='/api/semantier-proxy/api/sessions'&&method==='GET'){keys=['limit','offset'];needsSession=false}

  if(keys===undefined&&uri.pathname.startsWith('/api/semantier-proxy/api/tender-journeys/')){
    const journey=uri.pathname.slice('/api/semantier-proxy/api/tender-journeys/'.length)

    if(method==='POST'&&new RegExp('^'+tenderRef+'/(select-document|next-document|form-runtime-context|inspect)$').test(journey)){keys=[]}
    else if(method==='GET'&&new RegExp('^'+tenderRef+'/runtime-context-commands/'+tenderRef+'$').test(journey)){keys=['expected_revision','idempotency_key']}
  }

  if(keys===undefined){throw Error('Unsupported Tender Workbench operation.')}
  const seen=new Set<string>();

for(const [key,value] of uri.searchParams){if(!keys.includes(key)||seen.has(key)||value.length>4096||/[\0\r\n]/.test(value)){throw Error('Unsupported Tender Workbench query.');}seen.add(key)}

  if(needsSession){if(typeof session!=='string'||!/^[A-Za-z0-9_:-]{1,256}$/.test(session)){throw Error('Exact review session required.')}}
  else if(session!==undefined){throw Error('Unexpected review session.')}

  return {path:uri.pathname+uri.search,method,session,binary,...(artifactUpload?{artifactUpload:true as const}:{})}
}

const materialPrefix='/api/semantier-proxy/api/workbench'

const documentMime = new Map([
  ['.pdf','application/pdf'],
  ['.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document'],
])

export const MAX_TENDER_SOURCE_BYTES=20*1024*1024

function plainObject(value:unknown):value is Record<string,unknown>{
  return typeof value==='object'&&value!==null&&!Array.isArray(value)
}

/** Revalidate upload bytes and review-only mutation scope in Main. The backend
 * retains the canonical complete command/schema/receipt and authorization owner. */
export function normalizeTenderWorkbenchBody(selected:ReturnType<typeof normalizeTenderWorkbenchOperation>,body?:Record<string,unknown>):{json?:Record<string,unknown>;multipart?:FormData}{
  if(selected.artifactUpload){
    if(!plainObject(body)||Object.keys(body).sort().join(',')!=='command,file'||!plainObject(body.command)||!plainObject(body.file)){
      throw Error('Exact Tender source upload required.')
    }

    const command=body.command,file=body.file

    if(Object.keys(file).sort().join(',')!=='bytes,mime,name'||typeof file.name!=='string'||file.name.length>255||
        /[\\/\0\r\n]/.test(file.name)||!file.name.trim()||typeof file.mime!=='string'||!(file.bytes instanceof Uint8Array)||
        file.bytes.byteLength<1||file.bytes.byteLength>MAX_TENDER_SOURCE_BYTES||
        documentMime.get(file.name.slice(file.name.lastIndexOf('.')).toLowerCase())!==file.mime){
      throw Error('Invalid bounded Tender source bytes.')
    }

    if(Object.keys(command).sort().join(',')!=='byte_hash,byte_length,declared_media_type,expected_collection_revision,idempotency_key,ingress,original_name,request_id,schema_version'||
        command.schema_version!=='upload_workspace_artifact_command.v1'||command.ingress!=='DIRECT'||
        typeof command.request_id!=='string'||!/^[A-Za-z0-9_.:-]{1,128}$/.test(command.request_id)||command.idempotency_key!==command.request_id||
        typeof command.expected_collection_revision!=='number'||!Number.isSafeInteger(command.expected_collection_revision)||command.expected_collection_revision<0||
        command.original_name!==file.name||command.declared_media_type!==file.mime||command.byte_length!==file.bytes.byteLength||
        command.byte_hash!=='sha256:'+createHash('sha256').update(file.bytes).digest('hex')){
      throw Error('Tender source command and byte identity mismatch.')
    }

    const multipart=new FormData()
    multipart.append('command',JSON.stringify(command))
    multipart.append('file',new Blob([new Uint8Array(file.bytes).buffer],{type:file.mime}),file.name)

    return {multipart}
  }

  const writable=['POST','PUT','DELETE'].includes(selected.method)

  if(writable?(!plainObject(body)||Buffer.byteLength(JSON.stringify(body),'utf8')>16*1024*1024+8192):body!==undefined){
    throw Error('Invalid bounded Tender Workbench command.')
  }

  if(selected.path===materialPrefix+'/artifacts/prepare'&&(body?.schema_version!=='prepare_workspace_artifact_command.v1'||body?.purpose!=='RUNTIME_TARGET')){
    throw Error('Exact runtime document preparation required.')
  }

  if(selected.path===materialPrefix+'/artifact-bindings/RUNTIME/TARGET'){
    const bind=selected.method==='PUT'

    if(body?.schema_version!==(bind?'bind_lifecycle_artifact_command.v1':'clear_lifecycle_artifact_binding_command.v1')||
        body?.lifecycle!=='RUNTIME'||body?.role!=='TARGET'||body?.binding_scope!=='SESSION'||
        bind&&(body?.select_after_bind!==false||body?.expected_selection_pin!==null||body?.expected_selection_revision!==null)){
      throw Error('Exact session-only Tender target binding required.')
    }
  }

  return body===undefined?{}:{json:body}
}

export type TenderWorkbenchOperationResult = TenderWorkbenchReadResult | {status:number; headers:Record<string,string>; bytes:Uint8Array}

export async function readTenderWorkbenchOperationResult(response:Response, binary:boolean, method:string):Promise<TenderWorkbenchOperationResult> {
  if (!response.ok || !binary && method!=='HEAD') {return readTenderWorkbenchResult(response)}
  const headers:Record<string,string>={}

  for(const key of ['content-type','x-content-sha256','x-source-hash','content-disposition']){
    const value=response.headers.get(key)

    if(value&&!/[\0\r\n]/.test(value)&&value.length<=4096){headers[key]=value}
  }

  const chunks:Uint8Array[]=[];let count=0
  const reader=response.body?.getReader()

  if(reader){try{for(;;){const part=await reader.read();

if(part.done){break;}count+=part.value.byteLength;

if(count>32*1024*1024){throw Error('Tender Workbench pinned bytes exceed the bounded native port.');}chunks.push(part.value)}}catch(error){await reader.cancel().catch(()=>{});throw error}finally{reader.releaseLock()}}

  const bytes=new Uint8Array(count);let offset=0;

for(const part of chunks){bytes.set(part,offset);offset+=part.byteLength}

  return {status:response.status,headers,bytes}
}
