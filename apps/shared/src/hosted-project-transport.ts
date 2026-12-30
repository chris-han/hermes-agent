/** Narrow signed Workspace folder API. These are logical locators, not native paths. */
export interface HostedProject {
  logical_project_id: string
  name: string
  binding_state: 'BOUND' | 'UNBOUND' | 'UNAVAILABLE'
  binding_revision: number
}

export interface HostedProjectCatalog {
  scope: { actor_id: string; organization_id: string; workspace_id: string }
  projects: HostedProject[]
}

export interface HostedProjectState {
  key: string
  epoch: number
  selected: string
  projects: HostedProject[]
  status: 'unavailable' | 'loading' | 'ready' | 'failed'
}

export interface HostedProjectTaskBinding {
  logical_project_id: string
  session_ref: string
  revision: number
  project_binding_revision: number
}

export interface HostedProjectCapture {
  key: string
  project: HostedProject
  isCurrent: () => boolean
}

export interface HostedProjectAccess {
  subscribeHostedProject(listener: () => void): () => void
  getHostedProject(): HostedProjectState
  captureHostedProject(): HostedProjectCapture | null
  readHostedTaskBinding(session: string): Promise<HostedProjectTaskBinding>
  bindHostedTask(session: string, expectedRevision: number): Promise<HostedProjectTaskBinding>
  readHostedProjectFileSelection(descriptor: HostedProjectFileSelection, session: string, signal?: AbortSignal): Promise<{file: File; hash: string; binding: HostedProjectTaskBinding}>
}

const ID = /^p_[a-f0-9]{8}$/
const SESSION = /^[A-Za-z0-9_.:-]{1,200}$/
const revision = (v: string | null) => v !== null && /^[1-9][0-9]{0,14}$/.test(v)
const uint = (v: unknown) => Number.isSafeInteger(v) && Number(v) >= 0
const relative = (v: unknown, allowEmpty = false): v is string =>
  typeof v === 'string' && v.length <= 2048 && (allowEmpty && v === '' ||
    v !== '' && v === v.trim() && !/[\\:]/.test(v) && [...v].every(c=>c.charCodeAt(0)>=32) &&
    v.split('/').every(p => p !== '' && p !== '.' && p !== '..' && !p.startsWith('.')))

export function isHostedProjectId(v: unknown): v is string { return typeof v === 'string' && ID.test(v) }
export function isHostedProjectEndpoint(path: string): boolean {
  try {
    const p = new URL(path, 'https://desktop.invalid').pathname
    return p === '/api/workspace/projects' || p.startsWith('/api/workspace/projects/') || p === '/api/files' &&
      new URL(path, 'https://desktop.invalid').searchParams.has('project')
  } catch { return false }
}
function exactBody(body: unknown, keys: string[]): body is Record<string, unknown> {
  return !!body && typeof body === 'object' && !Array.isArray(body) &&
    Object.keys(body).length === keys.length && keys.every(k => Object.hasOwn(body, k))
}
function query(url: URL, keys: string[]) {
  return [...url.searchParams.keys()].length === keys.length && keys.every(k => url.searchParams.getAll(k).length === 1)
}

function validSession(session: string) {
  return SESSION.test(session) && session !== '.' && session !== '..'
}

/** Return only a permitted direct BFF or Runtime-proxy owner path. */
export function hostedProjectOwnerPath(path: string, method: string, body?: unknown): string | null {
  if (!path.startsWith('/api/') || path.startsWith('//') || path.includes('#') || /[\\]/.test(path)) {return null}
  const u = new URL(path, 'https://desktop.invalid')
  if (path !== u.pathname + u.search) {return null}
  const p = u.pathname, get = method === 'GET', post = method === 'POST', head = method === 'HEAD'
  if (p === '/api/files') {
    const action=u.searchParams.get('action')
    const common=body===undefined && isHostedProjectId(u.searchParams.get('project')) && revision(u.searchParams.get('bindingRevision'))
    const list=get && action==='list' && query(u,['action','path','project','bindingRevision']) && relative(u.searchParams.get('path'),true)
    const probe=head && action==='download' && query(u,['action','path','project','bindingRevision']) && relative(u.searchParams.get('path'))
    const bytes=get && action==='download' && query(u,['action','path','project','bindingRevision','expectedSha256']) &&
      relative(u.searchParams.get('path')) && /^[a-f0-9]{64}$/.test(u.searchParams.get('expectedSha256')||'')
    return common && (list || probe || bytes) ? p+u.search : null
  }
  const base='/api/workspace/projects'
  if (p===base) {
    return !u.search && ((get && body===undefined) || (post && exactBody(body,['name']) &&
      typeof body.name==='string' && body.name.trim().length>0 && body.name.length<=256))
      ? '/api/semantier-proxy'+p : null
  }
  const parts = p.slice(base.length+1).split('/')
  if (!p.startsWith(base+'/') || !isHostedProjectId(parts[0])) {return null}
  if (parts.length===1 && get && body===undefined && !u.search) {return '/api/semantier-proxy'+p}
  if (parts.length===2 && parts[1]==='binding' && post && !u.search &&
      exactBody(body,['expected_revision','relative_root']) && uint(body.expected_revision) &&
      (body.relative_root===null || relative(body.relative_root))) {return '/api/semantier-proxy'+p}
  if (parts.length===2 && parts[1]==='root' && get && body===undefined && query(u,['revision']) &&
      revision(u.searchParams.get('revision'))) {return '/api/semantier-proxy'+p+u.search}
  if (parts.length===3 && parts[1]==='tasks') {
    let session:string
    try { session=decodeURIComponent(parts[2]) } catch { return null }
    if (!validSession(session)) {return null}
    if (get && body===undefined && query(u,['revision']) && revision(u.searchParams.get('revision')))
      {return '/api/semantier-proxy'+p+u.search}
    if (post && !u.search && exactBody(body,['expected_revision','project_binding_revision']) &&
      uint(body.expected_revision) && uint(body.project_binding_revision) && Number(body.project_binding_revision)>0)
      {return '/api/semantier-proxy'+p}
  }
  return null
}

export const HOSTED_PROJECT_FILE_MIME='application/x-semantier-project-file'
export interface HostedProjectFileSelection {
  kind:'file'
  projectId:string
  bindingRevision:number
  scopeEpoch:number
  relativePath:string
  name:string
}
export function isHostedProjectFileSelection(v:unknown):v is HostedProjectFileSelection {
  if(!exactBody(v,['kind','projectId','bindingRevision','scopeEpoch','relativePath','name'])){return false}
  return v.kind==='file' && isHostedProjectId(v.projectId) && uint(v.bindingRevision) && Number(v.bindingRevision)>0 &&
    uint(v.scopeEpoch) && relative(v.relativePath) && typeof v.name==='string' && v.name===v.relativePath.split('/').at(-1)
}
export const HOSTED_PROJECT_FILE_MAX_BYTES=12*1024*1024
async function readProjectBytes(response: Response) {
  const declared=response.headers.get('content-length')
  if(declared!==null && (!/^\d+$/.test(declared)||Number(declared)>HOSTED_PROJECT_FILE_MAX_BYTES))
    {throw new Error('Project file too large')}
  const reader=response.body?.getReader()
  if(!reader){throw new Error('Project file content unavailable')}
  const chunks:Uint8Array[]=[]
  let size=0
  try {
    while(true){
      const {done,value}=await reader.read()
      if(done){break}
      size+=value.byteLength
      if(size>HOSTED_PROJECT_FILE_MAX_BYTES){await reader.cancel();throw new Error('Project file too large')}
      chunks.push(value)
    }
  } finally {reader.releaseLock()}
  const raw=new Uint8Array(size)
  let offset=0
  for(const c of chunks){raw.set(c,offset);offset+=c.byteLength}
  return raw
}

export async function decodeHostedProjectFileResponse(resource:string, method:string, response:Response):Promise<unknown> {
  const url=new URL(resource,'https://desktop.invalid')
  if(url.pathname!=='/api/files'||url.searchParams.get('action')!=='download') {return response.json()}
  const hash=response.headers.get('x-source-hash')||''
  if(!/^sha256:[a-f0-9]{64}$/.test(hash)) {throw new Error('Project file hash missing')}
  if(method==='HEAD') {return {hash}}
  if(method!=='GET'||hash!=='sha256:'+url.searchParams.get('expectedSha256')) {throw new Error('Project file hash mismatch')}
  const raw = await readProjectBytes(response)
  const digest='sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),x=>x.toString(16).padStart(2,'0')).join('')
  if(digest!==hash){throw new Error('Project file bytes mismatch')}
  return {hash,bytes:raw.buffer,contentType:response.headers.get('content-type')||'application/octet-stream'}
}

function publicDataOperation(id: string, url: URL, method: string, body: unknown): string | null {
  const parts = url.pathname.split('/')
  const identity = /^[A-Za-z0-9_.:-]{1,128}$/
  const fields = ['release_id', 'occurrence_id']
  const keys = Array.from(url.searchParams.keys())
  if (method !== 'GET' || body !== undefined || parts.length !== 6 ||
      parts[4] !== 'products' || parts[5] !== id || !identity.test(parts[3]) ||
      parts[3] === '.' || parts[3] === '..' ||
      keys.some(k => !fields.includes(k) || url.searchParams.getAll(k).length !== 1 ||
        !identity.test(url.searchParams.get(k) || ''))) {return null}
  // Scope is limited to the exact installed application product. Runtime
  // independently checks the signed consumer grant and supported pin schema.
  return 'public-data.read'
}

/** Application transport is limited to its own reviewed Hermes namespace.
 * Operation-specific data validation and side-effect admission remain in the
 * exact verified plugin and its existing owner services. */
export function applicationOperation(id: string, path: string, method: string, body?: unknown): string | null {
  if (!/^[a-z0-9][a-z0-9_-]*$/.test(id) || !path.startsWith('/api/') ||
      path.includes('#') || path.includes('\\') || !['GET', 'HEAD', 'POST'].includes(method)) {return null}
  let url: URL
  try {url = new URL(path, 'https://desktop.invalid')} catch {return null}
  if (path !== url.pathname + url.search) {return null}
  if (url.pathname.startsWith('/api/public-data-pipelines/')) {
    return publicDataOperation(id, url, method, body)
  }
  if (!url.pathname.startsWith('/api/plugins/')) {return null}
  const parts = url.pathname.split('/')
  if (parts[3] !== id || parts[4] !== 'v1' || !/^[a-z][a-z0-9_.-]*$/.test(parts[5] || '') || parts.length < 7 ||
      !parts.slice(6).every(p => /^[A-Za-z0-9_~.:-]+$/.test(p) && p !== '.' && p !== '..')) {return null}
  if (method === 'POST' ? (!body || typeof body !== 'object' || Array.isArray(body)) : body !== undefined) {return null}
  return parts[5]
}

export function applicationOwnerPath(id: string, path: string, method: string, body?: unknown): string | null {
  return applicationOperation(id, path, method, body) ? '/api/semantier-proxy' + path : null
}

/** Immutable artifacts, including JSON documents, cross native IPC only with verified bytes. */
export async function decodeApplicationResponse(method: string, response: Response): Promise<unknown> {
  const contentType = response.headers.get('content-type')?.split(';')[0] || ''
  const hash = response.headers.get('x-content-sha256') || ''
  if (!response.headers.has('x-content-sha256') && (contentType === 'application/json' || contentType.endsWith('+json'))) {return response.json()}
  if (!/^sha256:[a-f0-9]{64}$/.test(hash)) {throw Error('Application artifact hash missing')}
  if (method === 'HEAD') {return {hash}}
  if (method !== 'GET' || !/^[a-z0-9][a-z0-9.+-]*\/[a-z0-9][a-z0-9.+-]*$/i.test(contentType)) {throw Error('Application artifact unavailable')}
  const raw = await readProjectBytes(response)
  const digest = 'sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),x=>x.toString(16).padStart(2,'0')).join('')
  if (digest !== hash) {throw Error('Application artifact bytes mismatch')}
  return {hash, bytes:raw.buffer, contentType}
}
