/** Version-bound file delivery through the selected native Browser guest.
 * The platform-specific acceptance policy is deliberately bounded to the first
 * WeChat Word-import qualification. No path, arbitrary script or final-publish
 * action crosses this boundary. This receipt is NOT a saved draft.
 */
import { HOSTED_PROJECT_FILE_MAX_BYTES, type HostedProjectFileSelection, type HostedProjectTaskBinding, isHostedProjectFileSelection } from '../../../../../shared/src/hosted-project-transport'

export interface WordInputRequest {
  accountName: string
  artifactSha256: string
  byteLength: number
  taskRevision: number
  selection: HostedProjectFileSelection
}

type ReadSelection = (selected: HostedProjectFileSelection, session: string, signal?: AbortSignal) =>
  Promise<{ file: File; hash: string; binding: HostedProjectTaskBinding }>

export function validWordInputRequest(value: unknown): value is WordInputRequest {
  if (!value || typeof value !== 'object' || Array.isArray(value)) {return false}
  const v=value as WordInputRequest
  const keys=['accountName','artifactSha256','byteLength','taskRevision','selection']

  return Object.keys(v).length===keys.length && keys.every(k=>Object.hasOwn(v,k)) &&
    typeof v.accountName==='string' && v.accountName.trim()===v.accountName && v.accountName.length>0 && v.accountName.length<=128 &&
    !Array.from(v.accountName, c=>c.charCodeAt(0)).some(n=>n<32||n===127) && typeof v.artifactSha256==='string' &&
    /^sha256:[a-f0-9]{64}$/.test(v.artifactSha256) &&
    Number.isSafeInteger(v.byteLength) && v.byteLength>0 && v.byteLength<=HOSTED_PROJECT_FILE_MAX_BYTES &&
    Number.isSafeInteger(v.taskRevision) && v.taskRevision>0 &&
    isHostedProjectFileSelection(v.selection) && /\.docx$/i.test(v.selection.name)
}

export interface WordInputSource {
  accountName:string
  artifactSha256:string
  byteLength:number
  relativePath:string
}

export function validWordInputSource(value:unknown):value is WordInputSource {
  if(!value||typeof value!=='object'||Array.isArray(value)){return false}
  const v=value as WordInputSource

  if(Object.keys(v).length!==4||!['accountName','artifactSha256','byteLength','relativePath'].every(k=>Object.hasOwn(v,k))||
    typeof v.relativePath!=='string'){return false}

  // Schema/path check only; the descriptor is issued by the actual selected
  // project File Explorer owner, never these placeholder values.
  return validWordInputRequest({accountName:v.accountName,artifactSha256:v.artifactSha256,byteLength:v.byteLength,
    taskRevision:1,selection:{kind:'file',projectId:'p_00000000',bindingRevision:1,scopeEpoch:0,
      relativePath:v.relativePath,name:v.relativePath.split('/').at(-1)}})
}

export async function resolveWordInputPin(value:unknown,session:string,
  select:(path:string,name:string)=>HostedProjectFileSelection|null,read:ReadSelection,
  assertCurrent:()=>void,signal?:AbortSignal,qualify?:(bytes:Uint8Array)=>Promise<void>):Promise<WordInputRequest>{
  if(!validWordInputSource(value)||!session){throw new Error('INVALID_WORD_INPUT_SOURCE')}
  assertCurrent()
  const name=value.relativePath.split('/').at(-1)!
  const selection=select(value.relativePath,name)

  if(!selection){throw new Error('WORD_ARTIFACT_SCOPE_UNAVAILABLE')}
  const actual=await read(selection,session,signal)

  const pin={accountName:value.accountName,artifactSha256:value.artifactSha256,
    byteLength:value.byteLength,taskRevision:actual.binding.revision,selection}

  const verified=await preparePinnedWordInput(pin,session,async()=>actual,assertCurrent,signal)
  await qualify?.(verified.bytes)
  signal?.throwIfAborted()
  assertCurrent()

  return pin
}

export async function preparePinnedWordInput(value: unknown, session: string, read: ReadSelection,
  assertCurrent: () => void, signal?: AbortSignal): Promise<{bytes: Uint8Array; name: string; sha256: string}> {
  if (!validWordInputRequest(value) || !session) {throw new Error('INVALID_WORD_INPUT_PIN')}
  signal?.throwIfAborted()
  assertCurrent()
  const {file,hash,binding}=await read(value.selection,session,signal)
  signal?.throwIfAborted()
  assertCurrent()

  if (hash!==value.artifactSha256 || binding.session_ref!==session ||
      binding.logical_project_id!==value.selection.projectId ||
      binding.project_binding_revision!==value.selection.bindingRevision || binding.revision!==value.taskRevision ||
      file.name!==value.selection.name || file.size!==value.byteLength) {throw new Error('WORD_ARTIFACT_PIN_MISMATCH')}

  const bytes=new Uint8Array(await file.arrayBuffer())
  const digest='sha256:'+Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('')

  if (digest!==hash || bytes.length!==value.byteLength || bytes[0]!==80 || bytes[1]!==75 || bytes[2]!==3 || bytes[3]!==4) {
    throw new Error('WORD_ARTIFACT_CONTENT_MISMATCH')
  }

  signal?.throwIfAborted()
  assertCurrent()

  return {bytes,name:file.name,sha256:digest}
}

export type WordInputResult={success:boolean;code:string; error?:string; acted?:string}

/** Stringified and run only by the existing selected native guest owner.
 * Keep this self-contained (including on minified builds). An inspection
 * returns no account or page URL; the button text is NOT an authority proof.
 * The surrounding signed turn still needs the exact owner grant and pin.
 */
export function nativeWordInput(doc: Document, accountName: string, payload?: {name:string; bytesBase64:string; byteLength:number}): WordInputResult {
  const refuse=(code:string):WordInputResult=>({success:false,code,error:code})
  let dispatched=false

  try {
    const win=doc.defaultView

    if (!win || !doc.body || !doc.location) {return refuse('NATIVE_WORD_INPUT_UNAVAILABLE')}
    const url=new URL(doc.location.href)

    if (url.origin!=='https://mp.weixin.qq.com'||url.pathname!=='/cgi-bin/appmsg'||
        url.searchParams.getAll('action').length!==1||url.searchParams.get('action')!=='edit'||
        url.searchParams.getAll('isNew').length!==1||url.searchParams.get('isNew')!=='1') {
      return refuse('WORD_TARGET_MISMATCH')
    }

    const visible=(element:Element):boolean=>{
      if (!element.isConnected) {return false}

      for(let el:Element|null=element;el;el=el.parentElement){
        const style=win.getComputedStyle(el)

        if(el.hasAttribute('hidden')||el.getAttribute('aria-hidden')==='true'||style.display==='none'||style.visibility==='hidden'){return false}
      }

      return true
    }

    const text=(el:Element)=>String((el as HTMLElement).innerText ?? el.textContent ?? '').trim()

    // The authenticated editor has to provide an independent account marker,
    // not merely text which the article is about or an agent-supplied label.
    let account=Array.from(doc.querySelectorAll('header *, nav *, [role="banner"] *, .weui-desktop-head *, .weui-desktop-header *'))
      .some(el=>visible(el)&&text(el)===accountName&&!el.closest('[contenteditable="true"],dialog,[role="dialog"]'))

    const preview=doc.getElementById('js_appmsg_preview'),editor=doc.getElementById('js_appmsg_editor'),menu=doc.getElementById('js_btn_account_opr')

    if(!account&&preview&&editor&&menu&&visible(menu)){
      for(let holder:Element|null=preview.parentElement;holder&&holder!==doc.body&&!holder.contains(editor);holder=holder.parentElement){
        if(Array.from(holder.querySelectorAll('span,div,p,strong')).some(el=>!preview.contains(el)&&visible(el)&&text(el)===accountName&&!el.closest('[contenteditable="true"]'))){
          account=true;

break
        }
      }
    }

    if (!account) {return refuse('WORD_ACCOUNT_UNVERIFIED')}

    const titleNodes=Array.from(doc.querySelectorAll('h1,h2,h3,h4,div,span,p,[role="heading"]'))
      .filter(el=>visible(el)&&text(el)==='文档导入')
      .filter(el=>!Array.from(el.children).some(child=>text(child)==='文档导入'))

    const candidates=new Set<HTMLInputElement>()

    for (const label of titleNodes) {
      let ancestor=label.parentElement

      while(ancestor&&ancestor!==doc.body){
        const modalText=text(ancestor)

        if(modalText.includes('点击上传')&&modalText.includes('docx')&&visible(ancestor)){
          const inputs=Array.from(ancestor.querySelectorAll<HTMLInputElement>('input[type="file"]'))

          if(inputs.length!==1){break}
          const input=inputs[0]

          if(!input.disabled&&!input.multiple&&input.files?.length===0&&/(?:^|,)\s*(?:\.docx|application\/vnd\.openxmlformats-officedocument\.wordprocessingml\.document)(?:\s*,|\s*$)/i.test(input.accept)){
            candidates.add(input)
          }

          break
        }

        ancestor=ancestor.parentElement
      }
    }

    if(candidates.size!==1) {return refuse('NATIVE_WORD_INPUT_AMBIGUOUS')}

    if(!payload) {return {success:true,code:'NATIVE_WORD_INPUT_READY'}}
    const input=Array.from(candidates)[0]

    if(!/\.docx$/i.test(payload.name)||payload.byteLength<=0||payload.byteLength>12*1024*1024) {
      return refuse('WORD_ARTIFACT_CONTENT_MISMATCH')
    }

    const raw=win.atob(payload.bytesBase64)

    if(raw.length!==payload.byteLength) {return refuse('WORD_ARTIFACT_CONTENT_MISMATCH')}
    const bytes=Uint8Array.from(raw,c=>c.charCodeAt(0))

    if(bytes[0]!==80||bytes[1]!==75||bytes[2]!==3||bytes[3]!==4) {return refuse('WORD_ARTIFACT_CONTENT_MISMATCH')}
    // Use the website's own file control and import handler. No form submit,
    // network endpoint, external app, text paste, save or publication click.
    const files=new win.DataTransfer()
    files.items.add(new win.File([bytes],payload.name,{type:'application/vnd.openxmlformats-officedocument.wordprocessingml.document'}))
    const setter=Object.getOwnPropertyDescriptor(win.HTMLInputElement.prototype,'files')?.set

    if(!setter||!input.isConnected) {return refuse('NATIVE_WORD_INPUT_UNAVAILABLE')}
    dispatched=true
    setter.call(input,files.files)

    if(input.files?.length!==1||input.files[0].name!==payload.name||input.files[0].size!==payload.byteLength) {
      return refuse('WORD_INPUT_OUTCOME_UNKNOWN')
    }

    input.dispatchEvent(new win.Event('input',{bubbles:true}))
    input.dispatchEvent(new win.Event('change',{bubbles:true}))

    return {success:true,code:'NATIVE_WORD_INPUT_DELIVERED',acted:'exact Word file handed to the native import control; verify preview, not a saved draft'}
  } catch {
    return refuse(dispatched?'WORD_INPUT_OUTCOME_UNKNOWN':'NATIVE_WORD_INPUT_UNAVAILABLE')
  }
}

export function wordInputScript(accountName:string, payload?:{name:string;bytesBase64:string;byteLength:number}):string{
  return 'JSON.stringify(('+nativeWordInput.toString()+')(document,'+JSON.stringify(accountName)+','+(payload?JSON.stringify(payload):'undefined')+'))'
}

export function encodeWordBytes(bytes:Uint8Array):string{
  let raw=''

  for(let i=0;i<bytes.length;i+=8192){raw+=String.fromCharCode(...bytes.subarray(i,i+8192))}

  return btoa(raw)
}
