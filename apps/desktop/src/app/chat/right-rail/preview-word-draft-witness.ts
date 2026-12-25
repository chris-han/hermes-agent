/** Narrow OOXML publication-readback witness, not a new document extraction
 * or knowledge engine. The canonical OOXML parser preserves paragraph/table
 * text but not title style or media relation bytes; this exact source-derived
 * comparison adds only those missing publication integrity properties.
 */
import { unzipSync } from 'fflate'

export interface WordDraftWitness {
  title:string
  body:string
  headings:{level:number;text:string}[]
  tables:string[][][]
  images:string[]
}

const W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
const A='http://schemas.openxmlformats.org/drawingml/2006/main'
const R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
const REL='http://schemas.openxmlformats.org/package/2006/relationships'
const normalize=(value:string)=>value.normalize('NFC').replace(/[\u200b\ufeff]/g,'').replace(/\s+/gu,' ').trim()
const kids=(node:Element,name:string)=>Array.from(node.children).filter(c=>c.namespaceURI===W&&c.localName===name)

function wordText(node:Element):string {
  let result=''

  function walk(e:Element) {
    if(e.namespaceURI===W){
      if(e.localName==='t'){result+=e.textContent??'';

return}

      if(e.localName==='br'||e.localName==='cr'||e.localName==='tab'){result+=' ';

return}
    }

    for(const child of Array.from(e.children)){walk(child)}
  }

  walk(node);

return normalize(result)
}

function parseXml(bytes:Uint8Array|undefined):Document {
  if(!bytes||bytes.length===0){throw new Error('WORD_WITNESS_XML_MISSING')}
  const text=new TextDecoder('utf-8',{fatal:true}).decode(bytes)

  if(/<!DOCTYPE|<!ENTITY/i.test(text)){throw new Error('WORD_WITNESS_XML_UNSUPPORTED')}
  const doc=new DOMParser().parseFromString(text,'application/xml')

  if(doc.getElementsByTagName('parsererror').length){throw new Error('WORD_WITNESS_XML_INVALID')}

  return doc
}

async function sha(bytes:Uint8Array):Promise<string>{
  const copy=new Uint8Array(bytes)
  const hash=await crypto.subtle.digest('SHA-256',copy.buffer)

  return 'sha256:'+Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,'0')).join('')
}

export function compareWordDraftWitness(expected:WordDraftWitness,observed:WordDraftWitness):string[]{
  const checks:[string,unknown,unknown][]=[
    ['TITLE',expected.title,observed.title],['BODY',expected.body,observed.body],
    ['HEADINGS',expected.headings,observed.headings],['TABLES',expected.tables,observed.tables],
    ['IMAGES',expected.images,observed.images],
  ]

  return checks.filter(([,a,b])=>JSON.stringify(a)!==JSON.stringify(b)).map(([name])=>name)
}

export async function wordDraftWitnessDigest(value:WordDraftWitness):Promise<string>{
  // Stable field ordering, independent of an incoming JSON object's key order.
  return sha(new TextEncoder().encode(JSON.stringify([value.title,value.body,value.headings,value.tables,value.images])))
}

export async function parseWordDraftWitness(bytes:Uint8Array):Promise<WordDraftWitness>{
  if(bytes.length===0||bytes.length>12*1024*1024){throw new Error('WORD_WITNESS_SIZE')}
  let total=0

  const files=unzipSync(bytes,{filter:file=>{
    const xml=file.name==='word/document.xml'||file.name==='word/_rels/document.xml.rels'
    const media=file.name.startsWith('word/media/')&&file.name.split('/').length===3&&/^[A-Za-z0-9_.-]+$/.test(file.name.split('/')[2])&&!file.name.split('/')[2].startsWith('.')

    if(!xml&&!media){return false}
    const limit=xml?4*1024*1024:12*1024*1024
    total+=file.originalSize

    if(file.originalSize>limit||total>16*1024*1024){throw new Error('WORD_WITNESS_EXPANDED_SIZE')}

    return true
  }})

  if(Object.values(files).reduce((sum,x)=>sum+x.byteLength,0)>16*1024*1024){throw new Error('WORD_WITNESS_EXPANDED_SIZE')}
  const document=parseXml(files['word/document.xml'])
  const bodies=document.getElementsByTagNameNS(W,'body')

  if(bodies.length!==1){throw new Error('WORD_WITNESS_BODY')}
  const root=bodies[0]
  const body:string[]=[],headings:WordDraftWitness['headings']=[],tables:WordDraftWitness['tables']=[],titles:string[]=[]

  for(const node of Array.from(root.children)){
    if(node.namespaceURI!==W){continue}

    if(node.localName==='p'){
      const value=wordText(node)

      if(!value){continue}
      body.push(value)
      const style=kids(kids(node,'pPr')[0]??node,'pStyle')[0]?.getAttributeNS(W,'val')??''

      if(style.toLowerCase()==='title'){titles.push(value)}
      const level=/^Heading([1-6])$/i.exec(style)

      if(level){headings.push({level:Number(level[1]),text:value})}
    }else if(node.localName==='tbl'){
      const rows:string[][]=[]

      for(const row of kids(node,'tr')){
        const cells:string[]=[]

        for(const cell of kids(row,'tc')){
          if(cell.getElementsByTagNameNS(W,'gridSpan').length||cell.getElementsByTagNameNS(W,'vMerge').length||cell.getElementsByTagNameNS(W,'tbl').length){
            throw new Error('WORD_WITNESS_COMPLEX_TABLE_UNQUALIFIED')
          }

          const text=normalize(kids(cell,'p').map(wordText).join(' '))
          cells.push(text)

          if(text){body.push(text)}
        }

        if(!cells.length){throw new Error('WORD_WITNESS_TABLE_ROW')}
        rows.push(cells)
      }

      if(!rows.length){throw new Error('WORD_WITNESS_TABLE_EMPTY')}
      tables.push(rows)
    }else if(node.localName!=='sectPr'){
      // No silent omission of unsupported source body blocks.
      throw new Error('WORD_WITNESS_BODY_BLOCK_UNQUALIFIED')
    }
  }

  if(titles.length!==1||!headings.length||!tables.length){throw new Error('WORD_WITNESS_REQUIRED_STRUCTURE')}
  const blips=Array.from(root.getElementsByTagNameNS(A,'blip'))

  if(!blips.length){throw new Error('WORD_WITNESS_IMAGE_REQUIRED')}
  const rels=parseXml(files['word/_rels/document.xml.rels'])
  const images:string[]=[]

  for(const b of blips){
    const ref=b.getAttributeNS(R,'embed')

    if(!ref||b.getAttributeNS(R,'link')){throw new Error('WORD_WITNESS_EXTERNAL_MEDIA')}
    const matches=Array.from(rels.getElementsByTagNameNS(REL,'Relationship')).filter(r=>r.getAttribute('Id')===ref)

    if(matches.length!==1){throw new Error('WORD_WITNESS_MEDIA_RELATION')}
    const rel=matches[0],target=rel.getAttribute('Target')??''

    if(rel.getAttribute('TargetMode')==='External'||!rel.getAttribute('Type')?.endsWith('/image')||
      !target.startsWith('media/')||target.split('/').length!==2||!/^[A-Za-z0-9_.-]+$/.test(target.split('/')[1])||target.split('/')[1].startsWith('.')){throw new Error('WORD_WITNESS_EXTERNAL_MEDIA')}

    const image=files['word/'+target]

    if(!image?.length||image.length>12*1024*1024){throw new Error('WORD_WITNESS_MEDIA_MISSING')}
    // Bound exact original bytes. The live provider may re-encode images;
    // that is an independently inspectable gap, never an automatic pass.
    const png=image.length>=8&&[137,80,78,71,13,10,26,10].every((x,i)=>image[i]===x)
    const jpeg=image.length>=3&&image[0]===255&&image[1]===216&&image[2]===255

    if(!png&&!jpeg){throw new Error('WORD_WITNESS_MEDIA_UNQUALIFIED')}
    images.push(await sha(image))
  }

  return {title:titles[0],body:normalize(body.join(' ')),headings,tables,images}
}


/** Native WeChat imports use the uploaded filename as their initial title.
 *  Derive an in-memory display name from the exact Word Title without changing
 *  or moving the pinned source file, artifact bytes, hash or stored identity.
 *  Unsupported title syntax fails before the file input receives bytes. */
export function wordDraftUploadName(title:string):string{
  if(!title||title.length>128||title.trim()!==title||Array.from(title).some(c=>c.charCodeAt(0)<32||
    c.charCodeAt(0)===127||c.charCodeAt(0)===92||'/:*?"<>|'.includes(c))||
    title.endsWith('.')||title.startsWith('.')){throw new Error('WORD_TITLE_FILENAME_UNQUALIFIED')}

  return title+'.docx'
}

export type NativeDraftInspection={
  success:boolean
  code:string
  observed?:WordDraftWitness
  draftRef?:string
  point?:{clientX:number;clientY:number}
}

/** Runs only inside the existing selected native guest. Fixed site controls
 * were observed in the retained editor: js_appmsg_editor, js_appmsg_preview,
 * account operation region, js_submit. No arbitrary selectors/script from a
 * model, no saved draft claim from a native click, and no publish control.
 */
export async function nativeWordDraftInspect(doc:Document,account:string,
  mode:'preview'|'save_control'|'listing'|'readback'|'listing_link'|'readback_link',title?:string,expectedDraftRef?:string,followVerifiedLink=false):Promise<NativeDraftInspection>{
  const fail=(code:string):NativeDraftInspection=>({success:false,code})

  try{
    const win=doc.defaultView

    if(!win||!doc.body||!doc.location){return fail('DRAFT_PANE_UNAVAILABLE')}
    const url=new URL(doc.location.href)

    if(url.origin!=='https://mp.weixin.qq.com'||url.pathname!=='/cgi-bin/appmsg'){return fail('DRAFT_TARGET_MISMATCH')}
    const normalized=(value:string)=>value.normalize('NFC').replace(/[\u200b\ufeff]/g,'').replace(/\s+/gu,' ').trim()
    const text=(el:Element)=>normalized((el as HTMLElement).innerText??el.textContent??'')

    const visible=(el:Element):boolean=>{
      if(!el.isConnected){return false}

      for(let n:Element|null=el;n;n=n.parentElement){
        const style=n.ownerDocument.defaultView?.getComputedStyle(n)

        if(n.hasAttribute('hidden')||n.getAttribute('aria-hidden')==='true'||style?.display==='none'||style?.visibility==='hidden'){return false}
      }

      return true
    }

    const preview=doc.getElementById('js_appmsg_preview')
    const editor=doc.getElementById('js_appmsg_editor')
    const accountMenu=doc.getElementById('js_btn_account_opr')

    // Read account only outside the article, anchored to the observed native
    // left preview/identity region or its visible global account header.
    let accountMatches=Array.from(doc.querySelectorAll('header *,nav *,[role="banner"] *,.weui-desktop-head *,.weui-desktop-header *'))
      .some(el=>visible(el)&&text(el)===account&&!el.closest('[contenteditable="true"],dialog,[role="dialog"]'))

    if(!accountMatches&&preview&&editor&&accountMenu&&visible(accountMenu)){
      for(let holder:Element|null=preview.parentElement;holder&&holder!==doc.body&&!holder.contains(editor);holder=holder.parentElement){
        if(Array.from(holder.querySelectorAll('span,div,p,strong')).some(el=>!preview.contains(el)&&visible(el)&&text(el)===account&&!el.closest('[contenteditable="true"]'))){
          accountMatches=true;

break
        }
      }
    }

    if(!accountMatches){return fail('DRAFT_ACCOUNT_UNVERIFIED')}
    const query=url.searchParams

    const linkPoint=(link:HTMLAnchorElement,code:string,draftRef?:string):NativeDraftInspection=>{
      const rect=link.getBoundingClientRect()
      const point={clientX:Math.round(rect.left+rect.width/2),clientY:Math.round(rect.top+rect.height/2)}
      const hit=doc.elementFromPoint(point.clientX,point.clientY)

      if(rect.width<=0||rect.height<=0||!hit||!link.contains(hit)){return fail('DRAFT_NAVIGATION_LINK_UNVERIFIED')}

      if(followVerifiedLink){
        // Normal read-only GET navigation to the actual verified visible anchor.
        // Never return any account-private URL to the model or invent a target.
        doc.location.assign(link.href)

        return {success:true,code:'DRAFT_NAVIGATION_REQUESTED',...(draftRef?{draftRef}:{})}
      }

      return {success:true,code,point,...(draftRef?{draftRef}:{})}
    }

    if(mode==='listing_link'){
      if(query.getAll('action').length!==1){return fail('DRAFT_LIST_TARGET_UNVERIFIED')}

      if(query.get('action')==='list'){return {success:true,code:'DRAFT_LIST_ALREADY_OPEN'}}

      if(query.get('action')!=='edit'){return fail('DRAFT_LIST_TARGET_UNVERIFIED')}

      const links=Array.from(doc.querySelectorAll<HTMLAnchorElement>('a[href]')).filter(el=>{
        if(!visible(el)||!['草稿箱','草稿','返回草稿箱'].includes(text(el))){return false}
        const target=new URL(el.href,doc.location.href)

        return target.origin===url.origin&&target.pathname===url.pathname&&
          target.searchParams.getAll('action').length===1&&target.searchParams.get('action')==='list'
      })

      if(links.length!==1){return fail('DRAFT_LIST_NAVIGATION_UNAVAILABLE')}

      return linkPoint(links[0],'DRAFT_LIST_NAVIGATION_LINK_READY')
    }

    if(mode==='listing'||mode==='readback_link'){
      if(query.getAll('action').length!==1||query.get('action')!=='list'||!title){return fail('DRAFT_LIST_TARGET_UNVERIFIED')}
      const matches=new Set<string>()
      const links:HTMLAnchorElement[]=[]

      for(const el of Array.from(doc.querySelectorAll<HTMLAnchorElement>('a[href]'))){
        if(!visible(el)||text(el)!==title){continue}
        const target=new URL(el.href,doc.location.href),ref=target.searchParams.get('appmsgid')

        if(target.origin===url.origin&&target.pathname===url.pathname&&target.searchParams.get('action')==='edit'&&
          target.searchParams.getAll('appmsgid').length===1&&ref&&/^[0-9]{1,32}$/.test(ref)&&target.searchParams.get('isNew')!=='1'){
          matches.add(ref)
          links.push(el)
        }
      }

      if(matches.size!==1){return fail('DRAFT_LIST_IDENTITY_UNVERIFIED')}
      const draftRef=Array.from(matches)[0]

      if(mode==='readback_link'){
        if(expectedDraftRef!==draftRef||links.length!==1){return fail('DRAFT_COLD_NAVIGATION_IDENTITY_MISMATCH')}

        return linkPoint(links[0],'DRAFT_COLD_NAVIGATION_LINK_READY',draftRef)
      }

      return {success:true,code:'DRAFT_LIST_IDENTITY_VERIFIED',draftRef}
    }

    if(query.getAll('action').length!==1||query.get('action')!=='edit'||!preview||!editor){return fail('DRAFT_EDITOR_UNVERIFIED')}
    let draftRef:string|undefined

    if(mode==='readback'){
      const ref=query.get('appmsgid')

      if(query.get('isNew')==='1'||query.getAll('appmsgid').length!==1||!ref||!/^[0-9]{1,32}$/.test(ref))
        {return fail('DRAFT_COLD_IDENTITY_UNVERIFIED')}

      draftRef=ref
    }else if(query.getAll('isNew').length!==1||query.get('isNew')!=='1'){
      return fail('DRAFT_NEW_EDITOR_REQUIRED')
    }

    const actualTitle=text(preview)

    if(mode==='save_control'){
      if(!title||actualTitle!==title){return fail('DRAFT_TITLE_MISMATCH')}
      const group=doc.getElementById('js_submit')

      const matches=Array.from(group?.querySelectorAll<HTMLElement>('button,[role="button"]')??[])
        .filter(el=>visible(el)&&text(el)==='保存为草稿'&&!el.hasAttribute('disabled')&&el.getAttribute('aria-disabled')!=='true')

      if(matches.length!==1){return fail('DRAFT_SAVE_CONTROL_UNVERIFIED')}
      const button=matches[0]

      if(button.closest('#js_send')){return fail('DRAFT_SAVE_CONTROL_UNVERIFIED')}
      const rect=button.getBoundingClientRect()
      const point={clientX:Math.round(rect.left+rect.width/2),clientY:Math.round(rect.top+rect.height/2)}
      const hit=doc.elementFromPoint(point.clientX,point.clientY)

      if(rect.width<=0||rect.height<=0||!hit||!button.contains(hit)){return fail('DRAFT_SAVE_CONTROL_UNVERIFIED')}

      return {success:true,code:'DRAFT_SAVE_CONTROL_READY',point}
    }

    // The first qualified slice explicitly includes a real table and image.
    // Reject ambiguous editors rather than guessing a title/body field or frame.
    const bodies:Array<Element>=[]
    const qualify=(el:Element)=>visible(el)&&!!el.querySelector('table')&&!!el.querySelector('img')

    for(const el of Array.from(editor.querySelectorAll('[contenteditable="true"]'))){
      if(qualify(el)){bodies.push(el)}
    }

    for(const frame of Array.from(editor.querySelectorAll<HTMLIFrameElement>('iframe'))){
      try{
        const body=frame.contentDocument?.body

        if(visible(frame)&&body&&(body.isContentEditable||body.getAttribute('contenteditable')==='true')&&qualify(body)){bodies.push(body)}
      }catch{/* Cross-origin body is not a qualified native target. */}
    }

    const unique=bodies.filter(el=>!bodies.some(other=>other!==el&&other.contains(el)))

    if(unique.length!==1){return fail('DRAFT_BODY_UNVERIFIED')}
    const body=unique[0],headings:WordDraftWitness['headings']=[],tables:WordDraftWitness['tables']=[],images:string[]=[]

    for(const h of Array.from(body.querySelectorAll('h1,h2,h3,h4,h5,h6,[role="heading"]'))){
      if(!visible(h)){continue}
      const level=/^H([1-6])$/.test(h.tagName)?Number(h.tagName[1]):Number(h.getAttribute('aria-level'))
      const value=text(h)

      if(!(level>=1&&level<=6)||!value){return fail('DRAFT_HEADING_UNVERIFIED')}
      headings.push({level,text:value})
    }

    for(const table of Array.from(body.querySelectorAll<HTMLTableElement>('table'))){
      if(!visible(table)||table.querySelector('table')){return fail('DRAFT_TABLE_UNVERIFIED')}
      const rows:string[][]=[]

      for(const row of Array.from(table.rows)){
        const cells:string[]=[]

        for(const cell of Array.from(row.cells)){
          if(cell.rowSpan!==1||cell.colSpan!==1||!visible(cell)){return fail('DRAFT_TABLE_UNVERIFIED')}
          cells.push(text(cell))
        }

        if(!cells.length){return fail('DRAFT_TABLE_UNVERIFIED')}
        rows.push(cells)
      }

      if(!rows.length){return fail('DRAFT_TABLE_UNVERIFIED')}
      tables.push(rows)
    }

    // Compare actual rendered image bytes; never infer equality from an
    // image count, arbitrary URL, filename or alt text. If the platform
    // re-encodes or withholds image bytes the witness is unqualified.
    for(const img of Array.from(body.querySelectorAll<HTMLImageElement>('img'))){
      if(!visible(img)||!img.complete||img.naturalWidth<=0||img.naturalHeight<=0){return fail('DRAFT_IMAGE_UNVERIFIED')}
      const source=img.currentSrc||img.src
      const imageUrl=new URL(source,doc.location.href)
      const data=source.startsWith('data:image/png;base64,')||source.startsWith('data:image/jpeg;base64,')
      const permitted=imageUrl.protocol==='https:'&&['mp.weixin.qq.com','mmbiz.qpic.cn','mmbiz.qlogo.cn'].includes(imageUrl.hostname)

      if((!data&&!permitted)||source.length>18*1024*1024){return fail('DRAFT_IMAGE_UNVERIFIED')}
      const response=await win.fetch(source,{credentials:'omit',redirect:'error',cache:'force-cache'})

      if(!response.ok||!/^image\/(png|jpeg)(;|$)/i.test(response.headers.get('content-type')??'')){return fail('DRAFT_IMAGE_UNVERIFIED')}
      const reader=response.body?.getReader()

      if(!reader){return fail('DRAFT_IMAGE_UNVERIFIED')}
      const chunks:Uint8Array[]=[];let total=0

      try{
        while(true){
          const {done,value}=await reader.read()

          if(done){break}
          total+=value.byteLength

          if(total>12*1024*1024){await reader.cancel();

return fail('DRAFT_IMAGE_UNVERIFIED')}

          chunks.push(value)
        }
      }finally{reader.releaseLock()}

      if(!total){return fail('DRAFT_IMAGE_UNVERIFIED')}
      const bytes=new Uint8Array(total);let offset=0

      for(const chunk of chunks){bytes.set(chunk,offset);offset+=chunk.length}
      const hash=await win.crypto.subtle.digest('SHA-256',bytes.buffer)
      images.push('sha256:'+Array.from(new Uint8Array(hash),x=>x.toString(16).padStart(2,'0')).join(''))
    }

    return {success:true,code:mode==='readback'?'DRAFT_COLD_OBSERVATION':'DRAFT_PREVIEW_OBSERVATION',
      observed:{title:actualTitle,body:text(body),headings,tables,images},...(draftRef?{draftRef}:{})}
  }catch{return fail('DRAFT_OBSERVATION_UNAVAILABLE')}
}

export function nativeWordDraftScript(account:string,mode:'preview'|'save_control'|'listing'|'readback'|'listing_link'|'readback_link',title?:string,expectedDraftRef?:string,followVerifiedLink=false):string{
  return 'JSON.stringify(await ('+nativeWordDraftInspect.toString()+')(document,'+JSON.stringify(account)+','+
    JSON.stringify(mode)+','+(title===undefined?'undefined':JSON.stringify(title))+','+(expectedDraftRef===undefined?'undefined':JSON.stringify(expectedDraftRef))+','+JSON.stringify(followVerifiedLink)+'))'
}
