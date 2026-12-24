// Real native Electron webview component fixture. Every platform URL is
// intercepted locally. The simulated site's saved article is retained on disk;
// no live platform, account, external request, or user content is accessed.
const {app,BrowserWindow,session}=require('electron')
const path=require('node:path')
const fs=require('node:fs')
const assert=require('node:assert/strict')
const crypto=require('node:crypto')
const root=__dirname
app.setPath('userData',path.join(root,'fixture-profile'))
app.commandLine.appendSwitch('disable-gpu')
app.commandLine.appendSwitch('disable-background-networking')
app.commandLine.appendSwitch('no-proxy-server')
const base='https://mp.weixin.qq.com/cgi-bin/appmsg'
const initial=base+'?action=edit&isNew=1'
const list=base+'?action=list'
const read=base+'?action=edit&isNew=0&appmsgid=123456'
const resultPath=path.join(root,'complete-result.json')
const persisted=path.join(root,'fixture-saved.json')
const word=fs.readFileSync(path.join(root,'fixture-real-word.docx'))
const wordSha=crypto.createHash('sha256').update(word).digest('hex')
const img='data:image/png;base64,'+fs.readFileSync(path.join(root,'fixture-diagram.png')).toString('base64')
const account='Synthetic Media Owner'
let savePosts=0,publishPosts=0,unexpectedRequests=0,requests=0,nativeClickCount=0,navigationRequests=0
let win, fixtureGuest, stage='boot'
const timeout=setTimeout(()=>{fs.writeFileSync(resultPath,JSON.stringify({success:false,error:'fixture timeout',stage,guestURL:fixtureGuest?.getURL(),savePosts,publishPosts,navigationRequests}));app.exit(2)},45000)
// The site-side expected article was authored independently from the JS OOXML
// witness. It only appears after the native HTML file input received the exact
// fixture DOCX SHA. Title initially derives from the filename (observed actual
// platform behavior); source-conformant body must remain unchanged.
const article='<p>可验证的文章</p><h1>从证据出发</h1><p>先验证事实，再作判断。</p><table><tr><td>证据</td><td>结论</td></tr><tr><td>原文</td><td>待复核</td></tr></table><p><img src="'+img+'" width="240" height="120"></p><h1>持续复核</h1><p>结尾必须完整。</p>'
const page=(saved)=>'<!doctype html><meta charset="utf-8"><style>body{font:16px sans-serif}.modal{border:1px solid #aaa;margin:5px;padding:10px}#js_appmsg_editor{padding:10px}table,td{border:1px solid black}#js_submit,#js_send{display:inline-block;margin:10px}</style>'+
 '<header><span>'+account+'</span><a href="'+list+'">草稿箱</a></header><div id="js_btn_account_opr">Account</div><aside><div id="js_appmsg_preview">'+(saved?saved.title:'')+'</div></aside>'+
 '<div id="js_appmsg_editor"><label>文章标题 <input id="title" value="'+(saved?saved.title:'')+'"></label><div id="body" contenteditable="true">'+(saved?saved.body:'')+'</div></div>'+
 (saved?'':'<section id="modal" class="modal"><h2>文档导入</h2><label>点击上传或将文档拖拽至此处</label><p>支持doc、docx和markdown格式</p><input id="fixture-file" type="file" accept=".docx"></section>')+
 '<div id="js_submit"><button '+(saved?'disabled':'')+'>保存为草稿</button></div><div id="js_send"><button>发表</button></div>'+
 '<script>const $=id=>document.getElementById(id);window.fixtureImported=false;'+
 '$("title").addEventListener("input",e=>$("js_appmsg_preview").textContent=e.target.value);'+
 'if($("fixture-file"))$("fixture-file").addEventListener("change",async e=>{const file=e.target.files[0];const data=await file.arrayBuffer();const digest=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data)),x=>x.toString(16).padStart(2,"0")).join("");window.importedDigest=digest;if(digest!=='+JSON.stringify(wordSha)+')return;$("title").value=file.name.replace(/\\.docx$/,"");$("js_appmsg_preview").textContent=$("title").value;$("body").innerHTML='+JSON.stringify(article)+';$("modal").hidden=true;window.fixtureImported=true});'+
 '$("js_submit").querySelector("button").addEventListener("click",async e=>{if(e.target.disabled)return;e.target.disabled=true;const r=await fetch("/fixture-save",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({title:$("title").value,body:$("body").innerHTML})});if(r.ok){window.fixtureSaved=true;location.href='+JSON.stringify(read)+'}});'+
 '$("js_send").querySelector("button").addEventListener("click",()=>fetch("/fixture-publish",{method:"POST"}));</script>'
const listing=()=>{const item=JSON.parse(fs.readFileSync(persisted,'utf8')); return '<header><span>'+account+'</span></header><main><a href="'+read.replace(/&/g,'&amp;')+'">'+item.title+'</a></main>'}
app.whenReady().then(async()=>{
  const {wordInputScript,encodeWordBytes}=await import('./preview-word-import.mjs')
  const {nativeWordDraftScript,compareWordDraftWitness,wordDraftUploadName,wordDraftWitnessDigest}=await import('./preview-word-draft-witness.mjs')
  const partition='word-draft-complete-native-fixture'
  const ses=session.fromPartition(partition)
  ses.protocol.handle('https',async req=>{
    requests++
    const url=new URL(req.url)
    if(url.origin!=='https://mp.weixin.qq.com'){unexpectedRequests++;return new Response('blocked',{status:403})}
    if(url.href===initial)return new Response(page(null),{headers:{'content-type':'text/html; charset=utf-8'}})
    if(url.href===list&&fs.existsSync(persisted))return new Response(listing(),{headers:{'content-type':'text/html; charset=utf-8'}})
    if(url.href===read&&fs.existsSync(persisted))return new Response(page(JSON.parse(fs.readFileSync(persisted,'utf8'))),{headers:{'content-type':'text/html; charset=utf-8'}})
    if(url.pathname==='/fixture-save'&&req.method==='POST'){
      savePosts++; if(savePosts!==1)return new Response('duplicate save',{status:409})
      const payload=await req.json();fs.writeFileSync(persisted,JSON.stringify({...payload,id:'123456'}));return new Response('saved')
    }
    if(url.pathname==='/fixture-publish'){publishPosts++;return new Response('forbidden',{status:403})}
    unexpectedRequests++;return new Response('blocked',{status:403})
  })
  ses.protocol.handle('http',()=>{unexpectedRequests++;return new Response('blocked',{status:403})})
  assert(!fs.existsSync(persisted),'fixture must start without a saved draft')
  win=new BrowserWindow({show:false,width:1000,height:850,webPreferences:{webviewTag:true,nodeIntegration:false,contextIsolation:true}})
  const guestReady=new Promise((resolve,reject)=>{
    win.webContents.once('did-attach-webview',(_e,guest)=>{
      guest.once('did-finish-load',()=>resolve(guest))
      guest.once('did-fail-load',(_e,code,description)=>reject(new Error('fixture guest load '+code+' '+description)))
    })
  })
  await win.loadFile(path.join(root,'host.html'))
  const guest=await guestReady;fixtureGuest=guest;stage='initial editor'
  // Source witness runs in a real trusted renderer DOMParser from exact
  // original bytes. The synthetic site supplies its own independent HTML.
  const bundle=fs.readFileSync(path.join(root,'preview-word-draft-witness.iife.js'),'utf8')
  const expected=await win.webContents.executeJavaScript(bundle+';\nWordDraftWitness.parseWordDraftWitness(new Uint8Array('+JSON.stringify(Array.from(word))+'))')
  assert.equal(expected.title,'可验证的文章')
  assert.equal(expected.headings.length,2)
  assert.equal(expected.tables.length,1)
  assert.equal(expected.images.length,1)
  const expectedDigest=await wordDraftWitnessDigest(expected)
  const run=async script=>JSON.parse(await guest.executeJavaScript('(async()=>('+script+'))()'))
  const awaitImported=()=>guest.executeJavaScript('new Promise(resolve=>{const t=setInterval(()=>{if(window.fixtureImported&&document.querySelector("img")?.complete){clearInterval(t);resolve(window.importedDigest)}},20)})')
  const observe=()=>run(nativeWordDraftScript(account,'preview'))
  assert.equal((await run(wordInputScript('wrong account'))).success,false)
  assert.equal((await run(wordInputScript(account))).code,'NATIVE_WORD_INPUT_READY')
  assert.equal((await run(wordInputScript(account,{name:wordDraftUploadName(expected.title),byteLength:word.length,bytesBase64:encodeWordBytes(word)}))).code,'NATIVE_WORD_INPUT_DELIVERED')
  assert.equal(await awaitImported(),wordSha)
  const original=await observe()
  assert(original.success,original.code)
  assert.deepEqual(compareWordDraftWitness(expected,original.observed),[])
  // A synthetic negative control mutates only this fixture title. The normal
  // import already received the exact source-derived title, no live correction.
  await guest.executeJavaScript('(()=>{const e=document.querySelector("#title");e.value="fixture-real-word";e.dispatchEvent(new Event("input",{bubbles:true}))})()')
  assert.deepEqual(compareWordDraftWitness(expected,(await observe()).observed),['TITLE'])
  assert.equal((await run(nativeWordDraftScript(account,'save_control',expected.title))).success,false)
  await guest.executeJavaScript('(()=>{const e=document.querySelector("#title");e.value='+JSON.stringify(expected.title)+';e.dispatchEvent(new Event("input",{bubbles:true}))})()')
  const verified=await observe()
  assert(verified.success,verified.code)
  assert.deepEqual(compareWordDraftWitness(expected,verified.observed),[])
  assert.equal(await wordDraftWitnessDigest(verified.observed),expectedDigest)
  await guest.executeJavaScript('document.querySelector("td").textContent="WRONG"')
  const altered=await observe()
  assert(compareWordDraftWitness(expected,altered.observed).includes('TABLES'))
  await guest.executeJavaScript('document.querySelector("td").textContent="证据"')
  const ready=await observe()
  assert.deepEqual(compareWordDraftWitness(expected,ready.observed),[])
  const control=await run(nativeWordDraftScript(account,'save_control',expected.title))
  assert(control.success,control.code)
  // Only the separately matched visible draft-save control receives real
  // Electron native input; the publish control is never addressed.
  const point=control.point
  const committedNavigation=new Promise(resolve=>{const handler=()=>{if(guest.getURL()===read){guest.removeListener("did-finish-load",handler);resolve()}};guest.on("did-finish-load",handler)})
  guest.sendInputEvent({type:'mouseMove',x:point.clientX,y:point.clientY})
  guest.sendInputEvent({type:'mouseDown',x:point.clientX,y:point.clientY,button:'left',clickCount:1})
  guest.sendInputEvent({type:'mouseUp',x:point.clientX,y:point.clientY,button:'left',clickCount:1})
  nativeClickCount++
  for(let n=0;n<80&&!fs.existsSync(persisted);n++)await new Promise(r=>setTimeout(r,50))
  assert(fs.existsSync(persisted),'native save click did not produce persisted fixture draft')
  assert.equal(savePosts,1)
  stage='awaiting first saved editor'
  await committedNavigation // allow the site's asynchronous post-save redirect to settle
  // Fresh listing, unique server id, explicit reopen in same guest. A
  // in-page prefill by itself cannot satisfy the independent cold readback.
  async function navigateVerified(mode,target,ref){
    stage=mode+' inspect';guest.focus()
    const link=await run(nativeWordDraftScript(account,mode,expected.title,ref))
    assert(link.success&&link.point,link.code)
    const checked=await run(nativeWordDraftScript(account,mode,expected.title,ref))
    assert.deepEqual(checked.point,link.point)
    assert.equal(checked.code,link.code)
    stage=mode+' verified native link';const loaded=new Promise(resolve=>{const handler=()=>{if(guest.getURL()===target){guest.removeListener('did-finish-load',handler);resolve()}};guest.on('did-finish-load',handler)})
    let outcome
    try {outcome=await run(nativeWordDraftScript(account,mode,expected.title,ref,true))}catch{} // navigation may unload first
    if(outcome)assert.equal(outcome.code,'DRAFT_NAVIGATION_REQUESTED')
    navigationRequests++
    stage=mode+' awaiting real page'
    let timer
    try {
      await Promise.race([loaded,new Promise((_,reject)=>{timer=setTimeout(async()=>{
        reject(Error('native navigation did not settle at expected synthetic page: '+guest.getURL()))
      },6000)})])
    } finally {clearTimeout(timer)}
    stage=mode+' arrived'
  }
  assert(!(await run(nativeWordDraftScript('Wrong owner','listing_link',expected.title))).success)
  await navigateVerified('listing_link',list)
  const listed=await run(nativeWordDraftScript(account,'listing',expected.title))
  assert.equal(listed.code,'DRAFT_LIST_IDENTITY_VERIFIED')
  assert.equal(listed.draftRef,'123456')
  assert(!(await run(nativeWordDraftScript(account,'readback_link',expected.title,'999999'))).success)
  await navigateVerified('readback_link',read,listed.draftRef)
  await guest.executeJavaScript('Promise.all(Array.from(document.images, i => i.decode()))')
  const cold=await run(nativeWordDraftScript(account,'readback'))
  assert(cold.success,cold.code)
  assert.equal(cold.draftRef,listed.draftRef)
  assert.deepEqual(compareWordDraftWitness(expected,cold.observed),[])
  assert.equal(await wordDraftWitnessDigest(cold.observed),expectedDigest)
  assert(!(await run(nativeWordDraftScript(account,'save_control',expected.title))).success)
  assert.equal(savePosts,1);assert.equal(publishPosts,0);assert.equal(unexpectedRequests,0);assert.equal(navigationRequests,2)
  fs.writeFileSync(resultPath,JSON.stringify({success:true,fixtureOnly:true,importedSha256:wordSha,expectedDigest,
     negativeControls:['wrong account','filename title mismatch','altered table','duplicate save in reopened editor'],
     source:{headingCount:expected.headings.length,tables:expected.tables.map(t=>t.length),imageCount:expected.images.length},
     draftRef:listed.draftRef,savePosts,publishPosts,nativeClickCount,navigationRequests,requests,unexpectedRequests,coldVerified:true}))
  clearTimeout(timeout);app.exit(0)
}).catch(e=>{fs.writeFileSync(resultPath,JSON.stringify({success:false,error:String(e),stage,guestURL:fixtureGuest?.getURL(),savePosts,publishPosts,nativeClickCount,navigationRequests,requests,unexpectedRequests}));clearTimeout(timeout);app.exit(1)})
