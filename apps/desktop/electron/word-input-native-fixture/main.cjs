// Native Electron guest component fixture (no live platform/authentication).
// Bundle preview-word-import.ts as preview-word-import.mjs with esbuild
// --bundle --minify --format=esm --platform=browser; run this fixture via Electron.
// The dedicated profile and private interception never reach WeChat or another network site.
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
const url='https://mp.weixin.qq.com/cgi-bin/appmsg?action=edit&isNew=1'
const fixture='<header><span>系统之美</span></header><section><h2>文档导入</h2><label>点击上传或将文档拖拽至此处</label><p>支持doc、docx和markdown格式</p><input type="file" accept=".docx"></section><button id="save">保存为草稿</button><button id="publish">发表</button><script>window.effects={save:0,publish:0};document.querySelector("#save").addEventListener("click",()=>effects.save++);document.querySelector("#publish").addEventListener("click",()=>effects.publish++);document.querySelector("input").addEventListener("change",async e=>{const f=e.target.files[0];const data=new Uint8Array(await f.arrayBuffer());window.observed={name:f.name,bytes:data.length,sha256:Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",data)),x=>x.toString(16).padStart(2,"0")).join(""),effects:window.effects}});</script>'
const resultPath=path.join(root,'native-word-input-result.json')
let win
const timeout=setTimeout(()=>{fs.writeFileSync(resultPath,JSON.stringify({success:false,error:'fixture timeout'}));app.exit(2)},25000)
app.whenReady().then(async()=>{
  const {wordInputScript,encodeWordBytes}=await import('./preview-word-import.mjs')
  const partition='word-import-native-fixture'
  const ses=session.fromPartition(partition)
  let fixtureRequests=0,unexpectedRequests=0
  ses.protocol.handle('https',request=>{
    if(request.url!==url){unexpectedRequests++;return new Response('blocked',{status:403})}
    fixtureRequests++
    return new Response(fixture,{headers:{'content-type':'text/html; charset=utf-8'}})
  })
  ses.protocol.handle('http',request=>{unexpectedRequests++;return new Response('blocked',{status:403})})
  win=new BrowserWindow({show:false,webPreferences:{webviewTag:true,nodeIntegration:false,contextIsolation:true}})
  const guestReady=new Promise((resolve,reject)=>{
    win.webContents.once('did-attach-webview',(_e,guest)=>{
      guest.once('did-finish-load',()=>resolve(guest))
      guest.once('did-fail-load',(_e,code,description)=>reject(new Error('fixture guest load '+code+' '+description)))
    })
  })
  const html='<webview style="width:800px;height:700px" partition="'+partition+'" src="'+url.replace(/&/g,'&amp;')+'"></webview>'
  await win.loadURL('data:text/html;charset=utf-8,'+encodeURIComponent(html))
  const guest=await guestReady
  const run=async script=>JSON.parse(await guest.executeJavaScript('(async()=>('+script+'))()'))
  assert.equal((await run(wordInputScript('不正确'))).code,'WORD_ACCOUNT_UNVERIFIED')
  assert.equal(await guest.executeJavaScript('document.querySelector("input").files.length'),0)
  assert.equal((await run(wordInputScript('系统之美'))).code,'NATIVE_WORD_INPUT_READY')
  const source=Buffer.from([80,75,3,4,1,2,3,4,5,6])
  const digest=crypto.createHash('sha256').update(source).digest('hex')
  const payload={name:'native-fixture.docx',byteLength:source.length,bytesBase64:encodeWordBytes(source)}
  const delivered=await run(wordInputScript('系统之美',payload))
  assert.equal(delivered.code,'NATIVE_WORD_INPUT_DELIVERED')
  const observation=await guest.executeJavaScript('new Promise(resolve=>{const t=setInterval(()=>{if(window.observed){clearInterval(t);resolve(window.observed)}},20)})')
  assert.deepEqual(observation,{name:payload.name,bytes:source.length,sha256:digest,effects:{save:0,publish:0}})
  assert.equal((await run(wordInputScript('系统之美',payload))).success,false)
  assert.equal(fixtureRequests,1)
  assert.equal(unexpectedRequests,0)
  fs.writeFileSync(resultPath,JSON.stringify({success:true,transport:'real Electron webview guest, intercepted synthetic site only',fixtureRequests,unexpectedRequests,observation,delivered:delivered.code}))
  clearTimeout(timeout)
  app.exit(0)
}).catch(e=>{fs.writeFileSync(resultPath,JSON.stringify({success:false,error:String(e)}));clearTimeout(timeout);app.exit(1)})
