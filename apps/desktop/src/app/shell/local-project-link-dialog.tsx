import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { AsimovSelect } from '@/components/asimov/asimov-select'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { captureLocalProjectLinkContext, readLinkableHostedProjects, readLocalProjectLink, removeLocalProjectLink, saveLocalProjectLink } from '@/store/local-project-link'

import type { ProjectHostLinkResult } from '../../../../shared/src/gateway-contract.generated'

export function LocalProjectLinkDialog({open,onOpenChange}:{open:boolean;onOpenChange:(open:boolean)=>void}) {
  const {locale}=useI18n()
  const zh=locale.startsWith('zh')
  const registry=useStore($connectionsRegistry)
  const [local,setLocal]=useState<NonNullable<ReturnType<typeof captureLocalProjectLinkContext>>|null>(null)
  const [saved,setSaved]=useState<ProjectHostLinkResult|null>(null)
  const [remote,setRemote]=useState<Awaited<ReturnType<typeof readLinkableHostedProjects>>|null>(null)
  const [connection,setConnection]=useState('')
  const [project,setProject]=useState('')
  const [busy,setBusy]=useState(false)
  const [error,setError]=useState(false)
  const sequence=useRef(0)
  // Monotonic request generation, never a mirror of reactive state.
  const advanceRequest=()=>++sequence.current
  useEffect(()=>{
    const seq=advanceRequest()
    setSaved(null);setRemote(null);setProject('');setConnection('');setError(false);setBusy(false)
    const context=open?captureLocalProjectLinkContext():null
    setLocal(context)

    if(open&&!context){setError(true);

return}

    if(context){
      setBusy(true)
      void readLocalProjectLink(context).then(value=>{if(sequence.current===seq){setSaved(value)}})
        .catch(()=>{if(sequence.current===seq){setError(true)}})
        .finally(()=>{if(sequence.current===seq){setBusy(false)}})
    }

    return ()=>{advanceRequest()}
  },[open])
  const selected=remote?.projects.find(p=>p.logical_project_id===project)

  const connectionOptions=(registry?.connections??[]).filter(c=>c.transport==='semantier-workspace-http')
    .map(c=>({value:c.id,label:c.label}))

  const linkChoices=remote?.projects.map(p=>({value:p.logical_project_id,label:p.name+' ('+p.logical_project_id+')'}))??[]

  function selectConnection(id:string){
    if(!local){return}
    const seq=advanceRequest()
    setConnection(id);setRemote(null);setProject('');setError(false);setBusy(true)
    void readLinkableHostedProjects(local,id).then(value=>{if(sequence.current===seq){setRemote(value)}})
      .catch(()=>{if(sequence.current===seq){setError(true)}})
      .finally(()=>{if(sequence.current===seq){setBusy(false)}})
  }

  function submit(unlink:boolean){
    if(!local||!saved||(!unlink&&(!remote||!selected))){return}
    const seq=advanceRequest()
    setBusy(true);setError(false)
    const promise=unlink?removeLocalProjectLink(local,saved.revision):saveLocalProjectLink(local,saved.revision,remote!,selected!)
    void promise.then(value=>{if(sequence.current===seq){setSaved(value);onOpenChange(false)}})
      .catch(()=>{if(sequence.current===seq){setError(true)}})
      .finally(()=>{if(sequence.current===seq){setBusy(false)}})
  }

  return <Dialog onOpenChange={onOpenChange} open={open}>
    <DialogContent>
      <DialogHeader><DialogTitle>{zh?'\u5173\u8054\u4e91\u7aef\u9879\u76ee':'Link to Cloud project'}</DialogTitle></DialogHeader>
      <p className="text-xs text-muted-foreground">{zh?'\u4ec5\u8bb0\u5f55\u9879\u76ee\u903b\u8f91\u5173\u8054\uff0c\u4e0d\u79fb\u52a8\u6587\u4ef6\uff0c\u4e0d\u6dfb\u52a0\u8bbf\u95ee\u6743\u9650\u3002':'Link logical project identities only. No files are moved and no access is granted.'}</p>
      {saved?.link&&<p className="text-xs">{zh?'\u5f53\u524d\u5173\u8054\uff08\u672a\u5fc5\u53ef\u7528\uff09: ':'Current link (availability not assumed): '}
        {saved.link.issuer} / {saved.link.remote_project_id}</p>}
      {!connectionOptions.length&&<p className="text-xs" role="status">{zh?'未注册可用云端工作区。':'No registered signed Cloud workspace.'}</p>}
      <AsimovSelect disabled={busy||!saved} label={zh?'\u4e91\u7aef\u5de5\u4f5c\u533a':'Cloud Workspace'}
        onValueChange={selectConnection} options={connectionOptions} value={connection}/>
      <AsimovSelect disabled={busy||!remote} label={zh?'\u4e91\u7aef\u9879\u76ee':'Cloud project'}
        onValueChange={setProject} options={linkChoices} value={project}/>
      {busy&&<p className="text-xs" role="status">{zh?'\u6b63\u5728\u9a8c\u8bc1':'Verifying'}</p>}
      {error&&<p className="text-xs" role="alert">{zh?'\u9879\u76ee\u5173\u8054\u672a\u786e\u8ba4\uff0c\u8bf7\u91cd\u65b0\u9009\u62e9':'Link not confirmed. Reopen and select the current project.'}</p>}
      <div className="flex gap-2">
        <Button disabled={busy||!saved||!selected||!local?.isCurrent()} onClick={()=>submit(false)}>{zh?'\u786e\u8ba4\u5173\u8054':'Confirm link'}</Button>
        {saved?.link&&<Button disabled={busy||!local?.isCurrent()} onClick={()=>submit(true)} variant="outline">
          {zh?'\u79fb\u9664\u5173\u8054':'Remove link'}
        </Button>}
      </div>
    </DialogContent>
  </Dialog>
}
