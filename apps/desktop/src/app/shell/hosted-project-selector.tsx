import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { AsimovSelect } from '@/components/asimov/asimov-select'
import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { useI18n } from '@/i18n'
import { $hostedProjectState, bindHostedProject, createHostedProject, HOSTED_PROJECT_ALL, HOSTED_PROJECT_UNSELECTED, refreshHostedProjects,
  selectedHostedProject, selectHostedProject } from '@/store/hosted-projects'
import { $connection } from '@/store/session'

export function HostedProjectSelector() {
  const { locale }=useI18n()
  const zh=locale.startsWith('zh')
  const connection=useStore($connection)
  const state=useStore($hostedProjectState)
  const [action,setAction]=useState<'create'|'bind'|null>(null)
  const [input,setInput]=useState('')
  const [error,setError]=useState(false)
  const project=selectedHostedProject(state)
  const scope=connection?.workspaceScope
  const scopeKey=JSON.stringify([connection?.connectionId,connection?.baseUrl,scope?.userId,scope?.organizationId,scope?.workspaceId,connection?.profile])
  useEffect(()=>{setAction(null);setInput('');setError(false);void refreshHostedProjects()},[scopeKey])
  const options=[
    {value:HOSTED_PROJECT_UNSELECTED,label:zh?'\u9009\u62e9\u9879\u76ee':'Select project',disabled:true},
    {value:HOSTED_PROJECT_ALL,label:zh?'\u6240\u6709\u9879\u76ee':'All Projects'},
    ...state.projects.map(p=>({value:p.logical_project_id,label:p.name+(p.binding_state==='BOUND'?'':zh?' (\u672a\u7ed1\u5b9a)':' (unavailable root)')})),
    ...(state.selected!==HOSTED_PROJECT_ALL && state.selected!==HOSTED_PROJECT_UNSELECTED && !project?[{value:state.selected,label:zh?'\u9879\u76ee\u4e0d\u53ef\u7528':'Project unavailable',disabled:true}]:[]),
    {value:'action:create',label:zh?'\u65b0\u5efa\u9879\u76ee':'Create project'},
    ...(project?[{value:'action:bind',label:zh?'\u7ed1\u5b9a\u9879\u76ee\u6587\u4ef6\u5939':'Bind project folder'}]:[]),
    {value:'action:refresh',label:zh?'\u5237\u65b0':'Refresh projects'}
  ]
  return <>
    <AsimovSelect className="w-fit" disabled={state.status==='loading'} label={zh?'\u9879\u76ee':'Project'} onValueChange={v=>{
        if(v==='action:refresh'){void refreshHostedProjects();return}
        if(v==='action:create'||v==='action:bind'){setAction(v==='action:create'?'create':'bind');setInput('');setError(false);return}
        selectHostedProject(v)
      }} options={options}
      placement="adjacent" value={state.selected}/>
    {state.status==='failed' && <span className="sr-only" role="status">{zh?'\u9879\u76ee\u76ee\u5f55\u4e0d\u53ef\u7528':'Project catalog unavailable'}</span>}
    <Dialog onOpenChange={open=>{if(!open){setAction(null)}}} open={action!==null}>
      <DialogContent>
        <DialogHeader><DialogTitle>{action==='create'?(zh?'\u65b0\u5efa\u9879\u76ee':'Create project'):(zh?'\u7ed1\u5b9a\u9879\u76ee\u6587\u4ef6\u5939':'Bind project folder')}</DialogTitle></DialogHeader>
        <label className="grid gap-2 text-xs">
          {action==='create'?(zh?'\u540d\u79f0':'Project name'):(zh?'\u5de5\u4f5c\u533a\u76f8\u5bf9\u6587\u4ef6\u5939':'Existing relative workspace folder')}
          <input className="rounded-md border border-border bg-background px-2 py-1" maxLength={action==='create'?256:2048}
            onChange={e=>setInput(e.target.value)} value={input} />
        </label>
        {action==='bind' && <p className="text-xs text-muted-foreground">{zh?'\u4ec5\u9009\u62e9\u5df2\u5b58\u5728\u7684\u76f8\u5bf9\u6587\u4ef6\u5939\uff0c\u4e0d\u4f1a\u79fb\u52a8\u6216\u590d\u5236\u6587\u4ef6\u3002':'Choose an existing relative folder. No files are moved or copied.'}</p>}
        {error && <p className="text-xs" role="alert">{zh?'\u64cd\u4f5c\u672a\u786e\u8ba4':'Project operation not confirmed'}</p>}
        <Button disabled={!input.trim()||state.status!=='ready'} onClick={()=>{setError(false);
          const promise=action==='create'?createHostedProject(input.trim()):bindHostedProject(input.trim())
          void promise.then(()=>setAction(null)).catch(()=>setError(true))
        }}>{zh?'\u786e\u8ba4':'Confirm'}</Button>
      </DialogContent>
    </Dialog>
  </>
}
