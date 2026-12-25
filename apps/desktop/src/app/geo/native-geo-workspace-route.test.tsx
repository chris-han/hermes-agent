import { render, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { loadWorkspaceGeo } from 'virtual:semantier-workspace-geo'

import { createTaskPanes } from '@/components/pane-shell/task-panes'

it.skipIf(!loadWorkspaceGeo)('mounts the shared signed GEO entry with native task panes and a captured Project', async () => {
  const { NativeGeoWorkbenchView } = await loadWorkspaceGeo!()
  const panes = createTaskPanes()
  const project = {logical_project_id:'p_12345678',name:'Project',binding_state:'BOUND' as const,binding_revision:1}
  const state = {epoch:1,key:'scope',selected:project.logical_project_id,projects:[project],status:'ready' as const}
  panes.bindHostedProjectAccess({
    getHostedProject:()=>state,subscribeHostedProject:()=>()=>{},
    captureHostedProject:()=>({project,key:'scope',isCurrent:()=>true}),
    readHostedTaskBinding:vi.fn(),bindHostedTask:vi.fn(),readHostedProjectFileSelection:vi.fn()
  })
  const request = vi.fn(async () => Response.json({scope:{actor_id:'a',workspace_id:'w',organization_id:'o'},cases:[]}))
  const view = render(<NativeGeoWorkbenchView panes={panes} signedScope={JSON.stringify(['a','w','o'])} request={request}/>)
  await waitFor(() => expect(request).toHaveBeenCalledWith('/api/semantier-proxy/api/geo/cases?project=p_12345678&revision=1',expect.objectContaining({method:'GET'})))
  expect(request).toHaveBeenCalledTimes(1)
  view.unmount()
}, 45000)
