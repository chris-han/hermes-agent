import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'
import { useNavigate } from 'react-router'

import { filterToSessionBearingProjects } from '@/app/chat/sidebar/project-filter'
import { orderProjectsByIds, sortProjectsForOverview } from '@/app/chat/sidebar/projects/model'
import { SETTINGS_ROUTE } from '@/app/routes'
import { AsimovSelect } from '@/components/asimov/asimov-select'
import { useI18n } from '@/i18n'
import { $activeConnectionId, $connectionsRegistry } from '@/store/connections'
import {
  $dismissedAutoProjectIds,
  $sidebarProjectOrderIds,
  filterVisibleProjects,
  setSidebarAgentsGrouped,
  setSidebarOpen
} from '@/store/layout'
import { $projectScope, ALL_PROJECTS, exitProjectScope } from '@/store/project-scope'
import { $activeProjectId, $projectTree, goToProject, openProjectCreate } from '@/store/projects'
import { $connection } from '@/store/session'

import { LocalProjectLinkDialog } from './local-project-link-dialog'

const MANAGE = 'action:manage-local-projects'
const CREATE = 'action:create-local-project'
const WORKSPACE = 'action:workspace-projects'
const LINK = 'action:link-cloud-project'

export function AsimovProjectSelector() {
  const { t,locale } = useI18n()
  const navigate = useNavigate()
  const copy = t.sidebar.projects
  const scope = useStore($projectScope)
  const tree = useStore($projectTree)
  const active = useStore($activeProjectId)
  const dismissed = useStore($dismissedAutoProjectIds)
  const order = useStore($sidebarProjectOrderIds)
  const connectionId = useStore($activeConnectionId)
  const registry = useStore($connectionsRegistry)
  const connection=useStore($connection)
  const [linkOpen,setLinkOpen]=useState(false)
  useEffect(()=>setLinkOpen(false),[scope,connectionId,connection?.profile])

  const projects = orderProjectsByIds(
    sortProjectsForOverview(filterToSessionBearingProjects(filterVisibleProjects(tree, dismissed)), active),
    order
  )

  const scopes = new Map(projects.map(project => [project.id, project.isNoProject ? copy.home : project.label]))

  const signedWorkspace = registry?.connections.some(
    connection => connection.id === connectionId && connection.transport === 'semantier-workspace-http'
  )

  // The selector advertises the explicit action for a real selected local
  // project. The dialog then rechecks the live owner, registry and catalog;
  // visibility is not authorization and must not depend on imperative reads
  // of an asynchronously activated gateway during render.
  const canLink=connection?.mode==='local'&&scopes.has(scope)&&/^p_[0-9a-f]{8}$/.test(scope)
  return (<>
    <AsimovSelect
      className="w-fit"
      label={copy.sectionLabel}
      onValueChange={value => {
        if(value===LINK){setLinkOpen(true);return}
        if (value === WORKSPACE) {
          navigate(`${SETTINGS_ROUTE}?tab=gateway&page=workspace-projects`)

          return
        }

        if (value === CREATE) {
          setSidebarOpen(true)
          openProjectCreate()

          return
        }

        if (value === MANAGE || value === ALL_PROJECTS) {
          exitProjectScope()
          setSidebarAgentsGrouped(value === MANAGE)
        } else if (scopes.has(value)) {
          goToProject(value)
        }

        setSidebarOpen(true)
      }}
      options={[
        { value: ALL_PROJECTS, label: copy.allProjects },
        ...Array.from(scopes, ([value, label]) => ({ value, label })),
        { value: MANAGE, label: t.sidebar.showProjects },
        { value: CREATE, label: copy.newButton },
        ...(canLink?[{value:LINK,label:locale.startsWith('zh')?'\u5173\u8054\u4e91\u7aef\u9879\u76ee':'Link to Cloud project'}]:[]),
        ...(signedWorkspace ? [{ value: WORKSPACE, label: t.settings.subpages.workspaceProjects }] : [])
      ]}
      placement="adjacent"
      value={scopes.has(scope) ? scope : ALL_PROJECTS}
    />
    {linkOpen&&<LocalProjectLinkDialog onOpenChange={setLinkOpen} open={linkOpen}/>}
  </>)
}
