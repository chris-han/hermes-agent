import type { ComponentType } from 'react'

import type { WorkspaceDecisionContext, WorkspaceHistory, WorkspaceScope } from '../../shared/src/workspace-session'
import type { DesktopWorkspaceApi } from '../electron/semantier-workspace-ipc'

type DesktopApi = Window['hermesDesktop']

export type WorkspaceCapabilityTab = 'skills' | 'toolsets' | 'plugins' | 'marketplace'

export interface WorkspaceViews {
  scheduledWorkView?: ComponentType
  organizationSettingsView?: ComponentType
  accountSettingsView?: ComponentType
  providerSettingsView?: ComponentType<{ advanced: boolean }>
  personalWeixinView?: ComponentType<{ onClose: () => void; onConnected: () => void }>
  capabilitiesView?: ComponentType<{
    tab: WorkspaceCapabilityTab
    onTabChange: (tab: WorkspaceCapabilityTab) => void
  }>
}

/** The signed Workspace reads used by the Desktop Cloud transport. */
export interface RendererWorkspacePort {
  identity: DesktopWorkspaceApi['identity']
  history: DesktopWorkspaceApi['history']
  nativeHistory?: DesktopWorkspaceApi['nativeHistory']
  nativeContext?: DesktopWorkspaceApi['nativeContext']
  bindNativeContext?: DesktopWorkspaceApi['bindNativeContext']
  createWeixinWork?: DesktopWorkspaceApi['createWeixinWork']
  updateWeixinWork?: DesktopWorkspaceApi['updateWeixinWork']
  approveWeixin?: DesktopWorkspaceApi['approveWeixin']
  weixinWork?: DesktopWorkspaceApi['weixinWork']
  weixinWorkQr?: DesktopWorkspaceApi['weixinWorkQr']
  ensureWingmanChat?: DesktopWorkspaceApi['ensureWingmanChat']
  createSession?: DesktopWorkspaceApi['createSession']
  cancelNative?: DesktopWorkspaceApi['cancelNative']
  interrupt?: DesktopWorkspaceApi['interrupt']
  sendNative?: DesktopWorkspaceApi['sendNative']
  send?: DesktopWorkspaceApi['send']
  sendDecisionContext?: (
    origin: string, scope: WorkspaceScope, sessionId: string, message: string,
    requestIdentity: string, decisionContext: WorkspaceDecisionContext
  ) => Promise<WorkspaceHistory>
}

/** Host services consumed by the shared renderer; native capabilities stay optional. */
export type RendererHost = Pick<
  DesktopApi,
  'api' | 'getConnection' | 'getBootProgress' | 'onBootProgress' | 'onBackendExit'
> &
  Partial<Omit<DesktopApi, 'workspace'>> & {
    /** False when Workspace Main replaces the native multi-profile/runtime REST surface. */
    nativeRuntimeControl?: boolean
    navigate?: (to: string) => void
    workspaceRoutePaths?: ReadonlySet<string>
    workspace?: RendererWorkspacePort
  } & WorkspaceViews

let installedHost: RendererHost | null = null

/** Install a real host adapter for this renderer root. This never writes to window.hermesDesktop. */
export function installRendererHost(host: RendererHost): () => void {
  const previous = installedHost
  installedHost = host

  return () => {
    if (installedHost === host) {installedHost = previous}
  }
}

/** Prefer an explicitly installed host adapter, then the genuine Electron preload. */
export function getRendererHost(): RendererHost | undefined {
  if (installedHost) {return installedHost}

  if (typeof window !== 'undefined' && window.hermesDesktop) {return window.hermesDesktop}

  return undefined
}

/** Whether the current host provides native Desktop profile/status/config REST routes. */
export function supportsNativeRuntimeControl(): boolean {
  return getRendererHost()?.nativeRuntimeControl !== false
}
