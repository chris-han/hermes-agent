import type { WorkspaceIdentity, WorkspaceScope } from './semantier-workspace-client'

export const DEFAULT_SEMANTIER_WORKSPACE_ORIGIN = 'https://cloud.semantier.cn'

// A generic gateway draft or a silent cookie renewal must never open the
// upstream provider login against a known Semantier account origin.
export function externalGatewayLoginUrl(
  url: string, sources: readonly { id: string; url?: string; transport?: 'semantier-workspace-http' }[], id?: string
) {
  const { origin } = new URL(url)

  const workspace = sources.some(source => source.transport === 'semantier-workspace-http' &&
    (source.id === id || (source.url && new URL(source.url).origin === origin)))

  if (origin === DEFAULT_SEMANTIER_WORKSPACE_ORIGIN || workspace) {
    throw new Error('Use native Semantier Cloud sign-in for this workspace.')
  }

  return url
}

export type WeixinProvider = 'weixin' | 'weixin_pc'
export type WeixinPurpose = 'login' | 'link'
export type WeixinChoice = 'switch_existing' | 'create_new_and_rebind'
export type ModelPreference = { id: string; label: string }
export const recommendedPreference = 'platform_recommended'

export interface WorkspaceQrStatus {
  status: string
  identity?: WorkspaceIdentity
  resolution?: string
  qrImage?: string
}

export interface WorkspaceAuthApi {
  passwordLogin: (origin: string, login: string, password: string) => Promise<WorkspaceIdentity>
  passwordRegister: (origin: string, login: string, password: string, confirmation: string, preference: string) => Promise<WorkspaceIdentity>
  modelPreferences: (origin: string) => Promise<ModelPreference[]>
  startWeixin: (origin: string, provider?: WeixinProvider, purpose?: WeixinPurpose, preference?: string) =>
    Promise<WorkspaceQrStatus & { state: string; scanData: string }>
  weixinStatus: (origin: string, state: string) => Promise<WorkspaceQrStatus>
  cancelWeixin: (origin: string, state: string) => Promise<void>
  resolveWeixin: (origin: string, resolution: string, action: WeixinChoice) => Promise<WorkspaceIdentity>
}

function consistentScope(identity: WorkspaceIdentity) {
  const user = identity.user

  return (user?.organization_id === undefined || user.organization_id === identity.organization_id) &&
    (identity.currentWorkspaceId === undefined || identity.currentWorkspaceId === identity.workspace?.id) &&
    (identity.membership_status === undefined || identity.membership_status === 'active') &&
    (user?.membership_status === undefined || user.membership_status === 'active')
}

// This is the account handoff contract, stricter than an inventory display hint.
export function signedWorkspaceScope(identity?: WorkspaceIdentity | null): WorkspaceScope {
  const userId = identity?.user?.user_id
  const workspaceId = identity?.workspace?.id
  const organizationId = identity?.organization_id

  if (identity?.authenticated !== true || typeof userId !== 'string' || !userId.trim() ||
      typeof workspaceId !== 'string' || !workspaceId.trim() || identity.user?.workspace_id !== workspaceId ||
      typeof organizationId !== 'string' || !organizationId.trim() || !consistentScope(identity)) {
    throw new Error('Semantier Cloud did not return a verified account and workspace.')
  }

  return { userId, workspaceId, organizationId }
}

type Request = (path: string, body?: Record<string, unknown>, method?: string, signal?: AbortSignal) => Promise<Response>

// JSON parse errors can include the response text. Never propagate that through IPC.
export async function readAccountJson(response: Response) {
  const result = await response.json().catch(() => null)

  if (!result || typeof result !== 'object' || Array.isArray(result)) {
    throw new Error('Invalid Semantier account response.')
  }

  return result
}

export interface PasswordSubject { userId: string; workspaceSlug?: string }

async function passwordSubject(response: Response): Promise<PasswordSubject> {
  const result = await readAccountJson(response)

  if (result?.ok !== true || result.authenticated !== true ||
      typeof result.user?.user_id !== 'string' || !result.user.user_id.trim()) {
    throw new Error('Semantier Cloud did not confirm this password request.')
  }

  const workspaceSlug = result.workspace_slug ?? result.user.workspace_slug

  if (workspaceSlug !== undefined && (typeof workspaceSlug !== 'string' || !workspaceSlug.trim() ||
      (result.user.workspace_slug !== undefined && result.user.workspace_slug !== workspaceSlug))) {
    throw new Error('Invalid Semantier account workspace.')
  }

  return { userId: result.user.user_id, workspaceSlug }
}

function publicModel(model: Partial<ModelPreference>): model is ModelPreference {
  return typeof model?.id === 'string' && /^[a-zA-Z0-9._-]{1,128}$/.test(model.id) &&
    model.id !== recommendedPreference && typeof model.label === 'string' && !!model.label.trim() && model.label.length <= 128
}

function qrResult(data: Record<string, unknown>, state?: string) {
  if (state && data.state !== undefined && data.state !== state) {
    throw new Error('The Weixin challenge changed.')
  }

  return {
    authenticated: data.authenticated === true,
    status: typeof data.status === 'string' ? data.status : 'invalid',
    qrImage: typeof data.qr_image === 'string' && data.qr_image.startsWith('data:image/png;base64,') ? data.qr_image : undefined,
    resolution: typeof data.resolution === 'string' ? data.resolution : undefined
  }
}

// Uses the same origin-validated request, CSRF, timeout and session as /auth/context.
export function workspaceAuthRequests(request: Request) {
  return {
    async passwordLogin(login: string, password: string, signal?: AbortSignal) {
      return passwordSubject(await request('/auth/password/login', { login, password }, 'POST', signal))
    },
    async passwordRegister(login: string, password: string, confirmation: string, preference: string, signal?: AbortSignal) {
      return passwordSubject(await request('/auth/password/register', {
        login, password, password_confirm: confirmation, model_preference: preference
      }, 'POST', signal))
    },
    async modelPreferences(): Promise<ModelPreference[]> {
      const { models } = await readAccountJson(await request('/auth/model-preferences'))

      if (!Array.isArray(models)) {throw new Error('No signup model preferences available.')}

      return models.filter(publicModel).map(({ id, label }) => ({ id, label }))
    },
    async startWeixin(provider: WeixinProvider = 'weixin', purpose: WeixinPurpose = 'login',
      preference = recommendedPreference, signal?: AbortSignal) {
      try {
        const data = await readAccountJson(await request('/auth/weixin/login/start', {
          purpose,
          ...(provider === 'weixin_pc' ? { provider } : {}),
          ...(purpose === 'login' && provider === 'weixin' ? { model_preference: preference } : {})
        }, 'POST', signal))

        return {
          ...qrResult(data),
          state: typeof data.state === 'string' ? data.state : '',
          scanData: typeof data.qr_scan_data === 'string' ? data.qr_scan_data : ''
        }
      } catch (error) {
        if (purpose === 'link' && (error as { statusCode?: number }).statusCode === 401) {
          return { ...qrResult({ status: 'sign_in_required' }), state: '', scanData: '' }
        }

        throw error
      }
    },
    async weixinStatus(state: string, signal?: AbortSignal) {
      const response = await request('/auth/weixin/login/status?state=' + encodeURIComponent(state), undefined, 'GET', signal)
        .catch(error => {
          if ([502, 503, 504].includes((error as { statusCode?: number }).statusCode ?? 0)) {return null}

          throw error
        })

      return qrResult(response ? await readAccountJson(response) : { status: 'retry_later' }, state)
    },
    async resolveWeixin(resolution: string, action: WeixinChoice, signal?: AbortSignal) {
      return qrResult(await readAccountJson(await request('/auth/weixin/login/resolve', { resolution, action }, 'POST', signal)), resolution)
    }
  }
}
