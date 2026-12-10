// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { createSemantierWorkspaceClient } from '../../../../electron/semantier-workspace-client'
import type { DesktopWorkspaceApi } from '../../../../electron/semantier-workspace-ipc'

import { CloudAccountDialog } from './cloud-account-dialog'

vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: 'en', t: { common: { close: 'Close' } } }) }))

it('uses the PC provider on Desktop and displays the native QR before Cloud confirmation', async () => {
  const image = 'data:image/png;base64,iVBORw0KGgo='
  const start = vi.fn(async () => ({ state: 'pc-state', scanData: '', status: 'wait' }))

  const status = vi
    .fn()
    .mockResolvedValueOnce({ status: 'wait', qrImage: image })
    .mockResolvedValueOnce({ status: 'confirmed' })

  const api = {
    identity: async () => ({ authenticated: false, protected_weixin_pc_qr: true }),
    startWeixin: start,
    weixinStatus: status
  } as unknown as DesktopWorkspaceApi

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api} onClose={onClose} />)

  expect(await screen.findByRole('button', { name: 'Weixin iLink' })).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))
  expect(start).toHaveBeenCalledWith(expect.any(String), 'weixin_pc', 'login')
  const qr = await screen.findByRole('img', { name: 'Weixin QR code' }, { timeout: 3500 })
  expect(qr.getAttribute('src')).toBe(image)
  await waitFor(() => expect(onClose).toHaveBeenCalledOnce(), { timeout: 3500 })
})

it('asks the owner to sign in again when Identity rejects the current link session', async () => {
  const transport = vi.fn(async () => new Response(null, { status: 401 }))
  const client = createSemantierWorkspaceClient('https://cloud.semantier.cn', transport)

  const api = {
    startWeixin: (_origin, provider, purpose) => client.startWeixin(provider, purpose)
  } satisfies Pick<DesktopWorkspaceApi, 'startWeixin'>

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as DesktopWorkspaceApi} linkProvider="weixin_pc" onClose={onClose} />)

  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))

  expect(await screen.findByText('Sign in to Semantier Cloud again, then retry this connection.')).toBeTruthy()
  expect(screen.queryByRole('img', { name: 'Weixin QR code' })).toBeNull()
  expect(transport).toHaveBeenCalledOnce()
  expect(onClose).not.toHaveBeenCalled()
})

it('keeps the same PC QR challenge through a transient status failure', async () => {
  const image = 'data:image/png;base64,iVBORw0KGgo='

  const transport = vi
    .fn()
    .mockResolvedValueOnce(Response.json({ state: 'pc-state', status: 'wait' }))
    .mockResolvedValueOnce(Response.json({ status: 'wait', qr_image: image }))
    .mockResolvedValueOnce(new Response(null, { status: 503 }))
    .mockResolvedValueOnce(Response.json({ status: 'confirmed' }))

  const client = createSemantierWorkspaceClient('https://cloud.semantier.cn', transport)

  const api = {
    startWeixin: (_origin, provider, purpose) => client.startWeixin(provider, purpose),
    weixinStatus: (_origin, state) => client.weixinStatus(state)
  } satisfies Pick<DesktopWorkspaceApi, 'startWeixin' | 'weixinStatus'>

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as DesktopWorkspaceApi} linkProvider="weixin_pc" onClose={onClose} />)
  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))

  await screen.findByRole('img', { name: 'Weixin QR code' }, { timeout: 3000 })
  await waitFor(() => expect(transport).toHaveBeenCalledTimes(3), { timeout: 2000 })
  expect(screen.getByRole('img', { name: 'Weixin QR code' }).getAttribute('src')).toBe(image)
  await waitFor(() => expect(onClose).toHaveBeenCalledOnce(), { timeout: 4500 })
  const urls = transport.mock.calls.map(([url]) => new URL(url))
  expect(urls.map(url => url.pathname)).toEqual([
    '/auth/weixin/login/start',
    '/auth/weixin/login/status',
    '/auth/weixin/login/status',
    '/auth/weixin/login/status'
  ])
  expect(urls.slice(1).map(url => url.searchParams.get('state'))).toEqual(['pc-state', 'pc-state', 'pc-state'])
})
