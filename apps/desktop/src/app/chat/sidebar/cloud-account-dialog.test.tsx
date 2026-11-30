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
  const status = vi.fn()
    .mockResolvedValueOnce({ status: 'wait', qrImage: image })
    .mockResolvedValueOnce({ status: 'confirmed' })
  const api = {
    identity: async () => ({ authenticated: false, protected_weixin_pc_qr: true }),
    startWeixin: start,
    weixinStatus: status,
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
    startWeixin: (_origin, provider, purpose) => client.startWeixin(provider, purpose),
  } satisfies Pick<DesktopWorkspaceApi, 'startWeixin'>

  const onClose = vi.fn()
  render(<CloudAccountDialog api={api as DesktopWorkspaceApi} linkProvider="weixin_pc" onClose={onClose} />)

  fireEvent.click(screen.getByRole('button', { name: 'Personal Weixin PC' }))

  expect(await screen.findByText('Sign in to Semantier Cloud again, then retry this connection.')).toBeTruthy()
  expect(screen.queryByRole('img', { name: 'Weixin QR code' })).toBeNull()
  expect(transport).toHaveBeenCalledOnce()
  expect(onClose).not.toHaveBeenCalled()
})
