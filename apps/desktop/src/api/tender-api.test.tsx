import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { useTenderApi } from '../../../../semantier-runtime/src/plugins/tender_journey/desktop/plugin.js'

vi.mock('@hermes/plugin-sdk', () => ({ OfficeDocumentRendererSlot: undefined }))

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it('keeps Tender read requests stable across renders and binds the current review session', async () => {
  const tenderReview = vi.fn(async () => ({ status: 'AVAILABLE' }))
  vi.stubGlobal('window', { hermesDesktop: { workspace: { tenderReview } } })
  const props = { cloudOrigin: 'https://cloud.semantier.cn', managed: true, session: 'session-one' }

  const { result, rerender } = renderHook(({ cloudOrigin, managed, session }) =>
    useTenderApi(cloudOrigin, managed, session), { initialProps: props })

  const firstRequest = result.current

  rerender(props)
  expect(result.current).toBe(firstRequest)

  await act(async () => {
    await result.current('/default-law-pack')
  })
  expect(tenderReview).toHaveBeenCalledExactlyOnceWith('https://cloud.semantier.cn',
    '/api/plugins/tender_journey/default-law-pack?session_ref=session-one', 'GET', undefined)

  rerender({ ...props, session: 'session-two' })
  expect(result.current).not.toBe(firstRequest)
  await act(async () => {
    await result.current('/context')
  })
  expect(tenderReview).toHaveBeenLastCalledWith('https://cloud.semantier.cn',
    '/api/plugins/tender_journey/context?session_ref=session-two', 'GET', undefined)

  const sourceRequest = { material_context_revision: 2 }
  await act(async () => {
    await result.current('/prepared-source?session_ref=session-one', {
      method: 'POST', body: sourceRequest,
    })
  })
  expect(tenderReview).toHaveBeenLastCalledWith('https://cloud.semantier.cn',
    '/api/plugins/tender_journey/prepared-source?session_ref=session-two', 'POST', sourceRequest)
})

it('uses the signed browser contribution for the selected Tender session', async () => {
  const rest = vi.fn(async () => ({}))
  const { result } = renderHook(() => useTenderApi('https://workspace.example', true, 'my session', rest))
  await result.current('/context?session_ref=other')
  expect(rest).toHaveBeenCalledWith('/context?session_ref=my+session', {})
})
