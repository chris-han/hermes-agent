// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { describe, expect, it, vi } from 'vitest'

import { useBackgroundSessionList, useLiveCapture } from './use-live-session-refresh'

describe('background session lists during Live', () => {
  it('coalesces passive refreshes until the last capture ends and keeps the list live outside calls', async () => {
    const refresh = vi.fn(async () => {})
    const list = renderHook(() => useBackgroundSessionList(refresh))

    await list.result.current()
    expect(refresh).toHaveBeenCalledOnce()
    const live = renderHook(({ active }) => useLiveCapture(active), { initialProps: { active: true } })
    const other = renderHook(() => useLiveCapture(true))
    await list.result.current()
    await list.result.current()
    expect(refresh).toHaveBeenCalledOnce()

    live.rerender({ active: false })
    expect(refresh).toHaveBeenCalledOnce()
    other.unmount()
    expect(refresh).toHaveBeenCalledTimes(2)
    await list.result.current()
    expect(refresh).toHaveBeenCalledTimes(3)
    live.unmount()
    list.unmount()
  })

  it('drops a deferred refresh on owner change or unmount', async () => {
    const previous = vi.fn(async () => {})
    const next = vi.fn(async () => {})
    const live = renderHook(() => useLiveCapture(true))
    const list = renderHook(refresh => useBackgroundSessionList(refresh), { initialProps: previous })
    await list.result.current()
    list.rerender(next)
    await list.result.current()
    list.unmount()
    live.unmount()
    expect(previous).not.toHaveBeenCalled()
    expect(next).not.toHaveBeenCalled()
  })
})
