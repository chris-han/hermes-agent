import { renderHook, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { requestComposerAttachImages } from '../focus'

import { useComposerImageRequests } from './use-composer-image-requests'

it('keeps six separate Browser requests in order across a slow native save', async () => {
  const added: string[] = []
  let release!: () => void

  const slow = new Promise<void>(resolve => {
    release = resolve
  })

  const attach = vi.fn(async (blob: Blob) => {
    if ((blob as File).name === '3.png') {
      await slow
    }

    added.push((blob as File).name)
  })

  const hook = renderHook(() => useComposerImageRequests('main', 'draft', attach))

  for (let n = 1; n <= 6; n++) {
    requestComposerAttachImages([new File(['x'], n + '.png')], { target: 'main' })
  }

  await waitFor(() => expect(attach.mock.calls.length).toBeGreaterThanOrEqual(3))
  release()
  await waitFor(() => expect(added).toHaveLength(6))
  expect(added).toEqual(['1.png', '2.png', '3.png', '4.png', '5.png', '6.png'])
  hook.unmount()
})

it('drops pending images when the destination draft changes', async () => {
  let release!: () => void

  const slow = new Promise<void>(resolve => {
    release = resolve
  })

  const attach = vi.fn(async (_blob: Blob, current?: () => boolean) => {
    await slow

    return current?.()
  })

  const hook = renderHook(key => useComposerImageRequests('main', key, attach), { initialProps: 'first' })
  requestComposerAttachImages([new Blob(), new Blob()], { target: 'main' })
  await waitFor(() => expect(attach).toHaveBeenCalled())
  hook.rerender('second')
  release()
  await expect(attach.mock.results[0].value).resolves.toBe(false)
  expect(attach).toHaveBeenCalledOnce()
  hook.unmount()
})
