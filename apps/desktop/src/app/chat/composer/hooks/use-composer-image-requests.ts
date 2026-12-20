import { useLayoutEffect, useRef } from 'react'

import { triggerHaptic } from '@/lib/haptics'
import { $activeGatewayRoute } from '@/store/gateway'

import { type ComposerTarget, onComposerAttachImagesRequest } from '../focus'
import type { ChatBarProps } from '../types'

/** Browser pins arrive as separate events. Keep native writes ordered within the receiving draft. */
export function useComposerImageRequests(
  targetKey: ComposerTarget,
  draft: string | null,
  onAttachImageBlob: ChatBarProps['onAttachImageBlob']
) {
  const latest = useRef(onAttachImageBlob)
  latest.current = onAttachImageBlob

  useLayoutEffect(() => {
    let generation = 0
    let pending = Promise.resolve()

    const offRoute = $activeGatewayRoute.listen(() => {
      generation++
      pending = Promise.resolve()
    })

    const unsubscribe = onComposerAttachImagesRequest(({ blobs, target }) => {
      const attach = latest.current

      if (target !== targetKey || !attach) {
        return
      }

      triggerHaptic('selection')
      const requested = generation
      const isCurrent = () => requested === generation

      for (const blob of blobs) {
        const save = async () => {
          if (isCurrent()) {
            await attach(blob, isCurrent)
          }
        }

        pending = pending.then(save, save)
      }
    })

    return () => {
      generation++
      offRoute()
      unsubscribe()
    }
  }, [draft, targetKey])
}
