import { atom } from 'nanostores'
import { useCallback, useLayoutEffect, useRef } from 'react'

// A renderer can briefly have two mounted Chat surfaces during a switch.
// Only actual capture competes for the audio clock. End acknowledgements and
// CPU transcription must never keep a sidebar refresh on hold.
const captures = atom(0)

export function useLiveCapture(capturing: boolean) {
  useLayoutEffect(() => {
    if (!capturing) { return }
    captures.set(captures.get() + 1)

    return () => { captures.set(captures.get() - 1) }
  }, [capturing])
}

/** Share a trailing list read across turn-complete and sessions.changed.
 *  Active transcripts, status updates and explicit reads keep their own paths. */
export function useBackgroundSessionList(refresh: () => Promise<void>) {
  const pending = useRef<(() => void) | null>(null)

  useLayoutEffect(() => () => {
    pending.current?.()
    pending.current = null
  }, [refresh])

  return useCallback(async () => {
    if (!captures.get()) { return refresh() }

    pending.current ??= captures.listen(count => {
      if (count) { return }
      pending.current?.()
      pending.current = null
      void refresh().catch(() => undefined)
    })
  }, [refresh])
}
