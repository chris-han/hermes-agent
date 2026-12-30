import { useCallback, useLayoutEffect, useMemo, useState, useSyncExternalStore } from 'react'

import { canonicalOwnerProfile, canonicalProfile } from '@/api/canonical-protocol'
import { usePaneVisible } from '@/components/pane-shell/pane-visibility'
import type { HermesGateway } from '@/hermes'
import { readVoiceSessionRecord, voiceHistorySnapshotCurrent, type VoiceSessionRecord } from '@/lib/voice-session-record'

type Cursor = { ended_at: number; epoch: string }
type Snapshot = { gateway: HermesGateway; binding: unknown; key: string; epoch: string; records: VoiceSessionRecord[]; cursor: Cursor | null; loading: boolean; error: boolean; signal: AbortSignal; loadOlder: () => Promise<boolean> }
const EMPTY: VoiceSessionRecord[] = []

function parseVoicePage(value: unknown, storedId: string, inputCursor: Cursor | null) {
  if (!value || typeof value !== 'object') { throw new Error('Invalid voice record response') }
  const page = value as { session_id?: unknown; records?: unknown; next_cursor?: unknown }
  if (page.session_id !== storedId || !Array.isArray(page.records) || page.records.length > 50) {
    throw new Error('Invalid voice record owner')
  }
  const accepted: VoiceSessionRecord[] = []
  let previous = inputCursor
  for (const entry of page.records) {
    const record = readVoiceSessionRecord(entry)
    if (!record || (previous && (record.ended_at > previous.ended_at
        || (record.ended_at === previous.ended_at && record.epoch >= previous.epoch)))) {
      throw new Error('Invalid voice record order')
    }
    accepted.push(record)
    previous = record
  }
  const next = page.next_cursor
  const tail = accepted.at(-1)
  // The strict descending order above also excludes a repeated input cursor.
  if (next != null && (!tail || typeof next !== 'object'
      || (next as Cursor).ended_at !== tail.ended_at || (next as Cursor).epoch !== tail.epoch)) {
    throw new Error('Invalid voice record cursor')
  }
  return { accepted, next: next == null ? null : { ended_at: (next as Cursor).ended_at, epoch: (next as Cursor).epoch } }
}

export function useVoiceSessionRecords({ gateway, storedId, runtimeId, profile, connectionId, enabled, binding }: {
  gateway?: HermesGateway | null; storedId: string | null; runtimeId: string | null;
  profile: string; connectionId: string; enabled: boolean; binding: unknown
}) {
  const visible = usePaneVisible()
  const subscribe = useCallback((notify: () => void) => gateway?.onState?.(() => notify()) ?? (() => {}), [gateway])
  const getEpoch = useCallback(() => gateway?.nativeVoiceHistoryEpoch?.() ?? null, [gateway])
  const epoch = useSyncExternalStore(subscribe, getEpoch, getEpoch)
  const key = JSON.stringify([connectionId, profile, storedId, runtimeId])
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null)
  // One committed view owns the read lifecycle. The snapshot carries its own
  // callback and retirement signal; no render values are mirrored into refs.
  useLayoutEffect(() => {
    if (!gateway || epoch === null || !storedId || !runtimeId || !enabled || !visible) { return }
    const controller = new AbortController()
    const isCurrent = () => !controller.signal.aborted && gateway.nativeVoiceHistoryEpoch() === epoch
    let busy = false
    let records: VoiceSessionRecord[] = []
    let cursor: Cursor | null = null
    let refreshPending = false
    const publish = (loading: boolean, error: boolean) => {
      if (isCurrent()) {
        setSnapshot({ gateway, binding, key, epoch, records, cursor, loading, error, signal: controller.signal, loadOlder })
      }
    }
    const read = async (older: boolean): Promise<boolean> => {
      if (!isCurrent()) { return false }
      if (busy) { if (!older) { refreshPending = true }; return false }
      if (older && !cursor) { return false }
      busy = true
      publish(true, false)
      try {
        const inputCursor = older ? cursor : null
        const value = await gateway.nativeVoiceRecords(storedId, profile, inputCursor, controller.signal)
        if (!isCurrent()) { return false }
        if (value === null) { records = []; cursor = null; publish(false, false); return false }
        const { accepted, next } = parseVoicePage(value, storedId, inputCursor)
        // Only an older page may extend a previously authorized result.
        const prior = new Map((older ? records : []).map(record => [record.epoch, record]))
        for (const record of accepted) { prior.set(record.epoch, record) }
        records = [...prior.values()]
        cursor = next
        publish(false, false)
        return Boolean(accepted.length)
      } catch {
        // On failed authorization/read, no old private record survives.
        records = []; cursor = null; publish(false, true); return false
      } finally {
        busy = false
        if (refreshPending && isCurrent()) {
          refreshPending = false; void read(false)
        }
      }
    }
    const loadOlder = (): Promise<boolean> => read(true)
    const off = gateway.on('session.updated', event => {
      if (event.session_id === storedId && canonicalOwnerProfile(event) === canonicalProfile(profile)
          && event.payload?.native_voice_records_changed === true) {
        void read(false)
      }
    })
    void read(false)
    return () => {
      controller.abort(); off()
    }
  }, [gateway, storedId, runtimeId, profile, connectionId, enabled, visible, key, binding, epoch])
  const page = enabled && visible && snapshot && !snapshot.signal.aborted
    && voiceHistorySnapshotCurrent(snapshot, key, epoch, gateway, binding) ? snapshot : null
  const loadOlder = page?.loadOlder
  const older = useCallback(() => loadOlder?.() ?? Promise.resolve(false), [loadOlder])
  return useMemo(() => ({ records: page?.records ?? EMPTY, hasOlder: Boolean(page?.cursor), loading: page?.loading ?? false,
    error: page?.error ?? false, loadOlder: older }), [page, older])
}
