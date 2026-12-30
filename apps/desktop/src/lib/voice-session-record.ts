import { acceptNativeTranscript, type NativeTranscript } from './native-duplex-contract'

export interface VoiceSessionRecord extends NativeTranscript {
  started_at?: number
  duration_ms?: number
}

/** Only owner-projected display history records, never normal prompts. */
type VoiceSessionWireRow = {
  role: string
  display_kind?: string
  record_id?: string
  row_id?: number
  id?: number
  timestamp?: number
  display_metadata?: unknown
}

function transcriptMetadata(row: VoiceSessionWireRow) {
  const raw = row.display_metadata
  let metadata: unknown = raw

  if (typeof raw === 'string') {
    try { metadata = JSON.parse(raw) } catch { return undefined }
  }

  if (!metadata || typeof metadata !== 'object') { return undefined }
  const value = (metadata as Record<string, unknown>).native_voice_session

  if (!value || typeof value !== 'object') { return undefined }

  return value as Record<string, unknown>
}

function projectTranscript(value: Record<string, unknown>, transcript: NativeTranscript): VoiceSessionRecord | undefined {
  const { started_at: started, duration_ms: duration } = value

  if (duration !== undefined && (typeof duration !== 'number' || !Number.isSafeInteger(duration) || duration < 0)) { return undefined }

  if (started !== undefined && (typeof started !== 'number' || !Number.isFinite(started)
      || started <= 0 || started > transcript.ended_at)) { return undefined }

  return {
    epoch: transcript.epoch, ended_at: transcript.ended_at,
    ...(typeof started === 'number' ? { started_at: started } : {}),
    ...(typeof duration === 'number' ? { duration_ms: duration } : {}),
    status: transcript.status, partial: transcript.partial,
    retain_original: false, provider: transcript.provider, model: transcript.model,
    segments: transcript.segments.map(part => ({
      offset_ms: part.offset_ms, channel: part.channel, text: part.text, boundary_known: part.boundary_known
    })).sort((left, right) => left.offset_ms - right.offset_ms)
  }
}

export function readVoiceSessionRecord(valueRow: unknown): VoiceSessionRecord | undefined {
  if (!valueRow || typeof valueRow !== 'object') { return undefined }
  const row = valueRow as VoiceSessionWireRow

  if (row.role !== 'system' || row.display_kind !== 'native_voice_session'
      || row.row_id !== undefined || row.id !== undefined) { return undefined }

  const value = transcriptMetadata(row)
  if (!value) { return undefined }
  const transcript = acceptNativeTranscript(value)

  if (!transcript || transcript.ended_at <= 0 || transcript.ended_at > 8.64e12 || row.timestamp !== transcript.ended_at
      || row.record_id !== `native_voice_session:${transcript.epoch}`) { return undefined }

  return projectTranscript(value, transcript)
}

/** Display-only anchors after the physical repository has established turn
 * topology. An occurrence inside a physical turn is shown at the next complete
 * turn boundary; it never splits tool continuation, branch or sticky prompt. */
export interface VoiceDisplayGroup { id: string; first?: number; last?: number }
export interface VoiceDisplayPlacement { before: Map<string, VoiceSessionRecord[]>; after: VoiceSessionRecord[] }

export function placeVoiceSessionRecords(groups: readonly VoiceDisplayGroup[], records: readonly VoiceSessionRecord[],
  historical: boolean, hasOlderPhysical: boolean): VoiceDisplayPlacement {
  const before = new Map<string, VoiceSessionRecord[]>()
  const after: VoiceSessionRecord[] = []

  const times = groups.flatMap(group => [group.first, group.last])
    .filter((v): v is number => typeof v === 'number' && Number.isFinite(v) && v > 0)

  if ((historical || hasOlderPhysical) && !times.length) { return { before, after } }
  const first = times.length ? Math.min(...times) : undefined
  const last = times.length ? Math.max(...times) : undefined
  const unique = new Map<string, VoiceSessionRecord>()

  for (const record of records) {
    if ((hasOlderPhysical || historical) && first !== undefined && record.ended_at < first) { continue }

    if (historical && (last === undefined || record.ended_at > last)) { continue }

    if (!unique.has(record.epoch)) { unique.set(record.epoch, record) }
  }

  for (const record of [...unique.values()].sort((a,b) => a.ended_at - b.ended_at || a.epoch.localeCompare(b.epoch))) {
    const anchor = groups.find(group => group.first !== undefined && group.first > record.ended_at)

    if (!anchor) { after.push(record);

 continue }

    before.set(anchor.id, [...(before.get(anchor.id) ?? []), record])
  }

  return { before, after }
}

export function voiceHistorySnapshotCurrent(snapshot: { key: string; epoch: string | null; gateway: unknown; binding: unknown } | null,
  key: string, epoch: string | null, gateway: unknown, binding: unknown): boolean {
  return Boolean(epoch && snapshot && snapshot.key === key && snapshot.epoch === epoch
    && snapshot.gateway === gateway && snapshot.binding === binding)
}
