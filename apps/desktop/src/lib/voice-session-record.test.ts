import { describe, expect, it } from 'vitest'

import { placeVoiceSessionRecords, readVoiceSessionRecord, voiceHistorySnapshotCurrent } from './voice-session-record'

const a = 'a'.repeat(32), b = 'b'.repeat(32)

function wire(epoch: string, end: number) {
  return { role: 'system', display_kind: 'native_voice_session', record_id: 'native_voice_session:' + epoch,
    timestamp: end, display_metadata: { native_voice_session: {
      epoch, ended_at: end, started_at: end - 3, status: 'completed', partial: false, retain_original: false,
      segments: [{ channel: 'assistant_playback', offset_ms: 2000, text: 'assistant witness', boundary_known: true },
        { channel: 'microphone', offset_ms: 10, text: 'user witness', boundary_known: false }]
    } } }
}

describe('native voice Canvas record projection', () => {
  it.each(['queued', 'transcribing'])('keeps %s receipts status-only and drops malformed progress', status => {
    const row = wire(a, 10)
    const receipt = row.display_metadata.native_voice_session

    receipt.status = status
    expect(readVoiceSessionRecord(row)).toBeUndefined()
    receipt.segments = []
    expect(readVoiceSessionRecord(row)).toMatchObject({ status, segments: [], retain_original: false })
    receipt.partial = true
    expect(readVoiceSessionRecord(row)).toBeUndefined()
    receipt.partial = false
    receipt.retain_original = true
    expect(readVoiceSessionRecord(row)).toBeUndefined()
  })

  it('copies a monotonic elapsed duration and rejects malformed values', () => {
    const row = wire(a, 10)
    const value = row.display_metadata.native_voice_session
    Object.assign(value, { duration_ms: 2956 })
    expect(readVoiceSessionRecord(row)?.duration_ms).toBe(2956)

    for (const duration_ms of [-1, 1.5, '500', Number.NaN, Number.MAX_SAFE_INTEGER + 1]) {
      Object.assign(value, { duration_ms })
      expect(readVoiceSessionRecord(row)).toBeUndefined()
    }
  })

  it('accepts exact receipt and preserves channel/time order', () => {
    const record = readVoiceSessionRecord(wire(a, 10))!
    expect(record.segments.map(v => [v.channel, v.offset_ms])).toEqual([['microphone', 10], ['assistant_playback', 2000]])
    expect(record.started_at).toBe(7)
  })
  it('rejects wrong identity, timestamp, wrong role and physical message row', () => {
    const row = wire(a, 10)

    for (const invalid of [null, {}, { ...row, role: 'user' }, { ...row, timestamp: 11 },
      { ...row, record_id: 'native_voice_session:' + b }, { ...row, row_id: 3 }]) {
      expect(readVoiceSessionRecord(invalid)).toBeUndefined()
    }
  })
  it('accepts true empty status-only records but never content for disabled/busy', () => {
    const row = wire(a, 10)
    const receipt = row.display_metadata.native_voice_session
    receipt.status = 'disabled'
    expect(readVoiceSessionRecord(row)).toBeUndefined()
    receipt.segments = []
    expect(readVoiceSessionRecord(row)?.status).toBe('disabled')
    receipt.retain_original = true
    expect(readVoiceSessionRecord(row)).toBeUndefined()
  })
  it('places receipts after a complete physical turn, without changing the turn groups or topology', () => {
    const groups = [{ id:'turn1', first:5, last:15 }, {id:'turn2', first:20,last:30}]
    const initial = JSON.stringify(groups)
    const one = readVoiceSessionRecord(wire(a, 10))!, two = readVoiceSessionRecord(wire(b, 32))!
    const result = placeVoiceSessionRecords(groups, [two, one, one], false, false)
    expect([...result.before.entries()].map(([id, records]) => [id, records.map(row=>row.epoch)])).toEqual([['turn2',[a]]])
    expect(result.after.map(row=>row.epoch)).toEqual([b])
    expect(JSON.stringify(groups)).toBe(initial)
  })
  it('does not show old records in a physically truncated tail, even when no local windowing happened', () => {
    const groups = [{id:'tail',first:20,last:30}]
    const old = readVoiceSessionRecord(wire(a, 10))!
    expect(placeVoiceSessionRecords(groups,[old],false,true).before.size).toBe(0)
    expect(placeVoiceSessionRecords(groups,[old],false,true).after).toEqual([])
    expect(placeVoiceSessionRecords(groups,[old],false,false).before.get('tail')?.[0]).toBe(old)
    expect(placeVoiceSessionRecords([{id:'unknown'}],[old],false,true).after).toEqual([])
  })
  it('historical page excludes outside bounds and does not invent anchor for missing timestamps', () => {
    const groups = [{id:'window',first:5,last:15}]
    const rows = [readVoiceSessionRecord(wire(a, 10))!, readVoiceSessionRecord(wire(b, 20))!]
    expect(placeVoiceSessionRecords(groups,rows,true,true).after.map(row=>row.epoch)).toEqual([a])
    expect(placeVoiceSessionRecords([{id:'unknown'}],rows,true,false).after).toEqual([])
  })
  it('fails closed for empty truncated physical tail but renders genuine voice-only live history', () => {
    const record = readVoiceSessionRecord(wire(a, 10))!
    expect(placeVoiceSessionRecords([], [record], false, true).after).toEqual([])
    expect(placeVoiceSessionRecords([], [record], false, false).after).toEqual([record])
  })
  it('never exposes a snapshot after same-key reconnect or changed binding', () => {
    const gateway = {}, binding = {}
    const previous = {key:'same',epoch:'3:7',gateway,binding}
    expect(voiceHistorySnapshotCurrent(previous,'same','3:7',gateway,binding)).toBe(true)
    expect(voiceHistorySnapshotCurrent(previous,'same','3:8',gateway,binding)).toBe(false)
    expect(voiceHistorySnapshotCurrent(previous,'same',null,gateway,binding)).toBe(false)
    expect(voiceHistorySnapshotCurrent(previous,'same','3:7',{},binding)).toBe(false)
    expect(voiceHistorySnapshotCurrent(previous,'same','3:7',gateway,{})).toBe(false)
    expect(voiceHistorySnapshotCurrent(previous,'other','3:7',gateway,binding)).toBe(false)
  })
})
