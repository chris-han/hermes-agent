import { useAuiState } from '@assistant-ui/react'
import { useMemo } from 'react'

import type { ChatMessage } from '@/lib/chat-messages'
import { placeVoiceSessionRecords, type VoiceSessionRecord } from '@/lib/voice-session-record'

import { messageContentText } from './content'
import type { MessageGroup } from './list'
import { useTranscriptWindow } from './transcript-window'

export type DirectReply = NonNullable<ChatMessage['directPlayback']> & { text: string }
type Entry = { time?: number; reply?: DirectReply }
type CanvasRow = { group: MessageGroup; index: number } | { record: VoiceSessionRecord; replies?: DirectReply[] }

function indicesOf(group: MessageGroup) {
  return group.kind === 'turn' ? group.indices : [group.index]
}

function anchor(group: MessageGroup, entries: Entry[]) {
  const times = indicesOf(group).map(index => entries[index]?.time).filter((time): time is number => time !== undefined)

  return { id: group.id, first: times.length ? Math.min(...times) : undefined,
    last: times.length ? Math.max(...times) : undefined }
}

// Only fold direct replies when their own record made this page. Keep the
// physical turn intact for paging, row addressing and model history.
function projectGroup(group: MessageGroup, entries: Entry[], byEpoch: Map<string, DirectReply[]>) {
  const indices = indicesOf(group).filter(index => {
    const reply = entries[index]?.reply
    const target = reply && byEpoch.get(reply.epoch)

    if (!target || !reply) { return true }
    target.push(reply)

    return false
  })

  if (!indices.length) { return null }

  return group.kind === 'turn' && indices.length !== group.indices.length ? { ...group, indices } : group
}

export function useVoiceCanvas(groups: MessageGroup[], hiddenCount: number) {
  const { voiceHistory, isHistorical } = useTranscriptWindow()
  const hasRecords = Boolean(voiceHistory?.records.length)

  const signature = useAuiState(s => !hasRecords ? '' : JSON.stringify(s.thread.messages.map(message => {
    const time = message.metadata?.custom?.timelineTimestamp
    const entry: Entry = typeof time === 'number' && Number.isFinite(time) && time > 0 ? { time } : {}
    const playback = message.metadata?.custom?.directPlayback as ChatMessage['directPlayback']

    if (playback && message.role === 'assistant' && message.status.type === 'complete' &&
        message.content.every(part => part.type === 'text')) {
      const text = messageContentText(message.content)

      if (text) { entry.reply = { ...playback, text } }
    }

    return entry
  })))

  return useMemo<CanvasRow[]>(() => {
    if (!signature) { return groups.map((group, index) => ({ group, index })) }

    const entries: Entry[] = JSON.parse(signature)

    const { before, after } = placeVoiceSessionRecords(groups.map(group => anchor(group, entries)),
      voiceHistory?.records ?? [], Boolean(isHistorical), hiddenCount > 0 || Boolean(voiceHistory?.hasOlderPhysical))

    const byEpoch = new Map<string, DirectReply[]>()

    for (const record of [...before.values()].flat().concat(after)) { byEpoch.set(record.epoch, []) }

    const projected = groups.map(group => byEpoch.size ? projectGroup(group, entries, byEpoch) : group)
    const voice = (record: VoiceSessionRecord) => ({ record, replies: byEpoch.get(record.epoch) })
    const rows: CanvasRow[] = []

    groups.forEach((group, index) => {
      rows.push(...(before.get(group.id) ?? []).map(voice))
      const visible = projected[index]

      if (visible) { rows.push({ group: visible, index }) }
    })

    return [...rows, ...after.map(voice)]
  }, [signature, groups, voiceHistory?.records, voiceHistory?.hasOlderPhysical, isHistorical, hiddenCount])
}
