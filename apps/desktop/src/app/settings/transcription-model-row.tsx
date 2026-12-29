import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import type { NativeTranscriptionAssignment } from '@/types/hermes'

import { ListRow } from './primitives'

export type TranscriptionChoice = boolean | { provider: string; model: string }

/** Typed STT route, deliberately outside chat auxiliary assignment/reset. */
export function TranscriptionModelRow({ route, disabled, onChange }: {
  route: NativeTranscriptionAssignment | null | undefined
  disabled: boolean
  onChange: (value: TranscriptionChoice) => void
}) {
  const { locale } = useI18n()
  const zh = /^zh(?:[-_]|$)/i.test(locale)
  const title = zh ? '转写' : 'Transcription'
  const description = !route ? (zh ? '当前宿主尚未提供转写路由' : 'Transcription route not reported by this host')
    : !route.stt_enabled ? (zh ? '语音转写已关闭，请在语音设置中启用' : 'STT is disabled in Voice settings')
      : !route.enabled ? (zh ? '结束后转写已关闭' : 'Post-session transcription is off')
        : route.available ? (zh ? '结束 Live 后本地转写，不保留原始录音' : 'Local transcription after Live End; no original recording retained')
        : (zh ? '当前路由不支持本地内存转写；不会自动上传音频' : 'Current route lacks local in-memory transcription; no automatic audio upload')
  const choices = route?.local_choices ?? []
  const listed = choices.some(item => item.provider === route?.provider && item.model === route?.model)
  const hasChoices = choices.length > 0

  return (
    <ListRow
      id="aux-task-transcription"
      title={title}
      description={description}
      hint={route ? `${route.provider || '—'} · ${route.model || '—'}` : undefined}
      action={route && (
        <div className="flex items-center gap-2">
          {hasChoices && (
            <Select
              value={listed ? JSON.stringify([route.provider, route.model]) : ''}
              onValueChange={value => {
                const picked = choices.find(item => JSON.stringify([item.provider, item.model]) === value)
                if (picked?.available) { onChange({ provider: picked.provider, model: picked.model }) }
              }}
              disabled={disabled}
            >
              <SelectTrigger aria-label={zh ? '本地转写模型' : 'Local transcription model'} className="min-w-40">
                <SelectValue placeholder={zh ? '选择本地模型' : 'Select local model'} />
              </SelectTrigger>
              <SelectContent>
                {choices.map(item => (
                  <SelectItem key={JSON.stringify([item.provider, item.model])}
                    value={JSON.stringify([item.provider, item.model])} disabled={!item.available}>
                    {item.label}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
          <Switch aria-label={zh ? '结束后自动转写' : 'Transcribe after session End'}
            checked={route.enabled} disabled={disabled || !route.stt_enabled}
            onCheckedChange={onChange} size="xs" />
        </div>
      )}
    />
  )
}
