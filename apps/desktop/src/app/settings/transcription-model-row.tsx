import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import type { NativeTranscriptionAssignment } from '@/types/hermes'

import { ListRow } from './primitives'

export type TranscriptionChoice = boolean | { provider: string; model: string }

/** The local post-session route is independent of the dictation provider. */
export function transcriptionPatch(value: TranscriptionChoice) {
  return typeof value === 'boolean' ? { stt: { post_session: value } } : { stt: { post_model: value.model } }
}

function transcriptionDescription(route: NativeTranscriptionAssignment | null | undefined, zh: boolean) {
  return !route ? (zh ? '当前宿主尚未提供转写路由' : 'Transcription route not reported by this host')
    : !route.stt_enabled ? (zh ? '语音转写已关闭，请在语音设置中启用' : 'STT is disabled in Voice settings')
      : !route.enabled ? (zh ? '结束后转写已关闭' : 'Post-session transcription is off')
        : route.available ? (zh ? '结束 Live 后在本机后台转写。原始录音不会保存。' : 'After you end Live, audio is transcribed locally in the background. Original audio is never saved.')
        : (zh ? '当前模型无法在本机转写。不会上传音频。' : 'Local transcription is unavailable for this model. Audio stays on this device.')
}

/** Typed STT route, deliberately outside chat auxiliary assignment/reset. */
export function TranscriptionModelRow({ route, disabled, onChange, live = false }: {
  route: NativeTranscriptionAssignment | null | undefined
  disabled: boolean
  live?: boolean
  onChange: (value: TranscriptionChoice) => void
}) {
  const { locale } = useI18n()
  const zh = /^zh(?:[-_]|$)/i.test(locale)
  const title = live ? (zh ? '后台转写模型' : 'Background transcription model') : (zh ? '转写' : 'Transcription')
  const description = transcriptionDescription(route, zh)
  const choices = route?.local_choices ?? []
  const listed = choices.some(item => item.provider === route?.provider && item.model === route?.model)
  const hasChoices = choices.length > 0

  return (
    <ListRow
      action={route && (
        <div className="flex min-w-0 max-w-full flex-wrap items-center gap-2">
          {hasChoices && (
            <Select
              disabled={disabled}
              onValueChange={value => {
                const picked = choices.find(item => JSON.stringify([item.provider, item.model]) === value)

                if (picked?.available) { onChange({ provider: picked.provider, model: picked.model }) }
              }}
              value={listed ? JSON.stringify([route.provider, route.model]) : ''}
            >
              <SelectTrigger aria-label={live ? title : (zh ? '本地转写模型' : 'Local transcription model')}
                className="max-w-full min-w-0 [&_[data-slot=select-value]]:truncate">
                <SelectValue placeholder={zh ? '选择本地模型' : 'Select local model'} />
              </SelectTrigger>
              <SelectContent>
                {choices.map(item => (
                  <SelectItem disabled={!item.available}
                    key={JSON.stringify([item.provider, item.model])} value={JSON.stringify([item.provider, item.model])}>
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
      description={description}
      hint={route ? `${route.provider || '—'} · ${route.model || '—'}` : undefined}
      id={live ? 'setting-field-stt.post_model' : 'aux-task-transcription'}
      title={title}
    />
  )
}
