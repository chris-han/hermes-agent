import { type ReactElement, useEffect, useId, useRef } from 'react'

import { AdaptiveComposer, COMPOSER_INPUT, COMPOSER_ROOT_RADIUS, COMPOSER_SURFACE_BODY, ComposerSurface } from '@/app/chat/composer/composer-surface'
import { ComposerPrimaryAction } from '@/app/chat/composer/controls'
import { Button } from '@/components/ui/button'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { useI18n } from '@/i18n'
import { AudioLines, Plus } from '@/lib/icons'
import { cn } from '@/lib/utils'

export type OperationsPreviewChatComposerProps = {
  disabled?: boolean
  value: string
  onChange: (value: string) => void
  onSend: (value: string) => void
  inputLabel: string
  zh: boolean
  voiceLabel: string
  voiceUnavailable: string
}

function CapabilityMenu({ label, notice, trigger }: { label: string; notice: string; trigger: ReactElement }) {
  const description = useId()

  return <Popover>
    <PopoverTrigger asChild>{trigger}</PopoverTrigger>
    <PopoverContent align="end" aria-describedby={description} aria-label={label} className="max-w-60" variant="menu">
      <p className="px-2 py-1 text-xs font-medium">{label}</p>
      <p className="px-2 py-1 text-xs text-muted-foreground" id={description}>{notice}</p>
    </PopoverContent>
  </Popover>
}

// The task Chat port currently accepts text for the selected session.
export function OperationsPreviewChatComposer({
  disabled, inputLabel, onChange, onSend, value, voiceLabel, voiceUnavailable, zh
}: OperationsPreviewChatComposerProps) {
  const input = useRef<HTMLTextAreaElement>(null)
  const hintId = useId()
  const { t } = useI18n()
  const hasText = value.trim().length > 0
  const attachmentLabel = zh ? '添加附件' : 'Add attachment'
  const modelLabel = zh ? '模型与思考' : 'Model & thinking'

  function submit(message: string) {
    const text = message.trim()

    if (text && !disabled) {onSend(text)}
  }

  useEffect(() => {
    input.current?.focus({ preventScroll: true })
  }, [])

  return (
    <div
      className="sidebar-chat-dock min-w-0 shrink-0"
      data-slot="operations-task-composer"
    >
      <ComposerSurface className={cn(COMPOSER_ROOT_RADIUS, 'sidebar-chat-composer')}>
        <div className={cn(COMPOSER_SURFACE_BODY, 'min-w-0')}>
          <AdaptiveComposer
            controls={(
              <>
                <div className="min-w-0" data-slot="chat-composer-model-selector">
                  <CapabilityMenu label={modelLabel} notice={zh ? '模型与思考设置由原始聊天管理。' : 'Model and thinking settings are managed in the original Chat.'} trigger={(
                    <Button aria-label={modelLabel} className="asimov-native-select min-w-0 shrink text-xs font-normal" size="xs" type="button" variant="ghost">
                      <span className="truncate">{zh ? '模型' : 'Model'}</span>
                    </Button>
                  )} />
                </div>
                <div className="flex shrink-0 items-center" data-slot="chat-composer-primary-actions">
                  <CapabilityMenu label={voiceLabel} notice={voiceUnavailable} trigger={(
                    <Button aria-label={voiceLabel} size="icon-sm" type="button" variant="ghost"><AudioLines aria-hidden className="size-[17px]" data-slot="voice-settings-waveform" /></Button>
                  )} />
                  <ComposerPrimaryAction
                    canSubmit={hasText}
                    disabled={Boolean(disabled)}
                    onSend={() => submit(input.current?.value ?? value)}
                    sendLabel={zh ? '发送消息' : 'Send message'}
                    useMic={!hasText}
                    voiceEnabled={false}
                    voiceStatus="idle"
                  />
                </div>
              </>
            )}
            hasText={hasText}
            hintId={hintId}
            input={(
              <textarea
                aria-describedby={hintId}
                aria-keyshortcuts="Enter Shift+Enter"
                aria-label={inputLabel}
                className={cn(COMPOSER_INPUT, 'block w-full resize-none [field-sizing:content]')}
                disabled={disabled}
                enterKeyHint="send"
                onChange={event => onChange(event.currentTarget.value)}
                onKeyDown={event => {
                  if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing || event.keyCode === 229) {return}

                  event.preventDefault()

                  if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) {return}

                  // Match main Chat's live-editor read; do not submit a draft
                  // one render behind a newly committed composition.
                  submit(event.currentTarget.value)
                }}
                placeholder={t.composer.hotkeyDescs['composer.newlineHint']}
                ref={input}
                rows={1}
                value={value}
              />
            )}
            leading={(
              <CapabilityMenu label={attachmentLabel} notice={zh ? '请在原始聊天中添加附件。' : 'Add attachments in the original Chat.'} trigger={(
                <Button aria-label={attachmentLabel} size="icon-xs" type="button" variant="ghost"><Plus aria-hidden className="size-[15px]" /></Button>
              )} />
            )}
            voice={{ status: 'idle', level: 0, elapsedSeconds: 0 }}
          />
        </div>
      </ComposerSurface>
    </div>
  )
}
