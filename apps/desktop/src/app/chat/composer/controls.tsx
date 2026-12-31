import { useStore } from '@nanostores/react'

import { ComposerActivity } from '@/components/chat/composer-activity'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip, TipKeybindLabel } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { nativeCopy, nativeLabel } from '@/i18n/native-voice'
import { triggerHaptic } from '@/lib/haptics'
import { AudioLines, Ear, EarOff, iconSize, Layers3, Loader2, Square } from '@/lib/icons'
import type { NativeView } from '@/lib/local-voice-live'
import { nativeVoiceProjection } from '@/lib/native-duplex-contract'
import { cn } from '@/lib/utils'
import type { VoiceInputMode } from '@/lib/voice-live'
import { recordAction } from '@/store/desktop-metrics'
import { $hudMode, closeHud, resetHudLayout } from '@/store/hud'
import { $savingVoiceChoice } from '@/store/voice-live'
import { $wakeWord, toggleWakeWord } from '@/store/wake-word'

import { ACTIVE_ICON_BTN, GHOST_ICON_BTN, PRIMARY_ICON_BTN } from './control-classes'
import type { ConversationStatus } from './hooks/use-voice-conversation'
import { MicrophoneButton } from './microphone-button'
import { ModelPill } from './model-pill'
import { ReasoningPill } from './reasoning-pill'
import type { ChatBarState, VoiceStatus } from './types'
import { VoiceElapsedText, VoiceLevelWaveform } from './voice-activity'
import { VoiceMenu } from './voice-menu'

// Re-exported: `context-menu.tsx` and other row neighbours have always reached
// for these here, and the row is where they read as belonging.
export { ACTIVE_ICON_BTN, GHOST_ICON_BTN, ICON_BTN, PRIMARY_ICON_BTN } from './control-classes'

interface ConversationProps {
  active: boolean
  native?: NativeView
  inputMode?: VoiceInputMode
  canStart?: boolean
  pending?: boolean
  local?: boolean
  level: number
  muted: boolean
  status: ConversationStatus
  onEnd: () => void
  onStart: () => void
  onStopTurn: () => void
  onToggleMute: () => void
}

function microphoneAction(
  conversation: ConversationProps, locale: string, useMic: boolean, voiceStatus: VoiceStatus,
  dictationEnabled: boolean, disabled: boolean, saving: boolean
) {
  const useConversation = voiceStatus === 'idle' && conversation.inputMode === 'conversation'
  const { native, pending } = conversation
  const canConverse = conversation.canStart ?? (native ? nativeVoiceProjection(native).canStart : dictationEnabled)
  const voiceEnabled = !saving && !pending && (useConversation ? canConverse : dictationEnabled)
  let unavailableReason: string | undefined

  if (useMic && useConversation && native && (disabled || !voiceEnabled)) {
    const copy = nativeCopy(locale)
    unavailableReason = saving || pending ? copy.reason.starting : disabled ? copy.startBlocked : nativeLabel(locale, native)
  }

  return { useConversation, voiceEnabled, unavailableReason }
}

export function ComposerControls({
  autoSpeak,
  busy,
  busyAction,
  canSubmit,
  cardWaiting = false,
  compactModelPill = false,
  conversation,
  disabled,
  combinedModel = false,
  hasComposerPayload,
  hideModelPill = false,
  minimal = false,
  state,
  voiceStatus,
  onDictate,
  onQueue,
  onSteer,
  onToggleAutoSpeak
}: {
  autoSpeak: boolean
  busy: boolean
  busyAction: 'interrupt' | 'steer' | 'queue' | 'stop'
  canSubmit: boolean
  /** A card parked on the session takes typed text as its answer, so queueing that text would leave the card waiting. */
  cardWaiting?: boolean
  compactModelPill?: boolean
  conversation: ConversationProps
  disabled: boolean
  combinedModel?: boolean
  hasComposerPayload: boolean
  hideModelPill?: boolean
  minimal?: boolean
  state: ChatBarState
  voiceStatus: VoiceStatus
  onDictate: () => void
  onQueue: () => void
  onSteer?: () => void
  onToggleAutoSpeak: () => void
}) {
  const { t, locale } = useI18n()
  const c = t.composer
  const hudMode = useStore($hudMode)
  const saving = useStore($savingVoiceChoice)

  if (conversation.active) {
    return <ConversationPill {...conversation} compact={minimal && Boolean(conversation.native)} disabled={disabled && !conversation.native?.active} />
  }

  // Steer is just send: a payload keeps the Send affordance mid-turn (it answers
  // a waiting card). Stop only when the composer is empty and a turn is running.
  const showStop = busy && !hasComposerPayload

  const showQueueButton = queueButtonVisible(busy, busyAction, hasComposerPayload, cardWaiting)

  // A waiting card takes the draft as its answer through Send, whatever the busy action.
  const sendLabel = composerSendLabel(busy && !cardWaiting, busyAction, c)

  // Ending Live does not cancel an admitted Chat task. Restore the microphone
  // at its usual position and leave the independent Chat Stop beside it.
  const restart = showStop && conversation.native?.afterEnd && conversation.inputMode === 'conversation'
    && voiceStatus === 'idle'
  const useMic = voiceStatus !== 'idle' || (!busy && !hasComposerPayload) || Boolean(restart)

  const { useConversation, voiceEnabled, unavailableReason } = microphoneAction(
    conversation, locale, useMic, voiceStatus, state.voice.enabled, disabled, saving
  )

  const voiceControls = (
    <VoiceMenu
      autoSpeak={autoSpeak}
      disabled={disabled}
      local={conversation.local}
      native={conversation.native}
      onToggleAutoSpeak={onToggleAutoSpeak}
      state={state}
      voiceStatus={voiceStatus}
    />
  )

  return (
    <div className="flex min-w-0 shrink items-center gap-(--composer-control-gap)">
      {minimal ? voiceControls : (
        <>
          {hideModelPill ? null : (
            <>
              <ModelPill compact={compactModelPill} disabled={disabled} includeReasoning={combinedModel} model={state.model} />
              {compactModelPill || combinedModel ? null : <ReasoningPill disabled={disabled} model={state.model} />}
            </>
          )}
          {voiceControls}
        </>
      )}
      {renderSteerButton(busy, busyAction, onSteer, disabled, c.steer)}
      {showQueueButton ? (
        <Tip label={<TipKeybindLabel actionId="composer.queue" text={c.queueMessage} />} placement="control">
          <Button
            aria-label={c.queueMessage}
            className={GHOST_ICON_BTN}
            disabled={disabled}
            onClick={onQueue}
            size="icon"
            type="button"
            variant="ghost"
          >
            <Layers3 className={iconSize.sm} />
          </Button>
        </Tip>
      ) : null}
      <ComposerPrimaryAction
        canSubmit={canSubmit}
        conversation={useConversation}
        disabled={disabled}
        onVoice={useConversation ? conversation.onStart : onDictate}
        sendLabel={sendLabel}
        separateStop={restart}
        showStop={showStop}
        unavailableReason={unavailableReason}
        useMic={useMic}
        voiceEnabled={voiceEnabled}
        voiceStatus={voiceStatus}
      />
      {/* The way out of HUD mode, riding the controls row rather than floating
          above the bar. The old chip lived in a 26px transparent strip reserved
          over the composer (--hud-chip-strip), which under glass is bare
          untinted material with a hidden button in it — a band of chrome above
          the surface, paid for in every state, for a control that is invisible
          until hovered. Here it costs no reserved space and sits with the other
          things you can press. */}
      {hudMode ? <HudWindowButtons /> : null}
    </div>
  )
}

// Queue is the secondary mid-turn action: never while the primary button already queues or stops, and
// never while a card waits (its Send answers the card).
function queueButtonVisible(
  busy: boolean,
  busyAction: 'interrupt' | 'steer' | 'queue' | 'stop',
  hasPayload: boolean,
  cardWaiting: boolean
): boolean {
  return busy && busyAction !== 'stop' && busyAction !== 'queue' && hasPayload && !cardWaiting
}

function composerSendLabel(
  busy: boolean,
  busyAction: 'interrupt' | 'steer' | 'queue' | 'stop',
  c: { redirect: string; queueMessage: string; send: string; steer: string; stop: string }
): string {
  return busy ? { interrupt: c.redirect, queue: c.queueMessage, steer: c.steer, stop: c.stop }[busyAction] : c.send
}

function renderSteerButton(
  busy: boolean,
  busyAction: 'interrupt' | 'steer' | 'queue' | 'stop',
  onSteer: (() => void) | undefined,
  disabled: boolean,
  label: string
) {
  return busy && busyAction !== 'steer' && onSteer ? (
    <Tip label={label}>
      <Button
        aria-label={label}
        className={GHOST_ICON_BTN}
        disabled={disabled}
        onClick={onSteer}
        size="icon"
        type="button"
        variant="ghost"
      >
        <Codicon name="debug-step-over" size="0.875rem" />
      </Button>
    </Tip>
  ) : null
}

function HudWindowButtons() {
  const { t } = useI18n()

  return (
    <>
      <Tip label={t.titlebar.resetHudLayout} placement="toolbar">
        <Button
          aria-label={t.titlebar.resetHudLayout}
          className={cn(GHOST_ICON_BTN, 'p-0')}
          onClick={resetHudLayout}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Codicon name="discard" size="0.875rem" />
        </Button>
      </Tip>
      <Tip label={t.titlebar.exitHud} placement="toolbar">
        <Button
          aria-label={t.titlebar.exitHud}
          className={cn(GHOST_ICON_BTN, 'p-0')}
          onClick={closeHud}
          size="icon"
          type="button"
          variant="ghost"
        >
          <Codicon name="screen-normal" size="0.875rem" />
        </Button>
      </Tip>
    </>
  )
}

function conversationLabel(
  status: ConversationStatus, muted: boolean, native: NativeView | undefined,
  c: ReturnType<typeof useI18n>['t']['composer'], copy: ReturnType<typeof nativeCopy>
) {
  if (native && !native.capturing) {
    return native.reason === 'starting' ? (native.preparation ? copy.preparing[native.preparation] : copy.reason.starting) : copy.opening
  }

  if (status === 'speaking' || status === 'transcribing' || status === 'thinking') { return c[status] }

  return muted ? c.muted : c.listening
}

function ConversationPill({
  compact,
  disabled,
  level,
  muted,
  native,
  onEnd,
  onStopTurn,
  onToggleMute,
  status
}: ConversationProps & { compact?: boolean; disabled: boolean }) {
  const { t, locale } = useI18n()
  const c = t.composer
  const copy = nativeCopy(locale)
  const speaking = status === 'speaking'
  const listening = status === 'listening' && !muted

  const label = conversationLabel(status, muted, native, c, copy)

  const statusLabel = (
    <span className={compact ? 'sr-only' : cn(native && 'min-w-0', 'max-w-32 truncate text-xs text-muted-foreground')} role="status" title={label}>
      {label}
    </span>
  )

  const muteControl = (
    <Tip label={muted ? c.unmuteMic : c.muteMic} placement="control">
      <Button
        aria-label={muted ? c.unmuteMic : c.muteMic}
        aria-pressed={muted}
        className={cn(GHOST_ICON_BTN, 'p-0', muted && 'bg-muted text-muted-foreground')}
        disabled={disabled || Boolean(native && !native.capturing)}
        onClick={() => {
          triggerHaptic('selection')
          onToggleMute()
        }}
        size="icon"
        type="button"
        variant="ghost"
      >
        {native ? (
          <AudioLines className={iconSize.sm} data-slot="voice-settings-waveform" />
        ) : (
          <Codicon name={muted ? 'mic-off' : 'mic'} size="1rem" />
        )}
      </Button>
    </Tip>
  )

  if (native) {
    // A native voice Stop ends the scoped session, including the current reply.
    // Socket teardown owns discard/release; an extra abort would resume listening.
    return (
      <div className="ml-auto flex min-w-0 shrink items-center gap-(--composer-control-gap)">
        <ComposerActivity
          backdrop={native.capturing && !muted ? <NativeMeter meter={native.meter} /> : undefined}
          label={label}
          preparing={!native.capturing}
          thinking={native.capturing && status === 'thinking'}
          timer={native.capturing ? <NativeMeter meter={native.meter} timer /> : undefined}
          voice
        />
        {native.capturing ? muteControl : <span aria-hidden className="size-(--composer-control-size) shrink-0" />}
        <ComposerPrimaryAction
          canSubmit
          disabled={disabled}
          onSend={() => {
            triggerHaptic('close')
            onEnd()
          }}
          sendLabel={c.stop}
          showStop
          stopTooltip={c.endConversation}
          useMic={false}
          voiceEnabled={false}
          voiceStatus="idle"
        />
      </div>
    )
  }

  return (
    <div className="ml-auto flex shrink-0 items-center gap-(--composer-control-gap)">
      {/* Chained voice still has separate stop-listening/send and End semantics. */}
      {!compact && <WakeWordButton disabled={disabled} pausedForVoice />}
      {muteControl}
      {listening && (
        <Button
          aria-label={c.stopListening}
          className="h-(--composer-control-size) shrink-0 gap-1.5 rounded-full px-2.5 text-xs text-muted-foreground hover:bg-accent hover:text-foreground"
          disabled={disabled}
          onClick={() => {
            triggerHaptic('submit')
            onStopTurn()
          }}
          type="button"
          variant="ghost"
        >
          <Square className={cn('fill-current', iconSize.xs)} />
          {!compact && <span>{c.stopShort}</span>}
        </Button>
      )}
      <Button
        aria-label={c.endConversation}
        className="h-(--composer-control-size) gap-1.5 rounded-full bg-(--dt-primary-solid) px-3 text-xs font-medium text-(--dt-primary-solid-foreground) hover:bg-(--dt-primary-solid)/90"
        disabled={disabled}
        onClick={() => {
          triggerHaptic('close')
          onEnd()
        }}
        type="button"
      >
        <ConversationIndicator level={level} listening={listening} speaking={speaking} />
        <span>{c.endShort}</span>
      </Button>
      {statusLabel}
    </div>
  )
}

function NativeMeter({ meter, timer }: { meter: NativeView['meter']; timer?: boolean }) {
  const { elapsedSeconds, level } = useStore(meter)

  return timer ? <VoiceElapsedText seconds={elapsedSeconds} /> : <VoiceLevelWaveform backdrop level={level} />
}

function ConversationIndicator({
  level,
  listening,
  speaking
}: {
  level: number
  listening: boolean
  speaking: boolean
}) {
  if (speaking) {
    return <Loader2 className={cn('animate-spin', iconSize.xs)} />
  }

  const bars = [0.55, 0.85, 1, 0.85, 0.55]
  const normalized = Math.max(0, Math.min(level, 1))

  return (
    <span aria-hidden="true" className="flex h-3 items-center gap-0.5">
      {bars.map((weight, index) => {
        const height = listening ? 0.3 + Math.min(0.7, normalized * weight) : 0.3

        return <span className="w-0.5 rounded-full bg-current" key={index} style={{ height: `${height * 100}%` }} />
      })}
    </span>
  )
}

// "Hey Hermes" wake-word toggle. ALWAYS rendered — the ear never hides. A
// user must always be able to click it to turn passive listening on; if the
// backend can't start (missing STT/TTS, deps still installing, no mic
// permission, etc.) the click surfaces the reason in the tooltip and the
// toggle stays off. States: listening (accent-highlighted), off (muted
// ear-off), and paused-for-voice (disabled while a voice conversation holds
// the mic — the one time wake genuinely must not listen). Backend refusals
// ({started:false, reason}) keep the toggle off and put the reason/hint in
// the tooltip.
function WakeWordButton({ disabled, pausedForVoice = false }: { disabled: boolean; pausedForVoice?: boolean }) {
  const { t } = useI18n()
  const c = t.composer
  const wake = useStore($wakeWord)

  const phrase = wake.phrase || 'hey hermes'

  const label = pausedForVoice
    ? c.wakeWordPausedVoice(phrase)
    : wake.listening
      ? c.wakeWordListening(phrase)
      : c.wakeWordOff(phrase)

  const tooltip = !pausedForVoice && wake.notice ? `${label} — ${wake.notice}` : label

  return (
    <Tip label={tooltip} placement="control">
      <Button
        aria-label={label}
        aria-pressed={wake.listening && !pausedForVoice}
        className={cn(GHOST_ICON_BTN, 'p-0', wake.listening && !pausedForVoice && ACTIVE_ICON_BTN)}
        disabled={disabled || pausedForVoice || wake.pending}
        onClick={() => {
          triggerHaptic(wake.listening ? 'close' : 'open')
          void toggleWakeWord()
        }}
        size="icon"
        type="button"
        variant="ghost"
      >
        {wake.listening && !pausedForVoice ? <Ear className={iconSize.sm} /> : <EarOff className={iconSize.sm} />}
      </Button>
    </Tip>
  )
}

export function ComposerPrimaryAction({
  canSubmit, conversation = false, disabled, onVoice, onSend, sendLabel, separateStop, showStop = false,
  stopTooltip, useMic, voiceEnabled, voiceStatus, unavailableReason
}: {
  canSubmit: boolean
  disabled: boolean
  conversation?: boolean
  onVoice?: () => void
  onSend?: () => void
  sendLabel: string
  separateStop?: boolean
  showStop?: boolean
  stopTooltip?: string
  useMic: boolean
  voiceEnabled: boolean
  voiceStatus: VoiceStatus
  unavailableReason?: string
}) {
  const { t } = useI18n()
  const c = t.composer

  const chatAction = (
    <Tip
      label={
        showStop ? (
          stopTooltip ?? <TipKeybindLabel actionId="composer.send" text={c.stop} />
        ) : (
          <TipKeybindLabel actionId="composer.send" text={sendLabel} />
        )
      }
      placement="control"
    >
      <Button
        aria-label={showStop ? c.stop : sendLabel}
        className={separateStop ? GHOST_ICON_BTN : PRIMARY_ICON_BTN}
        data-shape="round"
        data-tour="chat-composer-send"
        disabled={disabled || !canSubmit}
        onClick={onSend ?? (() => recordAction(showStop ? 'composer.cancel' : 'composer.send', 'click'))}
        type={onSend ? 'button' : 'submit'}
      >
        {showStop ? (
          <span className="block size-2.5 rounded-[0.1875rem] bg-current" />
        ) : (
          <Codicon name="arrow-up" size="0.875rem" />
        )}
      </Button>
    </Tip>
  )

  return (
    <>
      {separateStop && chatAction}
      <span className="contents" data-slot="composer-primary-action">
        {useMic ? (
          <MicrophoneButton
            conversation={conversation}
            disabled={disabled || !voiceEnabled || !onVoice}
            onPress={onVoice}
            unavailableReason={unavailableReason}
            voiceStatus={voiceStatus}
          />
        ) : chatAction}
      </span>
    </>
  )
}
