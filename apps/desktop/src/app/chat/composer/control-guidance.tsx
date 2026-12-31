import './control-help.css'

import { useLayoutEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { discoverControls, type Observation, resolveControl } from '@/contrib/semantic-controls'
import { useI18n } from '@/i18n'
import { type Actor, type Mode, presentStep, type StepEvent, type StepHost } from '@/lib/presentation-step'

function copy(zh: boolean) {
  return zh ? {
    empty: '当前没有可以引导的控件。', about: '了解控件', back: '返回', learn: '了解当前界面', choose: '选择控件', show: '演示给我看', guide: '引导我操作', with: '一起操作',
    tutor: '助手演示', user: '我来操作', stop: '停止演示', dismiss: '关闭提示', next: '这一步由谁操作？',
    acting: '助手正在演示', wait: '请操作高亮的控件', pending: '正在核对界面', pause: '已暂停。请重新提问。',
    observed: '界面已更新。现在由你操作。', revealed: '已显示下一步。现在由你操作。', unknown: '无法确认操作结果。请先核对当前状态。'
  } : {
    empty: 'No controls are available for guidance here.', about: 'Learn about', back: 'Back', learn: 'Learn this screen', choose: 'Choose a control', show: 'Show me', guide: 'Guide me', with: 'Do it with me',
    tutor: 'Let the assistant show me', user: 'I’ll do it', stop: 'Stop guidance', dismiss: 'Dismiss', next: 'Who takes this step?',
    acting: 'Assistant demonstrating', wait: 'Your turn. Use the highlighted control.', pending: 'Checking the result…',
    pause: 'Paused. Ask again when ready.', observed: 'The view changed. Your turn.', revealed: 'The next step is visible. Your turn.',
    unknown: 'Outcome unknown. Check the current state before continuing.'
  }
}

interface Props {
  host?: StepHost
  interrupt?(): void
  suggest(controls: Observation[]): Observation | undefined
}

/** Until a released turn binds a host, this is only an on-demand explanation.
 * Re-mount per turn. Neither discovery nor choosing a name claims consent. */
export function ControlGuidance({ host, interrupt, suggest }: Props) {
  const { locale } = useI18n()
  const words = copy(locale.startsWith('zh'))
  const [options, setOptions] = useState<Observation[]>()
  const [selected, setSelected] = useState<Observation>()
  const [together, setTogether] = useState(false)
  const [dismissed, setDismissed] = useState(false)
  const [step, setStep] = useState<StepEvent>()
  const running = useRef<() => void>(undefined)
  const root = useRef<HTMLDivElement>(null)

  function dismiss() {
    running.current?.()
    setSelected(undefined)
    setOptions(undefined)
    setTogether(false)
    setDismissed(true)
  }

  useLayoutEffect(() => {
    const pause = () => dismiss()
    window.addEventListener('blur', pause)
    document.addEventListener('visibilitychange', pause)

    return () => {
      window.removeEventListener('blur', pause)
      document.removeEventListener('visibilitychange', pause)
      running.current?.()
    }
  }, [])

  useLayoutEffect(() => {
    if (dismissed || selected || options || step || !host?.current()) { return }

    const suggestAfterCommit = () => {
      if (host.current() && document.hasFocus()) { setSelected(suggest(discoverControls())) }
    }

    const frame = requestAnimationFrame(suggestAfterCommit)

    return () => cancelAnimationFrame(frame)
  }, [dismissed, host, options, selected, step, suggest])

  useLayoutEffect(() => {
    if (step || (!selected && !options)) { return }

    // Retire visible explanations independently of the mandatory synchronous
    // re-check at consent. A changed route, permission or mount needs new input.
    const check = () => {
      if (running.current) { return }

      if ((host && !host.current()) || (selected && !resolveControl(selected)) ||
        options?.some(item => !resolveControl(item))) { dismiss() }
    }

    const outside = (e: Event) => {
      if (!running.current && root.current && !e.composedPath().includes(root.current)) { dismiss() }
    }

    const timer = setInterval(check, 250)
    document.addEventListener('pointerdown', outside, true)

    return () => {
      clearInterval(timer)
      document.removeEventListener('pointerdown', outside, true)
    }
  }, [host, options, selected, step])

  function choose(mode: Mode, actor: Actor, trusted: boolean) {
    if (!host || !selected || running.current || !trusted) { return }

    if (!host.current() || !resolveControl(selected)) { return dismiss() }

    running.current = presentStep(selected, mode, actor, trusted, {
      ...host,
      report(event, review) {
        setStep(event)
        host.report(event, review)

        if (event.event === 'CANCELLED_BEFORE_DISPATCH' || event.event === 'EFFECT_UNKNOWN') { interrupt?.() }
      }
    })
  }

  function list() {
    setOptions(discoverControls())
    setTogether(false)
    setSelected(undefined)
  }

  if (dismissed && step) { return null }

  const acting = step?.event === 'HIGHLIGHT' || step?.event === 'DISPATCH'

  const observed = step?.target === step?.actual ? words.observed : words.revealed

  const status = step?.event === 'DISPATCH' ? words.pending
    : step?.event === 'HIGHLIGHT' ? step.actor === 'user' ? words.wait : words.acting
      : step?.event === 'APPLIED_OBSERVED' ? observed : step?.event === 'EFFECT_UNKNOWN' ? words.unknown : words.pause

  const button = { type: 'button', size: 'sm', variant: 'ghost' } as const

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1 text-xs" data-slot="control-help" ref={root}>
      {step ? (
        <span className="min-w-0 grow px-1" role="status">
          <strong>{words[step.mode]}</strong> · {status}
        </span>
      ) : !selected ? (
        options ? (
          <>
            <span className="text-muted-foreground">{options.length ? words.choose : words.empty}</span>
            {options.map(item => (
              <Button {...button} aria-label={words.about + ' ' + item.name} key={item.ref} onClick={() => {
                if (!resolveControl(item)) { return dismiss() }
                setSelected(item)
                setOptions(undefined)
                setDismissed(false)
              }}>{item.name}</Button>
            ))}
          </>
        ) : <Button {...button} onClick={list}>{words.learn}</Button>
      ) : <>
        <div className="min-w-0 grow basis-full break-words px-1" role="status">
          <strong>{selected.name}</strong> · {selected.help}
        </div>
        {host && (together ? <>
          <span>{words.next}</span>
          <Button {...button} onClick={e => choose('with', 'user', e.nativeEvent.isTrusted)}>{words.user}</Button>
          <Button {...button} onClick={e => choose('with', 'tutor', e.nativeEvent.isTrusted)}>{words.tutor}</Button>
          <Button {...button} onClick={() => setTogether(false)}>{words.back}</Button>
        </> : <>
          <Button {...button} onClick={e => choose('show', 'tutor', e.nativeEvent.isTrusted)} variant="outline">{words.show}</Button>
          <Button {...button} onClick={e => choose('guide', 'user', e.nativeEvent.isTrusted)}>{words.guide}</Button>
          <Button {...button} onClick={() => setTogether(true)}>{words.with}</Button>
        </>)}
        <Button {...button} onClick={list}>{words.choose}</Button>
      </>}
      {(selected || options || step) && (
        <Button {...button} onClick={dismiss}>{acting ? words.stop : words.dismiss}</Button>
      )}
    </div>
  )
}
