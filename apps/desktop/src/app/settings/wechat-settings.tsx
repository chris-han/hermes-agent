import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Field } from '@/components/ui/field'
import { Input } from '@/components/ui/input'
import { publishingSetupCopy } from '@/i18n/semantier-publishing-setup'

import { ListRow, Pill } from './primitives'

// Local component boundary only. Never source this from a URL, plugin, Chat,
// generic gateway or renderer-provided identity. Production leaves open absent.
interface LocalEdit {
  readonly target: string
  readonly status: 'set' | 'unset' | 'invalid'
  readonly signal: AbortSignal
  cancel(): void
  save(id: string, secret: string): Promise<'set' | 'invalid' | 'unavailable'>
}

export function WechatSettings({ locale, open }: { locale: string; open?: () => Promise<LocalEdit> }) {
  const copy = publishingSetupCopy(locale)
  const [status, setStatus] = useState('')
  const [editing, setEditing] = useState(false)
  const [busy, setBusy] = useState(false)
  const current = useRef<LocalEdit | null>(null)
  const generation = useRef(0)
  const pending = useRef(false)
  const id = useRef<HTMLInputElement>(null)
  const secret = useRef<HTMLInputElement>(null)

  function wipe() {
    if (id.current) {
      id.current.value = ''
    }

    if (secret.current) {
      secret.current.value = ''
    }
  }

  useEffect(
    () => () => {
      generation.current++
      wipe()
      const prior = current.current
      current.current = null
      prior?.cancel()
    },
    []
  )

  function close() {
    generation.current++
    const prior = current.current
    current.current = null
    wipe()
    setEditing(false)
    setBusy(false)
    prior?.cancel()
  }

  async function begin() {
    if (!open || current.current || pending.current) {
      return
    }

    pending.current = true
    setBusy(true)
    setStatus('')
    const ticket = ++generation.current

    try {
      const edit = await open()

      if (ticket !== generation.current || edit.signal.aborted || !edit.target.trim()) {
        edit.cancel()

        if (ticket === generation.current) {
          setStatus(copy.status)
        }

        return
      }

      setStatus(edit.status === 'set' ? copy.stored : edit.status === 'unset' ? copy.empty : copy.invalid)
      current.current = edit
      edit.signal.addEventListener(
        'abort',
        () => {
          if (current.current === edit) {
            close()
            setStatus(pending.current ? copy.unknown : copy.status)
          }
        },
        { once: true }
      )
      setEditing(true)
    } catch {
      if (ticket === generation.current) {
        setStatus(copy.status)
      }
    } finally {
      pending.current = false

      if (ticket === generation.current) {
        setBusy(false)
      }
    }
  }

  async function submit() {
    const edit = current.current

    if (!edit || pending.current || !id.current || !secret.current) {
      return
    }

    if (edit.signal.aborted) {
      close()

      return
    }

    const ticket = generation.current
    pending.current = true
    setBusy(true)
    setEditing(false)
    let outcome = copy.unknown

    try {
      const result = edit.save(id.current.value, secret.current.value)
      wipe()
      const state = await result

      if (!edit.signal.aborted) {
        outcome = state === 'set' ? copy.saved : state === 'invalid' ? copy.invalid : copy.unknown
      }
    } catch {
      // Never surface exception text or retry an uncertain write.
    } finally {
      wipe()
      pending.current = false

      if (ticket === generation.current) {
        current.current = null
        setBusy(false)
        setStatus(outcome)
      }
    }
  }

  return (
    <section aria-label={copy.title}>
      <ListRow
        action={
          open ? (
            !editing && (
              <Button disabled={busy} onClick={() => void begin()} size="sm" type="button" variant="outline">
                {copy.configure}
              </Button>
            )
          ) : (
            <Pill tone="muted">{copy.status}</Pill>
          )
        }
        description={open ? copy.manual : copy.help}
        title={copy.title}
        wide
      />
      {status && <p role="status">{status}</p>}
      {open && editing && current.current && (
        <div className="grid gap-3">
          <p className="break-words">{current.current.target}</p>
          <Field htmlFor="wechat-local-id" label="AppID">
            <Input autoComplete="off" id="wechat-local-id" ref={id} type="password" />
          </Field>
          <Field htmlFor="wechat-local-key" label="AppSecret">
            <Input autoComplete="off" id="wechat-local-key" ref={secret} type="password" />
          </Field>
          <div className="flex flex-wrap gap-2">
            <Button onClick={close} type="button" variant="ghost">
              {copy.cancel}
            </Button>
            <Button onClick={() => void submit()} type="button">
              {copy.save}
            </Button>
          </div>
        </div>
      )}
    </section>
  )
}
