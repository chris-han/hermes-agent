import { useRef, useState } from 'react'

import { Button } from '@/components/ui/button'

type Offer = { id: string; ready: boolean }
const demoId = (id: unknown): id is string => typeof id === 'string' && /^demo-[a-f0-9]{32}$/.test(id)

const record = (value: unknown) => value && typeof value === 'object' && !Array.isArray(value)
  ? value as Record<string, unknown> : null

function readyChat(rows: unknown[], id: string) {
  const matches = rows.filter(row => record(row)?.id === id)
  const item = record(matches[0])
  const input = record(item?.input)

  if (matches.length !== 1 || item?.kind !== 'managed' || item.status !== 'ready' ||
      item.checkpoint_version !== 0 || 'execution' in item || 'schedule' in item || 'result' in item ||
      input?.kind !== 'operations_chat_delegation.v1' || typeof input.origin_session_ref !== 'string') {return null}

  return input.origin_session_ref
}

/** Display only the offer returned by the signed Work collection. No URL or profile mode flag. */
export function readDemoOffer(payload: unknown, origin: string): Offer | null {
  const page = record(payload)
  const offer = record(page?.operations_demo)

  if (!offer || offer.schema_version !== 'operations_demo.v1' || !demoId(offer.success_id) ||
      !demoId(offer.unknown_id) || offer.success_id === offer.unknown_id ||
      typeof offer.ready !== 'boolean' || !Array.isArray(page?.items) ||
      !/^http:\/\/127\.0\.0\.1:\d+\/?$/.test(origin)) {return null}

  const chat = readyChat(page.items, offer.success_id)

  return { id: offer.success_id, ready: offer.ready && Boolean(chat) && chat === readyChat(page.items, offer.unknown_id) }
}

export function OperationsDemoControl({ offer, run, refresh, zh }: {
  offer: Offer; run: (id: string) => Promise<void>; refresh: () => void; zh: boolean
}) {
  const attempted = useRef(false)
  const [status, setStatus] = useState<'idle' | 'pending' | 'submitted' | 'unconfirmed'>('idle')
  const available = offer.ready && status === 'idle'

  async function start() {
    if (!available || attempted.current) {return}

    attempted.current = true
    setStatus('pending')

    try {
      await run(offer.id)
      setStatus('submitted')
    } catch {
      setStatus('unconfirmed')
    } finally {
      refresh()
    }
  }

  const summary = status === 'unconfirmed'
    ? (zh ? '结果未确认，请核对执行历史。' : 'Outcome unconfirmed. Check execution history.')
    : status === 'pending' ? (zh ? '正在提交…' : 'Submitting…') : ''

  return <div className="flex min-w-0 shrink-0 flex-wrap items-center justify-between gap-2 px-3 py-1.5 text-xs" data-operations-demo="">
    <span className="min-w-0 text-foreground" role="status">
      {zh ? '演示模式 · 模拟执行' : 'Demo mode · Simulated execution'} {summary}
    </span>
    <Button aria-disabled={!available} className="focus-visible:underline focus-visible:decoration-current aria-disabled:cursor-default aria-disabled:opacity-60"
      onClick={() => void start()} size="sm" type="button" variant={available ? 'default' : 'secondary'}>
      {zh ? '运行演示' : 'Run demo'}
    </Button>
  </div>
}
