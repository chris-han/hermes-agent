import type { GatewayEvent } from '@hermes/shared'
import { act, cleanup } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { recordCanonicalOwner } from '@/api/canonical-protocol'
import { createGatewayEventDedupe } from '@/app/gateway/gateway-event-dedupe'
import { sessionTitle } from '@/lib/chat-runtime'
import { setPrimaryGatewayConnectionId } from '@/store/gateway'
import { $sessions, applySessionTitle } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { renderMessageStream } from './test-harness'

const origin = 'live-root'
const label = 'Live · 2026-12-30 17:27 UTC'

function namedOnEnd(): GatewayEvent<'session.title'> {
  const event: GatewayEvent<'session.title'> = {
    type: 'session.title', session_id: origin, profile: 'work', replay_epoch: 'work-session', seq: 3,
    payload: { session_id: origin, title: label }
  }

  recordCanonicalOwner(event, 'work')

  return event
}

afterEach(() => {
  cleanup()
  setPrimaryGatewayConnectionId(null)
  $sessions.set([])
})

describe('Live-only session title projection', () => {
  it('uses the stored lineage title for the header and sidebar, preserving later manual edits', () => {
    const opened = makeSessionInfo({ id: 'newer-session', title: 'Reading' })
    const live = makeSessionInfo({ id: 'live-tip', _lineage_root_id: origin, profile: 'work' })
    $sessions.set([opened, live])
    const stream = renderMessageStream(opened.id)
    const dedupe = createGatewayEventDedupe()

    const deliver = (event: GatewayEvent) => {
      if (dedupe.admit(event)) { stream.handleEvent(event) }
    }

    act(() => deliver(namedOnEnd()))
    expect($sessions.get()[0]).toBe(opened)
    expect($sessions.get()[1].title).toBe(label)
    expect(sessionTitle($sessions.get()[1])).toBe(label)
    const renamed = 'Reading practice'

    act(() => applySessionTitle(origin, renamed))
    const afterRename = $sessions.get()

    act(() => {
      deliver(namedOnEnd())
      deliver({ type: 'session.updated', session_id: origin, profile: 'work', replay_epoch: 'work-session', seq: 4,
        payload: { session_id: origin, native_voice_records_changed: true } })
    })
    expect($sessions.get()).toBe(afterRename)
    expect(sessionTitle($sessions.get()[1])).toBe(renamed)
    expect(stream.state(origin).messages).toEqual([])
  })

  it.each([undefined, 'secondary'])('only renames the matching profile on connection %s', connectionId => {
    const local = makeSessionInfo({ id: origin, profile: 'work' })
    const sibling = makeSessionInfo({ id: origin, profile: 'other', title: 'Other context' })
    const foreign = makeSessionInfo({ id: origin, profile: 'work', connection_id: 'secondary', title: 'Another device' })
    const unrelated = makeSessionInfo({ id: origin, profile: 'other', connection_id: 'secondary', title: 'Archive' })
    $sessions.set([local, sibling, foreign, unrelated])
    const stream = renderMessageStream(origin)

    act(() => stream.handleEvent({ ...namedOnEnd(), connectionId }))
    expect($sessions.get().map(row => row.title)).toEqual([
      connectionId ? local.title : label,
      sibling.title,
      connectionId ? label : foreign.title,
      unrelated.title
    ])
  })

  it('limits a legacy untagged event to the local default profile', () => {
    const legacy = makeSessionInfo({ id: origin })
    const sibling = makeSessionInfo({ id: origin, profile: 'work', title: 'Work' })
    const foreign = makeSessionInfo({ id: origin, profile: 'default', connection_id: 'secondary', title: 'Away' })
    $sessions.set([sibling, foreign, legacy])
    const stream = renderMessageStream(origin)

    act(() => stream.handleEvent({
      type: 'session.title', session_id: origin, payload: { session_id: origin, title: label }
    }))
    expect($sessions.get().map(row => row.title)).toEqual([sibling.title, foreign.title, label])
  })

  it.each(['local', 'remote'])('respects bare list ownership when the primary is %s', primary => {
    setPrimaryGatewayConnectionId(primary, primary === 'local' ? 'local' : 'remote')
    const bare = makeSessionInfo({ id: origin, profile: 'work', title: 'Bare row' })
    const local = makeSessionInfo({ id: origin, profile: 'work', connection_id: 'local' })
    const other = makeSessionInfo({ id: origin, profile: 'other', title: 'Other context' })
    $sessions.set([bare, local, other])
    const stream = renderMessageStream(origin)

    act(() => stream.handleEvent({ ...namedOnEnd(), connectionId: 'local' }))
    expect($sessions.get().map(row => row.title)).toEqual([primary === 'local' ? label : bare.title, label, other.title])
  })
})
