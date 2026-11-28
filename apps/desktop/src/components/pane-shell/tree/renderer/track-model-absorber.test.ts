import { describe, expect, it } from 'vitest'

import { group, split } from '../model'

import { allFixedAbsorberIndex, fixedTrackSize, MINIMIZED_TRACK } from './track-model'

describe('allFixedAbsorberIndex', () => {
  it('picks the last uncapped track', () => {
    // terminal (uncapped height) + logs (uncapped) → logs absorbs
    const growable = [0, 1]
    const max = (i: number) => (i === 0 ? '80vh' : undefined)

    expect(allFixedAbsorberIndex(growable, max)).toBe(1)
  })

  it('skips a capped last track and picks an earlier uncapped one', () => {
    // uncapped tool panel + capped files rail at the end of a column
    const growable = [0, 1]
    const max = (i: number) => (i === 1 ? '20rem' : undefined)

    expect(allFixedAbsorberIndex(growable, max)).toBe(0)
  })

  it('refuses to absorb when every fixed track is capped (review/files rail)', () => {
    // Default right rail: review | preview | files — all declare maxWidth.
    // Promoting any of them to grow-1 dropped the clamp and ballooned ⌘G/⌘J.
    const growable = [0, 1, 2]
    const max = () => '20rem'

    expect(allFixedAbsorberIndex(growable, max)).toBe(-1)
  })

  it('refuses a lone capped sidebar', () => {
    // ⌘G alone: only review is visible in the rail — must stay at 237px / max 20rem.
    expect(allFixedAbsorberIndex([0], () => '20rem')).toBe(-1)
  })
})

it('keeps a Browser and Inspector stack wide above a minimized Terminal', () => {
  const terminal = group(['terminal'], { minimized: true })
  const stack = group(['files', 'browser'], { active: 'browser' })

  const ctx = {
    paneFor: (id: string) => ({
      area: 'panes',
      id,
      data: id === 'files' ? { width: '16rem' } : { placement: id === 'browser' ? 'main' : 'bottom' }
    }),
    paneGone: () => false,
    overrides: {}
  }

  expect(fixedTrackSize(split('column', [stack, terminal]), 'row', ctx)).toBeNull()
  expect(fixedTrackSize(split('column', [terminal]), 'row', ctx)).toBe(MINIMIZED_TRACK)
  expect(fixedTrackSize(terminal, 'column', ctx)).toBe(MINIMIZED_TRACK)
})
