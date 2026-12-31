import { expect, it } from 'vitest'

import type { Observation } from '@/contrib/semantic-controls'

import { relatedControl } from './control-help'

function action(name: string, terms: string[] = []): Observation {
  const id = crypto.randomUUID()

  return { name, id, role: 'button', terms, ref: crypto.randomUUID(), help: 'Owner help', revision: '5',
    value: 'hidden', operation: 'reveal', effect: { id, value: 'shown' } }
}

it('uses owner terminology in the current question and reply, independent of action ID and language', () => {
  const item = action('Reveal assumptions', ['查看前提', 'Cost assumptions'])
  const options = [action('Reveal estimates'), item]

  expect(relatedControl(options, 'How do I reveal assumptions?', 'Use Cost assumptions.')).toBe(item)
  expect(relatedControl(options.reverse(), '请帮我查看前提。', '点击「查看前提」。')).toBe(item)
})

it('stays quiet for unrelated answers, uncertain references, no question and ambiguous targets', () => {
  const one = action('Read')
  const two = action('Read')
  expect(relatedControl([one], 'Read', 'Follow the header.')).toBeUndefined()
  expect(relatedControl([one], 'I am already reading.', 'Read')).toBeUndefined()
  expect(relatedControl([one], '', 'Read')).toBeUndefined()
  expect(relatedControl([one, two], 'Read', 'Read')).toBeUndefined()
})
