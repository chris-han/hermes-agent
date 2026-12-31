import type { Observation } from '@/contrib/semantic-controls'

const normalized = (text: string) => text.normalize('NFKC').toLowerCase()
  .replace(/[^\p{L}\p{N}]+/gu, ' ').trim()

function mentions(text: string, term: string) {
  if (!term) { return false }

  if (/\p{Script=Han}/u.test(term)) { return text.replaceAll(' ', '').includes(term.replaceAll(' ', '')) }

  return (' ' + text + ' ').includes(' ' + term + ' ')
}

/** Text can suggest a single explanation. It cannot select an operation
 * for execution. Multiple related controls require the user's own choice. */
export function relatedControl(controls: Observation[], question: string, reply: string) {
  const ask = normalized(question)
  const answer = normalized(reply)

  const matches = controls.filter(({ name, terms }) => {
    const labels = [name, ...terms].map(normalized)

    return labels.some(term => mentions(ask, term)) && labels.some(term => mentions(answer, term))
  })

  return matches.length === 1 ? matches[0] : undefined
}
