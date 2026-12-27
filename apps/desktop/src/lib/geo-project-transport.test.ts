import { expect, it } from 'vitest'

import { decodeHostedProjectFileResponse as decode, isHostedProjectEndpoint, hostedProjectOwnerPath as route } from '../../../shared/src/hosted-project-transport'

const base = '?project=p_12345678&revision=1'
const task = base + '&session=s1&task_revision=2'
const hash = '7743ce348d9284d677a185f33295b92266cc435a5b5f775029b300066d26693a'
const draft = { version: hash, selected: hash, note: 'internal', decision: 'draft', channel: 'website' }
const reviews = '/api/geo/reviews'
const file = reviews + '/' + hash + task

it('permits only bounded project reads and internal review commands', () => {
  for (const path of ['/api/geo/cases' + base, '/api/geo/observations' + task, file]) {
    expect(isHostedProjectEndpoint(path)).toBe(true)
    expect(route(path, 'GET')).toBe('/api/semantier-proxy' + path)
    expect(route(path, 'POST', draft)).toBeNull()
  }

  expect(route(reviews + task, 'POST', draft)).toBe('/api/semantier-proxy' + reviews + task)

  for (const body of [{ ...draft, publish: true }, { ...draft, decision: 'publish' }, { ...draft, selected: '' }, { ...draft, note: ' ' }]) {
    expect(route(reviews + task, 'POST', body)).toBeNull()
  }

  for (const path of [file + '&session=s2', reviews + base, '/api/geo/send' + task, file.replace(hash, 'abc'), file.replace('revision=1', 'revision=0')]) {
    expect(route(path, 'GET')).toBeNull()
    expect(route(path, 'POST', draft)).toBeNull()
  }
})

it('requires matching immutable Markdown receipts before returning bytes to the shared slot', async () => {
  const path = '/api/semantier-proxy' + file
  const headers = { 'content-type': 'text/markdown; charset=utf-8', 'x-content-sha256': 'sha256:' + hash }
  await expect(decode(path, 'GET', new Response('draft', {headers}))).resolves.toMatchObject({ contentType: 'text/markdown', hash: 'sha256:' + hash })
  await expect(decode(path.replace(hash, 'b'.repeat(64)), 'GET', new Response('draft', {headers}))).rejects.toThrow()
})
