import { expect, it } from 'vitest'

import { applicationOperation, decodeApplicationResponse as decode, hostedProjectOwnerPath, applicationOwnerPath as route } from '../../../shared/src/hosted-project-transport'
const base = '/api/plugins/example/v1/example.read'
const path = base + '/cases?project=p_12345678&revision=1'
const hash = '7743ce348d9284d677a185f33295b92266cc435a5b5f775029b300066d26693a'
it('scopes every application to its own namespace and explicit operation', () => {
  expect(route('example', path, 'GET')).toBe('/api/semantier-proxy' + path)
  expect(applicationOperation('example', path, 'GET')).toBe('example.read')
  expect(route('example', path, 'POST', { decision: 'draft' })).toBe('/api/semantier-proxy' + path)
  for (const invalid of [path.replace('/example/', '/foreign/'), base + '/../cases', base + '/%2Fforeign', base + '/cases#fragment', 'https://example.invalid' + path]) {
    expect(route('example', invalid, 'GET')).toBeNull()
  }
  expect(route('example', path, 'POST')).toBeNull()
  expect(route('example', path, 'GET', {})).toBeNull()
  expect(hostedProjectOwnerPath(path, 'GET')).toBeNull()
})
it('requires matching immutable artifact receipts before exposing bytes', async () => {
  const headers = { 'content-type': 'text/markdown; charset=utf-8', 'x-content-sha256': 'sha256:' + hash }
  await expect(decode('GET', new Response('draft', {headers}))).resolves.toMatchObject({ contentType: 'text/markdown', hash: 'sha256:' + hash })
  await expect(decode('GET', new Response('different', {headers}))).rejects.toThrow()
  await expect(decode('GET', new Response('draft'))).rejects.toThrow()
  await expect(decode('GET', Response.json({cases: []}))).resolves.toEqual({cases: []})
})
