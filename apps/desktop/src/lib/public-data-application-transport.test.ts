import { expect, it } from 'vitest'

import { applicationOperation, applicationOwnerPath, hostedProjectOwnerPath } from '../../../shared/src/hosted-project-transport'

it('allows only the exact declared shared read operation with the app product scope', () => {
  const path = '/api/public-data-pipelines/collection-one/products/example_app'
  for (const suffix of ['', '?release_id=r-one', '?occurrence_id=o-one', '?release_id=r-one&occurrence_id=o-one']) {
    expect(applicationOperation('example_app', path+suffix, 'GET')).toBe('public-data.read')
    expect(applicationOwnerPath('example_app', path+suffix, 'GET')).toBe('/api/semantier-proxy'+path+suffix)
  }
  for (const invalid of [
    path.replace('example_app', 'other_app'), path.replace('collection-one','%2Fhidden'),
    path+'/', path+'?release_id=one&release_id=two', path+'?release_id=',
    path+'?occurrence_id=one&occurrence_id=two', path+'?unknown=anything',
    path+'?release_id=one&scope=other', path+'?release_id=one%2Ftwo',
    'https://foreign.invalid'+path, '//foreign.invalid'+path, path+'#fragment',
    '/api/admin/operations/public-data-pipelines/collection-one',
  ]) {
    expect(applicationOperation('example_app', invalid, 'GET')).toBeNull()
  }
  for (const method of ['POST','HEAD','DELETE','PATCH']) {
    expect(applicationOperation('example_app',path,method)).toBeNull()
  }
  expect(applicationOperation('example_app',path,'GET',{})).toBeNull()
  expect(hostedProjectOwnerPath(path,'GET')).toBeNull()
})
