import { expect, it, vi } from 'vitest'

import { readTenderPreparedSource } from './semantier-tender-prepared-source'

const address = '/api/plugins/tender_journey/prepared-source?session_ref=session'
const scope = { userId: 'user', organizationId: 'org', workspaceId: 'workspace' }
const basis = {
  material_context_revision: 1,
  source_identity_ref: 'governed-source:source',
  source_hash: 'sha256:sample'
}
const context = {
  ...basis,
  session_ref: 'workspace:session',
  document_name: 'tender.docx',
  media_type: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
}

it('reads the source from the current signed review context', async () => {
  const tender = vi.fn().mockResolvedValue({ context })
  const client = { readPreparedSourceDocument: vi.fn().mockResolvedValue(Buffer.from('abc')) }
  await expect(readTenderPreparedSource(address, basis, tender, client, scope)).resolves.toEqual({
    content_base64: 'YWJj',
    source_hash: basis.source_hash,
    filename: context.document_name,
    media_type: context.media_type
  })
  expect(tender).toHaveBeenCalledTimes(2)
  expect(tender).toHaveBeenCalledWith('/api/plugins/tender_journey/context?session_ref=session', 'GET')
  expect(client.readPreparedSourceDocument).toHaveBeenCalledWith(scope, 'session', {
    sourceIdentityRef: basis.source_identity_ref,
    sourceHash: basis.source_hash,
    mediaType: context.media_type
  })
})

it('refuses a stale revision before reading and discards bytes if the context changes', async () => {
  const tender = vi.fn().mockResolvedValue({ context })
  const client = { readPreparedSourceDocument: vi.fn().mockResolvedValue(Buffer.from('abc')) }
  await expect(
    readTenderPreparedSource(address, { ...basis, material_context_revision: 0 }, tender, client, scope)
  ).rejects.toThrow('selected Tender document changed')
  expect(client.readPreparedSourceDocument).not.toHaveBeenCalled()

  tender
    .mockResolvedValueOnce({ context })
    .mockResolvedValueOnce({ context: { ...context, material_context_revision: 2 } })
  await expect(readTenderPreparedSource(address, basis, tender, client, scope)).rejects.toThrow(
    'selected Tender document changed'
  )
  expect(client.readPreparedSourceDocument).toHaveBeenCalledTimes(1)
})
