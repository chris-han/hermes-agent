import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { readFile } from 'node:fs/promises'

import { test, vi } from 'vitest'

import {
  getAgentProfileMarket,
  parseAgentProfileMarketIndex,
  removeStagedAgentProfileArchive,
  stageAgentProfileArchive
} from './agent-profile-marketplace'

const sourceCommit = 'bb50693fe018dea3ccbbf5dc8de8e197b198af6a'
const archiveUrl = `https://raw.githubusercontent.com/chris-han/semantier-skills/${sourceCommit}/releases/profiles/knowledge-formation/0.1.0/knowledge-formation-0.1.0.tar.gz`

const profile = {
  id: 'chris-han/semantier-skills/profiles/knowledge-formation',
  name: 'Knowledge Formation Agent',
  version: '0.1.0',
  type: 'agent-profile',
  path: 'profiles/knowledge-formation',
  description: 'Source-grounded knowledge formation.',
  author: 'Semantier',
  license: 'All rights reserved',
  source_commit: sourceCommit,
  source_path: 'profiles/knowledge-formation',
  archive_url: archiveUrl,
  sha256: 'a'.repeat(64),
  preferred_model: 'openai/gpt-6.2-sol'
}

const catalog = (entry = profile) =>
  JSON.stringify({
    source: 'static-index',
    skills: [{ ...entry, id: 'chris-han/semantier-skills/plugins/fixture', type: 'plugin' }],
    agent_profiles: [entry]
  })

const responseWithUrl = (response: Response, url: string) => {
  Object.defineProperty(response, 'url', { value: url })

  return response
}

const contentsResponse = (raw: string) => {
  const response = new Response(JSON.stringify({ encoding: 'base64', content: Buffer.from(raw).toString('base64') }), {
    status: 200,
    headers: { 'content-type': 'application/json' }
  })

  Object.defineProperty(response, 'url', {
    value: 'https://api.github.com/repos/chris-han/semantier-skills/contents/marketplace/index.json?ref=main'
  })

  return response
}

test('Market reads only explicitly typed Agent Profile rows and preserves source metadata', async () => {
  const fetch = vi.spyOn(globalThis, 'fetch').mockResolvedValueOnce(contentsResponse(catalog()))

  try {
    const rows = await getAgentProfileMarket()
    assert.equal(rows.length, 1)
    assert.equal(rows[0].type, 'agent-profile')
    assert.equal(rows[0].sha256, profile.sha256)
  } finally {
    fetch.mockRestore()
  }
})

test('rejects an Agent Profile whose immutable URL does not match its source pin', () => {
  assert.throws(() =>
    parseAgentProfileMarketIndex(catalog({ ...profile, archive_url: 'https://example.com/profile.tar.gz' }))
  )
})

test('stages only exact archive bytes and removes the private temporary archive', async () => {
  const bytes = Buffer.from('verified profile archive fixture')
  const pinned = { ...profile, sha256: createHash('sha256').update(bytes).digest('hex') }

  const fetch = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(contentsResponse(catalog(pinned)))
    .mockResolvedValueOnce(
      responseWithUrl(
        new Response(bytes, { status: 200, headers: { 'content-length': String(bytes.length) } }),
        archiveUrl
      )
    )

  let archive = ''

  try {
    archive = await stageAgentProfileArchive(profile.id)
    assert.deepEqual(await readFile(archive), bytes)
  } finally {
    fetch.mockRestore()

    if (archive) {
      await removeStagedAgentProfileArchive(archive)
    }
  }
})

test('rejects archive bytes that do not match the published digest', async () => {
  const fetch = vi
    .spyOn(globalThis, 'fetch')
    .mockResolvedValueOnce(contentsResponse(catalog()))
    .mockResolvedValueOnce(responseWithUrl(new Response(Buffer.from('wrong bytes'), { status: 200 }), archiveUrl))

  try {
    await assert.rejects(stageAgentProfileArchive(profile.id), /digest does not match/)
  } finally {
    fetch.mockRestore()
  }
})
