import { createHash } from 'node:crypto'
import { mkdtemp, rm, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import path from 'node:path'

const MARKET_INDEX_URL =
  'https://api.github.com/repos/chris-han/semantier-skills/contents/marketplace/index.json?ref=main'

const MAX_CATALOG_BYTES = 2 * 1024 * 1024
const MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
const ARCHIVE_HOSTS = new Set(['raw.githubusercontent.com', 'release-assets.githubusercontent.com'])

export interface AgentProfileMarketEntry {
  author: string
  description: string
  id: string
  license: string
  name: string
  preferred_model: string
  sha256: string
  type: 'agent-profile'
  version: string
}

interface PinnedEntry extends AgentProfileMarketEntry {
  archive_url: string
  source_commit: string
  source_path: string
}

function validateEntry(value: unknown): PinnedEntry {
  if (!value || typeof value !== 'object') {
    throw new Error('Market returned an invalid Agent Profile entry')
  }
  const entry = value as Record<string, unknown>

  const match =
    typeof entry.id === 'string' ? /^chris-han\/semantier-skills\/profiles\/([a-z0-9][a-z0-9-]*)$/.exec(entry.id) : null

  const slug = match?.[1]
  const version = typeof entry.version === 'string' && /^\d+\.\d+\.\d+$/.test(entry.version) ? entry.version : null

  const commit =
    typeof entry.source_commit === 'string' && /^[a-f0-9]{40}$/.test(entry.source_commit) ? entry.source_commit : null

  if (
    entry.type !== 'agent-profile' ||
    !slug ||
    !version ||
    !commit ||
    entry.source_path !== `profiles/${slug}` ||
    typeof entry.name !== 'string' ||
    !entry.name.trim() ||
    typeof entry.author !== 'string' ||
    !entry.author.trim() ||
    typeof entry.description !== 'string' ||
    typeof entry.license !== 'string' ||
    !entry.license.trim() ||
    typeof entry.preferred_model !== 'string' ||
    !entry.preferred_model.trim() ||
    typeof entry.sha256 !== 'string' ||
    !/^[a-f0-9]{64}$/.test(entry.sha256)
  ) {
    throw new Error('Market returned an invalid Agent Profile entry')
  }

  const archiveUrl = new URL(String(entry.archive_url ?? ''))
  const expectedPath = `/chris-han/semantier-skills/${commit}/releases/profiles/${slug}/${version}/${slug}-${version}.tar.gz`

  if (
    archiveUrl.protocol !== 'https:' ||
    archiveUrl.hostname !== 'raw.githubusercontent.com' ||
    archiveUrl.pathname !== expectedPath
  ) {
    throw new Error('Market returned an untrusted Agent Profile archive URL')
  }

  return entry as unknown as PinnedEntry
}

export function parseAgentProfileMarketIndex(raw: string): AgentProfileMarketEntry[] {
  if (Buffer.byteLength(raw, 'utf8') > MAX_CATALOG_BYTES) {
    throw new Error('Market catalog is too large')
  }
  const catalog: unknown = JSON.parse(raw)

  if (!catalog || typeof catalog !== 'object' || (catalog as Record<string, unknown>).source !== 'static-index') {
    throw new Error('Market catalog schema is invalid')
  }

  const entries = (catalog as Record<string, unknown>).agent_profiles

  if (!Array.isArray(entries)) {
    throw new Error('Market catalog entries are invalid')
  }
  const profiles: PinnedEntry[] = []

  for (const entry of entries) {
    if (entry && typeof entry === 'object' && (entry as Record<string, unknown>).type === 'agent-profile') {
      profiles.push(validateEntry(entry))
    }
  }

  if (new Set(profiles.map(entry => entry.id)).size !== profiles.length) {
    throw new Error('Market catalog contains duplicate Agent Profile entries')
  }

  return profiles.map(({ id, name, version, type, author, description, license, preferred_model, sha256 }) => ({
    id,
    name,
    version,
    type,
    author,
    description,
    license,
    preferred_model,
    sha256
  }))
}

async function fetchMarketIndex(fetchImpl: typeof fetch): Promise<string> {
  const response = await fetchImpl(MARKET_INDEX_URL, {
    headers: { Accept: 'application/vnd.github+json', 'User-Agent': 'Semantier-Desktop' },
    signal: AbortSignal.timeout(15_000)
  })

  if (!response.ok) {
    throw new Error(`Market request failed (${response.status})`)
  }
  // Electron net.fetch currently returns an empty Response.url; its request
  // target is the already pinned GitHub Contents endpoint.
  const finalUrl = new URL(response.url || MARKET_INDEX_URL)

  if (finalUrl.protocol !== 'https:' || finalUrl.hostname !== 'api.github.com') {
    throw new Error('Market redirect is not trusted')
  }

  const encoded = await response.text()

  if (Buffer.byteLength(encoded, 'utf8') > MAX_CATALOG_BYTES * 2) {
    throw new Error('Market response is too large')
  }
  const result: unknown = JSON.parse(encoded)

  if (!result || typeof result !== 'object') {
    throw new Error('Market response is invalid')
  }
  const content = (result as Record<string, unknown>).content
  const encoding = (result as Record<string, unknown>).encoding

  if (encoding !== 'base64' || typeof content !== 'string' || content.length > MAX_CATALOG_BYTES * 2) {
    throw new Error('Market response content is invalid')
  }

  return Buffer.from(content.replace(/\s/g, ''), 'base64').toString('utf8')
}

export async function getAgentProfileMarket(fetchImpl: typeof fetch = fetch): Promise<AgentProfileMarketEntry[]> {
  return parseAgentProfileMarketIndex(await fetchMarketIndex(fetchImpl))
}

export async function stageAgentProfileArchive(identifier: string, fetchImpl: typeof fetch = fetch): Promise<string> {
  const raw = await fetchMarketIndex(fetchImpl)
  parseAgentProfileMarketIndex(raw)
  const catalog: unknown = JSON.parse(raw)
  const entries = (catalog as Record<string, unknown>).agent_profiles

  if (!Array.isArray(entries)) {
    throw new Error('Market catalog entries are invalid')
  }

  const matches = entries.filter(
    item => item && typeof item === 'object' && (item as Record<string, unknown>).id === identifier
  )

  if (matches.length !== 1) {
    throw new Error('Agent Profile is no longer uniquely listed in the Market')
  }
  const entry = matches[0]

  if (!entry || typeof entry !== 'object') {
    throw new Error('Market returned an invalid Agent Profile entry')
  }
  const pinned = validateEntry(entry)
  const response = await fetchImpl(pinned.archive_url, { signal: AbortSignal.timeout(30_000) })

  if (!response.ok) {
    throw new Error(`Agent Profile download failed (${response.status})`)
  }
  // The immutable archive URL is validated before the request; SHA-256 below
  // binds the bytes even when Electron net.fetch omits Response.url.
  const finalUrl = new URL(response.url || pinned.archive_url)

  if (finalUrl.protocol !== 'https:' || !ARCHIVE_HOSTS.has(finalUrl.hostname)) {
    throw new Error('Agent Profile download redirect is not trusted')
  }

  const length = Number(response.headers.get('content-length'))

  if (Number.isFinite(length) && length > MAX_ARCHIVE_BYTES) {
    throw new Error('Agent Profile archive is too large')
  }
  const bytes = Buffer.from(await response.arrayBuffer())

  if (!bytes.length || bytes.length > MAX_ARCHIVE_BYTES) {
    throw new Error('Agent Profile archive size is invalid')
  }

  if (createHash('sha256').update(bytes).digest('hex') !== pinned.sha256) {
    throw new Error('Agent Profile archive digest does not match the Market')
  }

  const directory = await mkdtemp(path.join(tmpdir(), 'hermes-agent-profile-'))
  const archive = path.join(directory, 'profile.tar.gz')

  try {
    await writeFile(archive, bytes, { flag: 'wx', mode: 0o600 })

    return archive
  } catch (error) {
    await rm(directory, { recursive: true, force: true })
    throw error
  }
}

export async function removeStagedAgentProfileArchive(archive: string): Promise<void> {
  const directory = path.dirname(archive)

  if (path.basename(archive) !== 'profile.tar.gz' || !path.basename(directory).startsWith('hermes-agent-profile-')) {
    return
  }

  await rm(directory, { recursive: true, force: true })
}
