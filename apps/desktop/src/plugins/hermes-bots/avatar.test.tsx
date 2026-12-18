/**
 * The avatar face: blobatar shape strings, the markup they render to, and the
 * catchlight polarity fix.
 *
 * Shape strings are stored per bot and must round-trip forever —
 * `blobatar[:seed[:kind]]`, where an unlocked seed follows the bot's name and
 * an unknown silhouette is ignored rather than trusted. The silhouette is
 * pinned by handing the library a TRAIT position inside its frozen band, so
 * the band a kind lands in is a stored-appearance contract, not an
 * implementation detail.
 *
 * Catchlight (image14 report, Aug 2026): the sparkle's contrast follows the
 * PUPIL, not the body. Dark bodies flip the pupils to light cream, and a white
 * catchlight on a cream pupil is invisible — maroon/ink/oxblood avatars looked
 * like they had "no dots in their eyes".
 */

import { render } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

const { blobatarSvgMock } = vi.hoisted(() => ({ blobatarSvgMock: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')
  const { WingmanIcon } = await import('../../components/ui/wingman-icon')

  return {
    WingmanIcon,
    atom,
    blobatarSvg: (seed: string, opts: unknown) => blobatarSvgMock(seed, opts) as string,
    createBudgetedLoop: undefined,
    host: {
      state: {
        connectionId: { get: () => 'local' },
        defaultProfileRoute: { get: () => ({ connectionId: null, profile: 'default' }) }
      }
    },
    profileColor: (name: string) => (name === 'inbox-triage' ? '#38bdf8' : '#8b5cf6'),
    PROFILE_SWATCHES: ['#38bdf8', '#8b5cf6'],
    queryClient: undefined,
    useQuery: vi.fn(),
    useValue: vi.fn()
  }
})

vi.mock('./shared', () => ({ getPluginCtx: () => null, ID: 'hermes-bots' }))

/** The library's frozen band per silhouette (gen2 thresholds). */
const BANDS: Record<string, [number, number]> = {
  boxy: [0.48, 0.6],
  capsule: [0.6, 0.7],
  cloud: [0.79, 0.86],
  droplet: [0.86, 0.915],
  hexagon: [0.915, 0.95],
  nub: [0.7, 0.79],
  organic: [0.22, 0.48],
  round: [0, 0.22],
  sun: [0.95, 0.98],
  triangle: [0.98, 1]
}

interface BlobOptions {
  size: number
  traits?: { shape: number }
}

const lastBlobCall = () => blobatarSvgMock.mock.calls.at(-1) as [string, BlobOptions]

beforeEach(() => {
  vi.clearAllMocks()
  blobatarSvgMock.mockReturnValue('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"></svg>')
})

describe('blob shape strings round-trip through parse/build', () => {
  it('recognizes only the blobatar family', async () => {
    const { isBlobShape } = await import('./avatar')

    expect(isBlobShape('blobatar')).toBe(true)
    expect(isBlobShape('blobatar:seed123')).toBe(true)
    expect(isBlobShape('blobatar::sun')).toBe(true)
    expect(isBlobShape('circle')).toBe(false)
    expect(isBlobShape(undefined)).toBe(false)
  })

  it('parses the seed/silhouette segments, ignoring an unknown silhouette', async () => {
    const { parseBlobShape } = await import('./avatar')

    // Unlocked: the seed follows the name.
    expect(parseBlobShape('blobatar', 'inbox-triage')).toEqual({ kind: '', seed: 'inbox-triage', seedPart: '' })
    expect(parseBlobShape('blobatar:abc123', 'inbox-triage')).toEqual({
      kind: '',
      seed: 'abc123',
      seedPart: 'abc123'
    })
    expect(parseBlobShape('blobatar::cloud', 'inbox-triage')).toEqual({
      kind: 'cloud',
      seed: 'inbox-triage',
      seedPart: ''
    })
    expect(parseBlobShape('blobatar:abc:mystery', 'x').kind).toBe('')
  })

  it('rebuilds every segment combination', async () => {
    const { blobShapeString } = await import('./avatar')

    expect(blobShapeString('', '')).toBe('blobatar')
    expect(blobShapeString('abc', '')).toBe('blobatar:abc')
    expect(blobShapeString('abc', 'sun')).toBe('blobatar:abc:sun')
    expect(blobShapeString('', 'sun')).toBe('blobatar::sun')
  })
})

describe('rendering a blob face', () => {
  it('tags the markup data-bot-face so the roster PNG backfill can find it', async () => {
    // pushLocalAvatars → rasterizeSvgToPng queries `svg[data-bot-face=…]`;
    // without the tag a vector face never reaches the inter-agent notices.
    const { BotFace } = await import('./avatar')
    const { container } = render(<BotFace color="#38bdf8" name="inbox-triage" shape="blobatar" size={56} />)

    expect(container.querySelector('svg[data-bot-face="inbox-triage"]')).toBeTruthy()

    const [seed, opts] = lastBlobCall()

    expect(seed).toBe('inbox-triage')
    expect(opts.size).toBe(56)
    // No pinned silhouette means no traits at all — the library picks.
    expect('traits' in opts).toBe(false)
  })

  it('puts every silhouette inside its own frozen band', async () => {
    const { BLOB_KINDS, BotFace } = await import('./avatar')

    for (const kind of BLOB_KINDS) {
      render(<BotFace color="#38bdf8" name="agent" shape={`blobatar::${kind}`} size={32} />)

      const trait = lastBlobCall()[1].traits?.shape

      expect(typeof trait, kind).toBe('number')
      expect(trait, kind).toBeGreaterThanOrEqual(BANDS[kind][0])
      expect(trait, kind).toBeLessThan(BANDS[kind][1])
    }
  })

  it('falls back to the legacy math face when the renderer throws', async () => {
    blobatarSvgMock.mockImplementation(() => {
      throw new Error('boom')
    })

    const { BotFace } = await import('./avatar')
    const { container } = render(<BotFace color="#38bdf8" name="agent" shape="blobatar" size={32} />)

    expect(container.querySelector('svg[data-hb-math]')).toBeTruthy()
  })
})

describe('managed Wingman appearance', () => {
  it('renders the shared UAV mark for an uncustomized server-selected profile, not a name match', async () => {
    const { botAppearance, BotFace } = await import('./avatar')
    const owner = { name: 'winman-a', runtime_bot_id: 'bot-a', native_profile_id: 'profile-a' }
    const appearance = botAppearance(owner.name, { shape: 'hexagon', color: '#8b5cf6' }, owner)
    expect(appearance).toEqual({ shape: 'wingman', color: null, image: null })
    const { container } = render(<BotFace {...appearance} color="#8b5cf6" name={owner.name} size={34} />)
    expect(container.querySelector('svg[viewBox="0 0 512 512"][width="34"] path[fill-rule="evenodd"]')).toBeTruthy()
    expect(container.querySelector('svg[data-hb-math]')).toBeNull()
    expect(botAppearance('Wingman', null, { name: 'Wingman' }).shape).not.toBe('wingman')
    expect(botAppearance(owner.name, { custom: true, shape: 'cloud', color: '#38bdf8' }, owner).shape).toBe('cloud')
    expect(botAppearance(owner.name, { image: 'photo.png' }, owner).image).toBe('photo.png')
  })
})

// Last: re-mocking the SDK re-links the whole avatar graph, so anything after
// this would be running against the swapped module.
describe('an SDK that predates blobatarSvg', () => {
  it('renders the legacy deterministic shape instead of nothing', async () => {
    vi.resetModules()
    vi.doMock('@hermes/plugin-sdk', async () => {
      const { atom } = await import('nanostores')

      return {
        atom,
        blobatarSvg: undefined,
        createBudgetedLoop: undefined,
        host: {
          state: {
            connectionId: { get: () => 'local' },
            defaultProfileRoute: { get: () => ({ connectionId: null, profile: 'default' }) }
          }
        },
        profileColor: () => '#8b5cf6',
        PROFILE_SWATCHES: [],
        queryClient: undefined,
        useQuery: vi.fn(),
        useValue: vi.fn()
      }
    })

    const { BotFace, defaultShapeFor } = await import('./avatar')
    const { container } = render(<BotFace color="#38bdf8" name="agent" shape="blobatar" size={32} />)

    expect(container.querySelector('svg[data-hb-math]')?.getAttribute('data-hb-shape')).toBe(defaultShapeFor('agent'))
  })
})

describe('primary bot appearance', () => {
  it('uses a Semantier green square for the managed local bot, preserving explicit and remote choices', async () => {
    const { botAppearance, BotFace } = await import('./avatar')
    const local = { name: 'default', connectionId: 'local', connectionKind: 'local' }
    expect(botAppearance(local.name, { color: '#8b5cf6', shape: 'drop' }, local)).toMatchObject({
      color: '#9fe870',
      shape: 'square'
    })
    expect(
      botAppearance(local.name, { custom: true, color: '#38bdf8', shape: 'cloud', image: 'photo.png' }, local)
    ).toMatchObject({ color: '#38bdf8', shape: 'cloud', image: 'photo.png' })
    expect(
      botAppearance(
        local.name,
        { color: '#8b5cf6', shape: 'drop' },
        { ...local, connectionId: 'lab', connectionKind: 'remote' }
      )
    ).toMatchObject({ color: '#8b5cf6', shape: 'drop' })
    const { container } = render(<BotFace color="#9fe870" name={local.name} shape="square" />)
    expect(container.querySelector('svg[data-hb-shape="square"] path[fill="#9fe870"]')).toBeTruthy()
  })

  it('uses Semantier green for the default bot while preserving explicit customization', async () => {
    const { botAppearance } = await import('./avatar')

    expect(botAppearance('default', { color: '#8b5cf6' })).toMatchObject({ color: '#9fe870', shape: 'squircle' })
    expect(botAppearance('default', { custom: true, color: '#38bdf8', shape: 'cloud', image: 'photo.png' })).toEqual({
      color: '#38bdf8',
      shape: 'cloud',
      image: 'photo.png'
    })
    expect(botAppearance('researcher', { color: '#38bdf8', shape: 'cloud' })).toMatchObject({
      color: '#38bdf8',
      shape: 'cloud'
    })
  })
})
