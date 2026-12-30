// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveCatalog, requestNativeVoices } from '@/lib/native-voice-catalog'

import { LiveSettingsStatus } from './live-settings-status'

const mock = vi.hoisted(() => ({
  locale: 'en-US',
  connection: 'local',
  request: vi.fn<typeof requestNativeVoices>(),
  save: vi.fn()
}))

vi.mock('@nanostores/react', () => ({ useStore: (store: unknown) => store }))
vi.mock('@/api/client', () => ({ getApiRequestConnection: () => mock.connection }))
vi.mock('@/store/session', () => ({ $connection: {} }))
vi.mock('@/store/gateway', () => ({ $activeGatewayRoute: 'active', requestGatewayForAgent: mock.save }))
vi.mock('@/lib/native-voice-transport', () => ({ nativeTransport: () => ({ address: 'local', transportIdentity: 'stable' }) }))
vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: mock.locale }) }))
vi.mock('@/lib/native-voice-catalog', () => ({ requestNativeVoices: mock.request }))

const common = { preview: true, bytes: 2252800 }

const list: LiveCatalog = {
  selected: 'clara',
  reason: 'idle',
  voices: [
    { ...common, label: 'Clara', style: 'Clear · Composed · Even pace', id: 'clara', state: 'bundled' },
    { ...common, label: 'Adrian', style: 'Low · Warm · Firm emphasis', id: 'adrian', state: 'available' },
    { ...common, label: 'Elise', style: 'Bright · Lively · Varied pitch', id: 'elise', state: 'installed' },
    { ...common, label: 'Nora', style: 'Soft · Restrained · Brisk', id: 'nora', state: 'unavailable' },
    { ...common, label: 'Iris', style: 'Airy · Expressive · Longer pauses', id: 'iris', state: 'available' }
  ]
}

function click(name: string) {
  fireEvent.click(screen.getByRole('button', { name }))
}

function holdRequest() {
  let release!: () => void
  const promise = new Promise<undefined>(resolve => { release = () => resolve(undefined) })
  mock.request.mockImplementationOnce((_route, _action, _id, _signal, progress) => {
    progress?.(1126400, 2252800)

    return promise
  })

  return async () => {
    release()
    await promise
  }
}

afterEach(cleanup)
beforeEach(() => {
  vi.resetAllMocks()
  mock.locale = 'en-US'
  mock.connection = 'local'
  mock.request.mockResolvedValue(list)
})

describe('Live voice controls', () => {
  it('does not open any native request on an unsupported connection', () => {
    render(<LiveSettingsStatus localVoice={false} />)
    expect(screen.getByText(/require a local Windows/)).toBeTruthy()
    expect(mock.request).not.toHaveBeenCalled()
  })

  it('keeps previews independent of availability, download and selection', async () => {
    const view = render(<LiveSettingsStatus localVoice />)
    await screen.findByText('Bundled default')

    for (const option of list.voices) {
      expect(screen.getByText(option.style)).toBeTruthy()
      expect(screen.getByRole('button', { name: 'Preview ' + option.label })).toBeTruthy()
    }

    expect(screen.getByRole('status').textContent).toMatch(/Not started/)
    expect(screen.queryByRole('button', { name: 'Select Nora' })).toBeNull()
    const endPreview = holdRequest()
    click('Preview Nora')
    const [, action, id, signal] = mock.request.mock.calls[1]!
    expect([action, id]).toEqual(['preview', 'nora'])
    click('Stop preview Nora')
    expect(signal.aborted).toBe(true)
    await act(endPreview)

    const endAgain = holdRequest()
    click('Preview Clara')
    view.rerender(<LiveSettingsStatus localVoice scopeProfile="work" />)
    await screen.findByText('Clara')
    expect(mock.request.mock.calls[2]![3].aborted).toBe(true)
    expect(mock.request.mock.calls[3]![0].profile).toBe('work')
    await act(endAgain)
    expect(mock.save).not.toHaveBeenCalled()
  })

  it('transfers only one choice, cancels without saving and reads back a confirmed selection', async () => {
    render(<LiveSettingsStatus localVoice scopeProfile="work" />)
    await screen.findByText('Adrian')
    const finish = holdRequest()
    click('Download and select Adrian')
    expect(screen.getByText('50%')).toBeTruthy()
    click('Cancel Adrian')
    expect(mock.request.mock.calls[1]![3].aborted).toBe(true)
    await act(finish)
    expect(mock.save).not.toHaveBeenCalled()

    const resume = holdRequest()
    mock.request.mockResolvedValueOnce({
      ...list,
      selected: 'adrian',
      voices: list.voices.map(v => v.id === 'adrian' ? { ...v, state: 'installed' } : v)
    })
    click('Download and select Adrian')
    expect(mock.save).not.toHaveBeenCalled()
    await act(resume)
    expect(mock.save).toHaveBeenCalledExactlyOnceWith('local', 'work', 'config.set',
      { key: 'voice.local_duplex_voice', value: 'adrian' }, 10000, expect.any(AbortSignal))
    expect(mock.request.mock.calls.map(([, action, id]) => [action, id])).toEqual([
      ['list', ''], ['download', 'adrian'], ['download', 'adrian'], ['list', '']
    ])
    expect(screen.queryByRole('button', { name: 'Select Adrian' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Select Clara' })).toBeTruthy()
  })

  it('does not claim a stale selection and rechecks in the current language', async () => {
    mock.locale = 'zh-CN'
    mock.request.mockResolvedValue({
      ...list,
      voices: list.voices.map(v => v.id === 'clara' ? { ...v, style: '清晰 · 从容 · 节奏平稳' } : v)
    })
    render(<LiveSettingsStatus localVoice />)
    await screen.findByText('内置默认')
    expect(screen.getByText('清晰 · 从容 · 节奏平稳')).toBeTruthy()
    expect(screen.getByRole('button', { name: '试听 Clara' })).toBeTruthy()
    click('选用 Elise')
    await screen.findByText(/无法验证音色/)
    expect(screen.queryByText('已选用')).toBeNull()
    click('重新检查')
    await screen.findByText('已选用')
    expect(mock.request.mock.calls.every(([target, action]) => target.locale === 'zh-CN' && action === 'list')).toBe(true)
  })
})
