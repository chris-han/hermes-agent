// @vitest-environment jsdom
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render as mount, screen, waitFor } from '@testing-library/react'
import type { ReactElement } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { LiveCatalog, requestNativeVoices } from '@/lib/native-voice-catalog'

import { LiveSettingsContext } from './live-settings-context'
import { LiveSettingsStatus } from './live-settings-status'

const mock = vi.hoisted(() => ({
  locale: 'en-US',
  connection: 'local',
  request: vi.fn<typeof requestNativeVoices>(),
  readModel: vi.fn(),
  writeModel: vi.fn(),
  invalidate: vi.fn(),
  save: vi.fn()
}))

vi.mock('@nanostores/react', () => ({ useStore: (store: unknown) => store }))
vi.mock('@/api/client', () => ({ getApiRequestConnection: () => mock.connection }))
vi.mock('@/hermes', () => ({ getAuxiliaryModels: mock.readModel, saveHermesConfig: mock.writeModel }))
vi.mock('../hooks/use-config-record', () => ({ invalidateHermesConfig: mock.invalidate }))
vi.mock('@/store/session', () => ({ $connection: {} }))
vi.mock('@/store/gateway', () => ({ $activeGatewayRoute: 'active', requestGatewayForAgent: mock.save }))
vi.mock('@/lib/native-voice-transport', () => ({ nativeTransport: () => ({ address: 'local', transportIdentity: 'stable' }) }))
vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: mock.locale }) }))
vi.mock('@/lib/native-voice-catalog', () => ({ requestNativeVoices: mock.request }))

const common = { preview: true, bytes: 2252800 }

const list: LiveCatalog = {
  rate: 1.2,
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

const model = { provider: 'sensevoice', model: 'sensevoice-small-int8', available: true, label: 'SenseVoice Small INT8 (CPU)' }

const transcription = {
  ...model, enabled: true, stt_enabled: true, selected_provider: 'sensevoice', retain_original: false, local_choices: [model]
}

function render(element: ReactElement) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return mount(element, { wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> })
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
  mock.readModel.mockResolvedValue({ transcription })
  mock.writeModel.mockResolvedValue({ ok: true })
})

describe('Live voice controls', () => {
  it('reads the catalog again when the covered call ends without attributing its old lease to another session', async () => {
    const chat = { pathname: '/demo', hash: '', search: '', key: '1', state: null, unstable_mask: undefined }

    const context = {
      active: { id: 'test', chat, end: vi.fn() }, destination: '/settings', release: vi.fn(), open: vi.fn(),
      setSlot: vi.fn(), surface: undefined
    }

    const show = (active?: typeof context.active) => (
      <LiveSettingsContext.Provider value={{ ...context, active }}>
        <LiveSettingsStatus localVoice scopeProfile="work" />
      </LiveSettingsContext.Provider>
    )

    mock.request.mockResolvedValueOnce({ ...list, reason: 'busy' }).mockResolvedValueOnce({ ...list, reason: 'ready' })
    const view = render(show(context.active))

    await screen.findByText(/In use by this voice conversation/)
    view.rerender(show())
    await screen.findByText(/Last check · Ready/)
    expect(mock.request).toHaveBeenCalledTimes(2)
    expect(mock.request.mock.calls.every(([, action]) => action === 'list')).toBe(true)
    expect(mock.save).not.toHaveBeenCalled()
  })

  it('does not open any native request on an unsupported connection', () => {
    render(<LiveSettingsStatus localVoice={false} />)
    expect(screen.getByText(/require a local Windows/)).toBeTruthy()
    expect(mock.request).not.toHaveBeenCalled()
    expect(mock.readModel).not.toHaveBeenCalled()
  })

  it('writes a numeric speed and confirms it in the profile catalog before preview or reset', async () => {
    render(<LiveSettingsStatus localVoice scopeProfile="work" />)
    await screen.findByText('Clara')
    expect(screen.getByRole('button', { name: '1.2×' }).getAttribute('aria-pressed')).toBe('true')
    mock.request.mockResolvedValueOnce({ ...list, rate: 1 })
    click('1.0×')
    await waitFor(() => expect(screen.getByRole('button', { name: '1.0×' }).getAttribute('aria-pressed')).toBe('true'))
    expect(mock.save).toHaveBeenCalledExactlyOnceWith('local', 'work', 'config.set',
      { key: 'voice.local_duplex_rate', value: 1 }, 10000, expect.any(AbortSignal))
    click('Reset to 1.2×')
    await waitFor(() => expect(screen.getByRole('button', { name: '1.2×' }).getAttribute('aria-pressed')).toBe('true'))
    expect(mock.save).toHaveBeenLastCalledWith('local', 'work', 'config.set',
      { key: 'voice.local_duplex_rate', value: 1.2 }, 10000, expect.any(AbortSignal))
    expect(mock.request.mock.calls.every(([target, action]) => target.profile === 'work' && action === 'list')).toBe(true)
  })

  it('shows the effective local model, saves only the Live choice and reads back the scoped route', async () => {
    Element.prototype.hasPointerCapture = vi.fn(() => false)
    Element.prototype.scrollIntoView = vi.fn()
    mock.readModel.mockResolvedValueOnce({ transcription: { ...transcription, model: 'unsupported', available: false } })
    render(<LiveSettingsStatus localVoice scopeProfile="work" />)
    await screen.findByText(/sensevoice · unsupported/)
    const selector = screen.getByRole('combobox', { name: 'Background transcription model' })
    fireEvent.keyDown(selector, { key: 'ArrowDown' })
    fireEvent.click(await screen.findByRole('option', { name: model.label }))
    await screen.findByText(/sensevoice · sensevoice-small-int8/)
    expect(mock.writeModel).toHaveBeenCalledExactlyOnceWith({ stt: { post_model: model.model } },
      { profile: 'work', connectionId: 'local' })
    expect(mock.readModel.mock.calls.map(([profile]) => profile)).toEqual(['work', 'work'])
    expect(selector.textContent).toContain(model.label)
    mock.readModel.mockResolvedValueOnce({ transcription: { ...transcription, enabled: false, available: false } })
    fireEvent.click(screen.getByRole('switch', { name: 'Transcribe after session End' }))
    await screen.findByText(/Post-session transcription is off/)
    expect(mock.writeModel).toHaveBeenLastCalledWith({ stt: { post_session: false } },
      { profile: 'work', connectionId: 'local' })
    expect(mock.save).not.toHaveBeenCalled()
  })

  it('does not carry the last model across profiles or enable a globally disabled transcription route', async () => {
    const view = render(<LiveSettingsStatus localVoice />)
    await screen.findByText(/sensevoice · sensevoice-small-int8/)
    mock.locale = 'zh-CN'
    mock.readModel.mockResolvedValue({ transcription: { ...transcription, stt_enabled: false, available: false } })
    view.rerender(<LiveSettingsStatus localVoice scopeProfile="work" />)
    expect(screen.queryByText(/sensevoice · sensevoice-small-int8/)).toBeNull()
    await screen.findByText(/语音转写已关闭/)
    expect(screen.getByRole('switch').hasAttribute('disabled')).toBe(true)
    expect(screen.getByRole('combobox', { name: '后台转写模型' })).toBeTruthy()
    expect(mock.readModel).toHaveBeenLastCalledWith('work')
    expect(mock.writeModel).not.toHaveBeenCalled()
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
