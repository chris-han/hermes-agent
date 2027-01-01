import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $currentModel, $currentProvider, setCurrentModel, setCurrentProvider } from '@/store/session'

import { applyRuntimeInfo } from './utils'

describe('applyStoredSessionPreviewRuntimeInfo does not persist the preview', () => {
  beforeEach(() => {
    localStorage.clear()
    setCurrentModel('user-pick')
    setCurrentProvider('anthropic')
  })

  afterEach(() => {
    localStorage.clear()
  })

  it('hydrates and clears signed Workspace runtime model metadata without changing preferences', () => {
    const hydrated = applyRuntimeInfo({ model: 'signed-model', provider: 'signed-provider', workspace_model_read_only: true })
    expect(hydrated).toMatchObject({ model: 'signed-model', provider: 'signed-provider' })
    expect($currentModel.get()).toBe('signed-model')
    expect($currentProvider.get()).toBe('signed-provider')
    expect(applyRuntimeInfo({ model: '', provider: '', workspace_model_read_only: true })).toMatchObject({ model: '', provider: '' })
    expect($currentModel.get()).toBe('')
    expect($currentProvider.get()).toBe('')
    expect(localStorage.getItem('hermes.desktop.composer.model')).toBe('user-pick')
    expect(localStorage.getItem('hermes.desktop.composer.provider')).toBe('anthropic')
  })
})
