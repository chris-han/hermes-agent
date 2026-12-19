import { useCallback } from 'react'

export function useTenderApi(cloudOrigin, managed, session) {
  return useCallback((path, options = {}) => {
    if (!cloudOrigin) return Promise.reject(new Error('Select Semantier Cloud in Core Chat to open Tender Workbench.'))
    const operation = new URL('/api/plugins/tender_journey' + path, cloudOrigin)
    if (managed && session) operation.searchParams.set('session_ref', session)
    return window.hermesDesktop.workspace.tenderReview(cloudOrigin,
      operation.pathname + operation.search, options.method || 'GET', options.body)
  }, [cloudOrigin, managed, session])
}
