import { useCallback } from 'react'

export function useTenderApi(cloudOrigin, managed, session) {
  return useCallback((path, options = {}) => {
    if (!cloudOrigin) return Promise.reject(new Error('Select Semantier Cloud in Core Chat to open Tender Workbench.'))
    const operation = '/api/plugins/tender_journey' + path
    return window.hermesDesktop.workspace.tenderReview(cloudOrigin,
      managed && session ? operation + '?session_ref=' + encodeURIComponent(session) : operation,
      options.method || 'GET', options.body)
  }, [cloudOrigin, managed, session])
}
