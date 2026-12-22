import { atom } from 'nanostores'

/** Shell status and loading activity exposed to a hosted workbench route. */
export interface WorkbenchChrome {
  beginLoading: () => () => void
  header: HTMLDivElement | null
  status: HTMLDivElement | null
}

// The build request, renderer import and layout can overlap. Each owner
// releases only its own activity, including on cancellation and route exit.
export const $workbenchLoads = atom(0)

function beginLoading() {
  $workbenchLoads.set($workbenchLoads.get() + 1)
  let finished = false

  return () => {
    if (finished) {return}
    finished = true
    $workbenchLoads.set($workbenchLoads.get() - 1)
  }
}

export const $workbenchChrome = atom<WorkbenchChrome>({
  beginLoading,
  header: null,
  status: null,
})

export function setWorkbenchStatus(status: HTMLDivElement | null) {
  const current = $workbenchChrome.get()

  if (current.status !== status) {$workbenchChrome.set({ ...current, status })}
}
