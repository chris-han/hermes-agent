export interface PreviewPopupCreated {
  parentTabId: string
  popupId: string
  url: string
}

export interface PreviewPopupState {
  popupId: string
  url: string
  title: string
  loading: boolean
  back: boolean
  forward: boolean
}

export interface PreviewPopupBounds {
  x: number
  y: number
  width: number
  height: number
  visible: boolean
}

export type PreviewPopupCommand =
  | { action: 'claim' | 'close' | 'back' | 'forward' | 'reload' | 'devtools'; popupId: string }
  | { action: 'navigate'; popupId: string; url: string }

export interface PreviewPopupApi {
  register: (guestId: number, tabId: string, workspace?: { origin: string; partition: string }) => Promise<boolean>
  unregister: (guestId: number) => Promise<void>
  command: (command: PreviewPopupCommand) => Promise<void>
  bounds: (popupId: string, bounds: PreviewPopupBounds) => void
  onCreated: (callback: (event: PreviewPopupCreated) => void) => () => void
  onState: (callback: (state: PreviewPopupState) => void) => () => void
  onClosed: (callback: (popupId: string) => void) => () => void
}
