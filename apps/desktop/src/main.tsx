import './styles.css'
// Side-effect: reports in-flight turns to the main process for the quit guard.
import './store/active-work'
// Side-effect: mirrors the machine's AC/battery state for poll demotion.
import './store/power'
// Side-effect: applies the persisted window translucency on load.
import './store/translucency'
// Side-effect: applies the persisted user-bubble transparency on load.
import './store/user-bubble-transparency'
// Side-effect: restores chat typography before the first conversation paints.
import './store/chat-text-scale'
// Side-effect: mirrors the keep-awake mode to main and listens for main's
// one-time keep-awake offer. Settings loads lazily, too late for the offer.
import './store/keep-awake'
// Dev-only render/state churn counters. MUST precede the `react-dom` import
// below: react-dom captures the devtools hook at module init, so bippy has to
// install during THIS import's evaluation or every commit goes unseen
// (verified — a late install reports renderers=0, commits=0). `vite.config.ts`
// aliases this specifier to a no-op module for non-dev builds, so neither the
// counters nor bippy reach a shipped renderer.
import '@/debug/dev-only'

import { createRoot } from 'react-dom/client'
import { HashRouter } from 'react-router'
import { loadWorkspaceOperations } from 'virtual:semantier-workspace-operations'
import { loadWorkspaceGeo } from 'virtual:semantier-workspace-geo'
import { loadWorkspaceTender } from 'virtual:semantier-workspace-tender'

import App from './app'
import { NATIVE_OPERATIONS_ROUTE, ROUTES_AREA, SIDEBAR_NAV_AREA } from './app/routes'
import { NativeGeoWorkspaceRoute } from './app/geo/native-geo-workspace-route'
import { NativeTenderWorkspaceRoute } from './app/tender/native-tender-workspace-route'
import { RootErrorBoundary } from './components/error-boundary'
import { captureDeliveryIntent, openSource, revealTaskPane } from './components/pane-shell/reveal-task-pane'
import { createTaskPanes } from './components/pane-shell/task-panes'
import { SemantierFeedbackHost } from './components/semantier-feedback'
import { WindowCloseChoiceHost } from './components/window-close-choice'
import {registry} from './contrib/registry'
import { installClipboardShim } from './lib/clipboard'
import { installRendererAnimationPauseState } from './lib/renderer-loop-pause'
import { installSelectionCopyColorGuard } from './lib/selection-copy-colors'
import { installRendererHost } from './renderer-host'
import { DesktopRendererProviders } from './renderer-root'
import { hostedProjectAccess } from './store/hosted-projects'

if (window.hermesDesktop?.semantierUi) {
  document.documentElement.dataset.nativeDesktop = 'true'

  const workspaceTaskPanes = createTaskPanes()
  workspaceTaskPanes.bind(revealTaskPane, captureDeliveryIntent)
  workspaceTaskPanes.bindHostedProjectAccess(hostedProjectAccess)
  document.getElementById('root')?.addEventListener('click', openSource, true)
  installRendererHost({
    ...window.hermesDesktop,
    workspaceTaskPanes,
    nativeWorkspaceOperations: loadWorkspaceOperations,
    operationsPreview: { mode: 'native-local', path: NATIVE_OPERATIONS_ROUTE, workspaces: [] },
    workspaceRoutePaths: new Set([NATIVE_OPERATIONS_ROUTE]),
  })
  if (loadWorkspaceGeo) {registry.registerMany([
    {id:'native-canonical-geo-route',area:ROUTES_AREA,data:{path:'/geo'},render:()=> <NativeGeoWorkspaceRoute/>},
    {id:'native-canonical-geo-nav',area:SIDEBAR_NAV_AREA,data:{path:'/geo',label:'GEO',icon:'globe'}}
  ])}
  if(loadWorkspaceTender) {registry.registerMany([
    {id:'native-canonical-tender-route',area:ROUTES_AREA,data:{path:'/tender-case-review'},render:()=> <NativeTenderWorkspaceRoute/>},
    {id:'native-canonical-tender-nav',area:SIDEBAR_NAV_AREA,data:{path:'/tender-case-review',label:'Tender Law',icon:'law'}}
  ])}
}

installClipboardShim()
// Chromium serializes selection copies (Cmd+C, right-click Copy) with the
// theme's computed colors inlined; without this guard a dark-theme selection
// pastes as near-white text into light-background targets.
installSelectionCopyColorGuard()

// The perf probe ships in dev, and in a production build ONLY when explicitly
// opted in (VITE_PERF_PROBE=1) — this lets the perf harness measure a real,
// minified production renderer for representative absolute numbers. Normal
// `npm run build` leaves the flag unset, so the probe never reaches users.
if (import.meta.env.MODE !== 'production' || import.meta.env.VITE_PERF_PROBE === '1') {
  import('./app/chat/perf-probe')
}

const winParam = new URLSearchParams(window.location.search).get('win')

if (winParam === 'hud') {
  document.title = 'Semantier HUD'
}

// The `?win=` kinds whose Electron window is `transparent: true` and so paints
// nothing but its own surface over the user's desktop. `secondary` (a session
// window) and `browser` are ordinary opaque windows and are deliberately not
// in here. index.html's pre-paint script skips exactly this list — keep the
// two in step.
const TRANSPARENT_WINDOWS = new Set(['hud', 'overlay', 'quick', 'wake'])

// Each transparent root used to force its host layers see-through when it
// MOUNTED. That is far too late: `styles.css` above paints the theme's opaque
// `--background` as soon as it lands, and the root behind it is a dynamic
// import — a couple of seconds of module fetches under the dev server. The gap
// rendered as a full-screen near-white rectangle. Claim it here instead, in the
// same task as the stylesheet, so no window ever paints a background it does
// not want.
if (winParam && TRANSPARENT_WINDOWS.has(winParam)) {
  const transparent = document.createElement('style')

  transparent.textContent = 'html,body,#root{background:transparent !important;}'
  document.head.appendChild(transparent)
}

if (winParam === 'overlay') {
  void import('./app/pet-overlay/overlay-root').then(({ mountPetOverlay }) => mountPetOverlay())
} else if (winParam === 'quick') {
  void import('./app/quick-entry/quick-entry-root').then(({ mountQuickEntry }) => mountQuickEntry())
} else if (winParam === 'wake') {
  void import('./app/wake-indicator/wake-indicator-root').then(({ mountWakeIndicator }) => mountWakeIndicator())
} else {
  // CSS animations do not inherit Chromium's JS-loop pause policy. Mirror the
  // main window's visibility state to :root so decorative infinite
  // animations stop producing frames when nobody can see them.
  installRendererAnimationPauseState()

  createRoot(document.getElementById('root')!).render(
    <DesktopRendererProviders>
      {/* useTransitions={false}: react-router v7's HashRouter wraps every
          route state update in React.startTransition() by default. In
          React 19's concurrent renderer, transitions are non-urgent — React
          can yield mid-render and resume later. When the app is under load
          (streaming token deltas, gateway events, store updates), those
          higher-priority updates keep interrupting the transition, starving
          the route change commit. The session sidebar highlight + main pane
          both freeze for seconds despite the main thread being free.
          Disabling transitions makes navigate() commit at default priority. */}
      <HashRouter useTransitions={false}>
        <WindowCloseChoiceHost />
        <SemantierFeedbackHost />
        <RootErrorBoundary>
          <App />
        </RootErrorBoundary>
      </HashRouter>
    </DesktopRendererProviders>
  )
}
