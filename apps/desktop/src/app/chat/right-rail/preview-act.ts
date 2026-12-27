/**
 * PREVIEW ACT — performs the agent's interactions inside the preview pane's
 * guest page, so `drive_preview` drives whatever web app is open in the in-app
 * browser.
 *
 * The guest page is out-of-process; nothing here can touch its DOM directly.
 * Two separate channels reach it, and the split matters:
 *
 *   - `executeJavaScript` injects the engine SOURCE (see
 *     lib/preview-act/act-in-page.ts's self-containment contract) to RESOLVE
 *     and READ — turn 'btn-sign-in' into a node, measure it, inventory the
 *     page. It is parked on a window global alongside the book of handles so
 *     they survive between calls, and it vanishes with the page, so a
 *     navigation retires them and the engine reports that instead of acting on
 *     the wrong node.
 *   - `sendInputEvent` (preview-drive.ts) does the ACTING, as real Chromium
 *     input. Script can only dispatch synthetic events, which the page can tell
 *     apart and which never move the browser's own hover or focus target.
 *
 * Panes with no input channel — a remote HTML preview — fall back to the
 * engine's synthetic events, which is worse but still works.
 *
 * A mutating action settles briefly and returns a fresh inventory, so the
 * click → re-read → click loop costs one round trip instead of two.
 *
 * Dynamic-imported by the gateway event handler so the engine payload stays
 * out of the boot path.
 */

import { actEngineSource, type PreviewActAction, type PreviewActResult } from '@/lib/preview-act/act-in-page'
import { watchInPage } from '@/lib/preview-act/watch-in-page'
import { captureHostedProject, readHostedProjectFileSelection, selectHostedFile } from '@/store/hosted-projects'
import { ownerIdentity, type PreviewOwner } from '@/store/preview-ownership'

import {
  clearCharsBack,
  clickAt,
  glideTo,
  pointerPlaced,
  pressKey,
  selectAll,
  typeText,
  wheelBy
} from './preview-drive'
import { activePreviewInput, type PreviewInputHandle } from './preview-input'
import { activePreviewNav, type PreviewNavHandle } from './preview-nav'
import { activePreviewBinding, bindingStatus, type PreviewBinding } from './preview-reader'
import { activePreviewFrameRunner, activePreviewScriptRunner, type PreviewFrameRunner, type PreviewScriptRunner } from './preview-script-runner'
import { compareWordDraftWitness, type NativeDraftInspection, nativeWordDraftScript, parseWordDraftWitness, wordDraftUploadName, wordDraftWitnessDigest } from './preview-word-draft-witness'
import { encodeWordBytes, preparePinnedWordInput, resolveWordInputPin, validWordInputRequest, wordInputScript } from './preview-word-import'

/** Verbs the pane owns; a guest page cannot drive its own history. */
const NAV_ACTIONS: readonly (keyof PreviewNavHandle)[] = ['back', 'forward', 'reload']

/** How long a click/type is given to land before the page is re-inventoried.
 *  Long enough for a framework re-render, short enough not to stall the turn.
 *  A render that misses this window is not lost — the NEXT action re-reads the
 *  page anyway, so the cost of being early is a slightly stale inventory, not a
 *  wrong one. That trade is worth several hundred ms on every single step. */
const SETTLE_MS = 220

/** Let a focus/click-triggered re-render COMMIT before aiming a select-all at
 *  the field. The whole bug is that select-all fired against the node the
 *  re-render was about to replace, so its selection died and typing appended.
 *  Short on purpose — the verify + backspace fallback below catches a render
 *  that outlives this window. */
const TYPE_RENDER_SETTLE_MS = 120

/** How many deterministic backspace-clear passes before giving up instead of
 *  typing into a field we could not empty. Bounded so a pathological page
 *  cannot stall the turn. */
const TYPE_CLEAR_ATTEMPTS = 2

const TYPE_FAILED_CLEAR =
  'The field kept refilling while it was being cleared, so nothing was typed — ' +
  'typing would only append to its old value. Click it again and retype, or set the value directly.'

const waitMs = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))

/** Cap on one round trip into the guest page. A click that starts a navigation
 *  tears the document down mid-settle, so the injected promise dies with it and
 *  `executeJavaScript` never settles — without this the tool eats its whole
 *  45s bridge deadline for what was actually a successful click. */
const ACT_TIMEOUT_MS = 8_000

/** Verbs that get the look-then-act treatment: locate the target, walk the
 *  pointer there, then send real input. Actions with no single target (scroll,
 *  elements) are absent and skip it. */
const DRIVEN: readonly string[] = ['click', 'hover', 'press', 'type']

/** Verbs that put the mouse button down, and so are the only ones the pointerdown
 *  witness can speak to. `press` and `hover` never click, so demanding a witness
 *  from them would report every one of them as a failure. */
const CLICKS: readonly string[] = ['click', 'type']

const NOTHING_OPEN = 'No live page is open in the in-app browser — open one with open_preview first.'

const NAVIGATED =
  'The page stopped answering right after — it is probably navigating. Call elements to see where you landed.'

/** Locate never returned, so the pointer was not sent. That is not a
 *  navigation: nothing this action did could have moved the page. */
const UNANSWERED =
  'The page did not answer in time, so no input was sent. Call elements to see whether it is still the same page.'

/** A fingerprint of the overlay's source, so the guest page can tell that the
 *  code it is running has changed underneath it.
 *
 *  It needs one because the overlay memoizes its own chrome: the cursor, the
 *  lock frame and the scan line are built ONCE per page and then reused, so an
 *  edit to any of their styles lands in the injected source, gets injected, and
 *  changes nothing — the layers it would have styled were built by the previous
 *  version and are still on the page. In dev that reads as "HMR didn't pick up
 *  my CSS"; in production it is a long-lived tab pinned to whichever build first
 *  touched it, across an app upgrade.
 *
 *  Content-addressed rather than a length or a version literal: the change that
 *  exposed this was one hex colour for another, which is byte-for-byte the same
 *  length, and a hand-maintained version is a step someone forgets. */
const WATCH_TAG = (() => {
  const source = watchInPage.toString()
  let hash = 5381

  for (let i = 0; i < source.length; i++) {
    hash = ((hash << 5) + hash + source.charCodeAt(i)) | 0
  }

  return hash
})()

/** Injected once per page: the engine, the overlay, and the two helpers every
 *  script below shares. Idempotent — re-running it on a live page is a no-op. */
const preamble = () => `  var w = window;
  // Reassigned on every trip rather than cached behind a guard: the source is in
  // this payload either way, so the guard saved nothing and pinned a long-lived
  // tab to whichever build first touched it. The holder is the exception — it
  // carries the aimed element from the locate trip to the act trip.
  w.__hermesActHolder = w.__hermesActHolder || {};
  w.__hermesAct = ${actEngineSource()};
  w.__hermesWatch_fn = (${watchInPage.toString()});
  w.__hermesWatchTag = ${WATCH_TAG};
  var holder = w.__hermesActHolder;
  var act = function (a) { return w.__hermesAct(document, holder, a); };
  var watch = function (stage, label) {
    try { w.__hermesWatch_fn(document, holder, stage, label); } catch (err) {}
  };
  var wait = function (ms) { return new Promise(function (resolve) { setTimeout(resolve, ms); }); };
  // Sit out a smooth scroll so the pointer is aimed at a target that has stopped
  // moving. A scroll that never started fires no scrollend, so only wait on one
  // we can actually see happening; capture catches nested scrollers, whose
  // scrollend does not bubble.
  var restAfterScroll = function () {
    return new Promise(function (resolve) {
      var sc = document.scrollingElement || document.documentElement;
      var x0 = sc ? sc.scrollLeft : 0;
      var y0 = sc ? sc.scrollTop : 0;
      requestAnimationFrame(function () {
        if (!sc || (sc.scrollLeft === x0 && sc.scrollTop === y0)) { return resolve(); }
        var done = false;
        var finish = function () {
          if (done) { return; }
          done = true;
          document.removeEventListener('scrollend', finish, true);
          clearTimeout(timer);
          resolve();
        };
        var timer = setTimeout(finish, 350);
        document.addEventListener('scrollend', finish, true);
      });
    });
  };`

/** Bring the target on screen, mark it, and report where it came to rest. */
function buildLocateScript(action: PreviewActAction, focus: boolean): string {
  const locate = { focus, kind: 'locate', ref: action.ref, selector: action.selector }

  return `(function () {
${preamble()}
  var locate = ${JSON.stringify(locate)};
  var found = act(locate);
  if (!found.success) { return Promise.resolve(JSON.stringify(found)); }
  watch('aim');
  // Arm a witness for the real input that is about to arrive. Without it a
  // click that never reached the page is indistinguishable from one the page
  // ignored, and the agent would report success either way.
  w.__hermesHit = null;
  document.addEventListener('pointerdown', function (e) {
    w.__hermesHit = { tag: e.target ? e.target.tagName : '?', trusted: e.isTrusted === true };
  }, { capture: true, once: true });
  // Measure again once the scroll has stopped: real input is aimed at a fixed
  // viewport coordinate, so it has to be where the target ENDS UP.
  return restAfterScroll().then(function () {
    var settled = act(locate);
    var best = settled.success ? settled : found;
    var at = best.point;
    // Last line of defence before the pointer is sent somewhere real. An element
    // that is still outside the viewport after we scrolled to it is hidden, not
    // placed, and aiming at it would drive the cursor off into a corner and
    // click whatever happens to be under that coordinate.
    if (at && (at.x < 0 || at.y < 0 || at.x > window.innerWidth || at.y > window.innerHeight)) {
      return JSON.stringify({
        error: 'That element is still off-screen after scrolling to it, so it is hidden rather than clickable. Call elements again for what is really on the page.',
        success: false
      });
    }
    return JSON.stringify(best);
  });
})()`
}

/** After the locate click: the located editable must itself be
 *  document.activeElement. A click that only mounts the editor leaves focus
 *  on body, and the characters that follow would be page input. */
function buildFocusProbeScript(): string {
  return `(function () {
${preamble()}
  // hermes-focus-probe
  var aimed = holder.aimed;
  var active = document.activeElement;
  var tag = aimed && aimed.tagName ? aimed.tagName : '';
  var editable = !!(aimed && (aimed.isContentEditable === true || tag === 'INPUT' || tag === 'TEXTAREA'));
  var focused = editable && active === aimed;
  return Promise.resolve(JSON.stringify({
    focused: focused,
    success: true,
    tag: active && active.tagName ? active.tagName : ''
  }));
})()`
}

/** Put up a mark that outlives the action that made it. Every other cue on the
 *  overlay retires on a timer, which is right for narrating a click and no use
 *  at all for holding a finding on screen while the agent keeps working. */
function buildPinScript(action: PreviewActAction, label: string): string {
  const locate = { kind: 'locate', ref: action.ref, selector: action.selector }

  return `(function () {
${preamble()}
  var found = act(${JSON.stringify(locate)});
  if (!found.success) { return JSON.stringify(found); }
  watch('pin', ${JSON.stringify(label)});
  return JSON.stringify({ acted: 'pinned ' + String(found.acted || 'it').replace(/^looking at /, ''), success: true });
})()`
}

/** Freeze the whole visible field as marks. Needs a fresh inventory first, so
 *  the overlay has both the field to draw and the refs to number it by. */
function buildHoldScript(): string {
  return `(function () {
${preamble()}
  var found = act({ kind: 'elements' });
  if (!found.success) { return JSON.stringify(found); }
  watch('hold');
  found.acted = 'held the field';
  return JSON.stringify(found);
})()`
}

/** Rattle through the field one box at a time. Needs a fresh inventory for the
 *  overlay to pick from, and nothing else — the page is never touched. */
function buildStrobeScript(): string {
  return `(function () {
${preamble()}
  var found = act({ kind: 'elements' });
  if (!found.success) { return JSON.stringify(found); }
  watch('strobe');
  found.acted = 'strobed the field';
  return JSON.stringify(found);
})()`
}

/** Take one mark down, or — with nothing to aim at — all of them. */
function buildUnpinScript(action: PreviewActAction): string {
  const locate = { kind: 'locate', ref: action.ref, selector: action.selector }
  const one = !!(action.ref || action.selector)

  return `(function () {
${preamble()}
${
  one
    ? `  var found = act(${JSON.stringify(locate)});
  if (!found.success) { return JSON.stringify(found); }
  var gone = 'unpinned ' + String(found.acted || 'it').replace(/^looking at /, '');`
    : `  holder.aimed = null;
  var gone = 'cleared every pin';`
}
  watch('unpin');
  return JSON.stringify({ acted: gone, success: true });
})()`
}

/** Mark the hit, let the page react, and hand back a fresh inventory. */
function buildFinishScript(settleMs: number): string {
  return `(function () {
${preamble()}
  watch('strike');
  return wait(${settleMs}).then(function () {
    // A rescan that throws must still answer — an unresolved promise here costs
    // the whole bridge deadline.
    try {
      var out = act({ kind: 'elements' });
      watch('sweep');
      out.hit = w.__hermesHit || null;
      return JSON.stringify(out);
    } catch (err) {
      return JSON.stringify({ note: 'The page changed before it could be re-read: ' + err, success: true });
    }
  });
})()`
}

/** The no-real-input fallback: the engine both acts and reads, in one trip.
 *  Both reads mark the field — the explicit `elements` call and the re-read
 *  every other verb does on its way out — so the page is marked after every
 *  single action rather than only when the agent asks for an inventory outright.
 *  They mark it differently, though, and the difference is what each one MEANS:
 *  an outright `elements` is the agent reading the whole page, which is the
 *  moment worth showing, so it strobes. The re-read after a click is
 *  housekeeping, and strobing there would put five seconds of noise between
 *  every step of a task, so it sweeps. The two never collide: an `elements` call
 *  settles in 0ms and returns before the re-read. */
function buildScriptedScript(action: PreviewActAction, settleMs: number): string {
  return `(function () {
${preamble()}
  var result = act(${JSON.stringify(action)});
  ${action.kind === 'elements' ? "if (result.success) { watch('strobe'); }" : ''}
  if (!result.success || ${settleMs} <= 0) { return Promise.resolve(JSON.stringify(result)); }
  return wait(${settleMs}).then(function () {
    try {
      var after = act({ kind: 'elements' });
      watch('sweep');
      // One or the other, never both: a re-read answers with the whole
      // inventory only when it is the first look at this page.
      result.elements = after.elements;
      result.delta = after.delta;
      result.url = after.url;
      result.title = after.title;
    } catch (err) {
      result.note = 'The page changed before it could be re-read: ' + err;
    }
    return JSON.stringify(result);
  });
})()`
}

/** Report what is focused and would receive keystrokes: its text length and
 *  whether it is a selection-bearing text control (real INPUT/TEXTAREA). Read
 *  AFTER the click so it reflects the node the click's re-render actually left
 *  in place, not the pre-render one. Standalone (no preamble/engine) because it
 *  only reads `document.activeElement`, which is exactly who receives keys. */
function buildFieldStateScript(): string {
  return `(function () {
    try {
      var el = document.activeElement;
      if (!el) { return JSON.stringify({ success: true, field: false, len: -1 }); }
      var value = '';
      var hasStart = false;
      try {
        if (el.value !== undefined) { value = String(el.value || ''); }
        else if (el.isContentEditable) { value = el.textContent || ''; }
      } catch (e) {}
      try { hasStart = typeof el.selectionStart === 'number'; } catch (e) {}
      return JSON.stringify({
        success: true,
        field: hasStart && value.length >= 0,
        len: value.length
      });
    } catch (err) {
      return JSON.stringify({ success: false });
    }
  })()`
}

/** True selection-bearing field state, or 'unknown' when it is not readable
 *  (focus elsewhere, or a control with no value/selection API). */
type FieldState = { ok: false } | { ok: true; field: false } | { ok: true; field: true; len: number }

async function readField(run: PreviewScriptRunner): Promise<FieldState> {
  const trip = await runJson(run, buildFieldStateScript())

  if (trip.kind !== 'answered' || !trip.result.success) {
    return { ok: false }
  }

  const r = trip.result as unknown as { field: boolean; len: number }

  return r.field ? { ok: true, field: true, len: r.len } : { ok: true, field: false }
}

/** Replace the focused field's whole value with `text`. Returns an error string
 *  if the field could not be cleared, so the caller can FAIL rather than let
 *  typing append to stale content. */
async function replaceExisting(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  signal?: AbortSignal
): Promise<{ error?: string; typed: number }> {
  // (a) Settle after the focus click: let the controlled input's re-render
  //     finish mounting/rebuilding its node before we try to select that node.
  await waitMs(TYPE_RENDER_SETTLE_MS)

  for (let backspaced = 0; backspaced <= TYPE_CLEAR_ATTEMPTS; backspaced++) {
    await selectAll(input)

    const state = await readField(run)

    // Can't confirm the field (or it isn't a selection-bearing text control):
    // trust select-all the way the pre-verification driver did and type.
    if (!state.ok || !state.field) {
      break
    }

    // selectAll worked — nothing is left to type over.
    if (state.len === 0) {
      break
    }

    // selectAll is confirmed NOT working (its selection was lost to a re-render
    // that reset/replaced the node, or never landed). Give up only after every
    // deterministic clear has also failed.
    if (backspaced === TYPE_CLEAR_ATTEMPTS) {
      return { error: TYPE_FAILED_CLEAR, typed: 0 }
    }

    // (b) Clear without relying on a selection: End parks the caret at the
    //     tail, then one Backspace per remaining character.
    await clearCharsBack(input, state.len)
  }

  return { typed: await typeText(input, text, signal) }
}

/** Set a focused field's value directly through its own DOM setter — no
 *  keystrokes. This is the fallback for inputs a money/number/date mask makes
 *  hostile to real typing: the mask keeps re-applying its own formatting, so
 *  select-all and even End+Backspace never produce an empty field. Assigning
 *  through the native prototype setter (as the scripted engine does) commits
 *  the value in a way controlled React inputs accept, then dispatches input +
 *  change so the page records it. */
function buildDirectSetScript(text: string): string {
  return `(function () {
    try {
      var el = document.activeElement;
      if (!el) { return JSON.stringify({ success: false, error: 'no focused field' }); }
      var setVal = null;
      if (el.tagName === 'TEXTAREA') { setVal = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value').set; }
      else if (el.tagName === 'INPUT') { setVal = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set; }
      if (setVal) { setVal.call(el, ${JSON.stringify(text)}); }
      else if ('value' in el) { el.value = ${JSON.stringify(text)}; }
      else if (el.isContentEditable) { el.textContent = ${JSON.stringify(text)}; }
      else { return JSON.stringify({ success: false, error: 'not a text field' }); }
      el.dispatchEvent(new Event('input', { bubbles: true }));
      el.dispatchEvent(new Event('change', { bubbles: true }));
      return JSON.stringify({ success: true });
    } catch (err) {
      return JSON.stringify({ success: false, error: String(err) });
    }
  })()`
}

/** Type into the focused field, and if real keystrokes could not clear a
 *  masked/hostile input (money, date, number masks that keep re-formatting),
 *  fall back to setting the value directly through the DOM. Returns null on
 *  success or a clear error. */
async function setFocusedField(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  text: string,
  signal?: AbortSignal
): Promise<{ error?: string; typed: number }> {
  const cleared = await replaceExisting(run, input, text, signal)

  // Real keystrokes cleared it and typed fine — no fallback needed.
  if (!cleared.error) {
    return { typed: cleared.typed }
  }

  // Real keystrokes could not empty the field (a mask keeps refilling it).
  // Fall back to a direct DOM value-set, which bypasses the mask.
  const trip = await runJson(run, buildDirectSetScript(text))

  if (trip.kind !== 'answered') {
    return { error: cleared.error, typed: 0 }
  }

  return trip.result.success ? { typed: 0 } : { error: cleared.error, typed: 0 }
}

/** The outcome of one round trip into the page. `silent` is its own case on
 *  purpose: a page that stops answering mid-action is navigating, whereas one
 *  that answers with nothing is broken, and the agent needs to hear the
 *  difference. */
type Trip = { error: string; kind: 'failed' } | { kind: 'answered'; result: PreviewActResult } | { kind: 'silent' }

async function runJson(run: PreviewScriptRunner, code: string): Promise<Trip> {
  // Pages such as Trendyol replace Promise with ZoneAwarePromise. Electron
  // awaits native promises only, otherwise IPC clones the thenable's state.
  // An async function adopts it into a native promise without changing the page.
  const raw = await Promise.race([
    Promise.resolve().then(() => run(`(async () => (${code}))()`)).catch((error: unknown) => new Error(String(error))),
    new Promise<undefined>(resolve => setTimeout(resolve, ACT_TIMEOUT_MS))
  ])

  if (raw === undefined) {
    return { kind: 'silent' }
  }

  if (raw instanceof Error) {
    return { error: 'The page rejected the action: ' + raw.message, kind: 'failed' }
  }

  if (typeof raw !== 'string' || !raw) {
    return { error: 'The page did not answer the action.', kind: 'failed' }
  }

  return { kind: 'answered', result: JSON.parse(raw) as PreviewActResult }
}

/** A single character is text. Named keys (Enter, Escape, ArrowDown) are not. */
function isPrintableKey(key: string): boolean {
  return key.length === 1
}

/** body/html, or a tag we never learned — a printable key there is a page
 *  shortcut, not text entry. */
function isPageRoot(tag: string | undefined): boolean {
  const normalized = (tag || '').toUpperCase()

  return !normalized || normalized === 'BODY' || normalized === 'HTML'
}

/** The loop stopped because the tool timed out or the turn was interrupted.
 *  Say how much landed so the agent does not assume the whole string did. */
function stoppedType(signal: AbortSignal, typed: number, total: number): PreviewActResult {
  const reason = signal.reason === 'timeout' ? 'timed out' : 'was interrupted'

  return {
    error: `Typing stopped after ${typed} of ${total} characters because the action ${reason}.`,
    success: false
  }
}

/** Past tense of the verb the agent asked for, against what it actually hit. */
function describeDone(action: PreviewActAction, target: string): string {
  if (action.kind === 'type') {
    return 'typed into ' + target + (action.submit ? ' and submitted' : '')
  }

  if (action.kind === 'press') {
    return 'pressed ' + (action.key || '') + ' on ' + target
  }

  if (action.kind === 'hover') {
    return 'hovered over ' + target
  }

  return 'clicked ' + target
}

/** Look at the target, walk the pointer over, and act on it for real. */
async function driveAction(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  action: PreviewActAction,
  signal?: AbortSignal,
  mapFramePoint?: (point: { x: number; y: number }) => Promise<{ visible: boolean; x: number; y: number }>,
  verifyDelivery?: () => void
): Promise<PreviewActResult> {
  // A key press must not be preceded by a click — that would activate the
  // control rather than type into it — so the page hands it focus instead.
  const trip = await runJson(run, buildLocateScript(action, action.kind === 'press'))

  if (trip.kind === 'failed') {
    return { error: trip.error, success: false }
  }

  // Silence after the pointer has been sent can be a navigation tearing the
  // document down. Silence here is earlier: locate never returned, so no
  // input was sent.
  if (trip.kind === 'silent') {
    return { error: UNANSWERED, success: false }
  }

  const found = trip.result

  if (!found.success) {
    return found
  }

  if (!found.point) {
    return { error: 'Could not work out where that element is on screen.', success: false }
  }

  let point = found.point

  if (mapFramePoint) {
    const mapped = await mapFramePoint(point)

    if (!mapped.visible) {return { success: false, error: 'Frame target is hidden or obscured; no input was sent.' }}
    point = mapped
  }

  await glideTo(input, point)

  if (mapFramePoint) {
    const mapped = await mapFramePoint(found.point)

    if (!mapped.visible || Math.abs(mapped.x - point.x) > 1 || Math.abs(mapped.y - point.y) > 1) {
      return { success: false, error: 'Frame target moved or became hidden; no input was sent.' }
    }
  }

  if (action.kind === 'click') {
    await clickAt(input)
  } else if (action.kind === 'type') {
    const text = action.text ?? ''

    if (found.typable === false) {
      return {
        error: `${String(found.acted || 'That').replace(/^looking at /, '')} is not a text field, so typing into it would only select the text under the pointer. Click it if it opens one, then type into that.`,
        success: false
      }
    }

    if (signal?.aborted) {
      return stoppedType(signal, 0, text.length)
    }

    await input.focus()
    await clickAt(input)

    if (signal?.aborted) {
      return stoppedType(signal, 0, text.length)
    }

    // The click is what is supposed to move DOM focus. webContents focus is
    // not that — refuse unless the located editable is now activeElement,
    // before select-all or any character.
    const probe = await runJson(run, buildFocusProbeScript())
    const focused = probe.kind === 'answered' && (probe.result as { focused?: boolean }).focused === true

    if (!focused) {
      const active =
        probe.kind === 'answered' ? String((probe.result as { tag?: string }).tag || 'the page') : 'the page'

      return {
        error: `target is not focused (${active}); nothing typed`,
        success: false
      }
    }

    if (signal?.aborted) {
      return stoppedType(signal, 0, text.length)
    }

    // Select-and-replace the field's existing value. This is the one spot that
    // survives a controlled React input re-rendering on focus/click: settle
    // first, verify the select actually cleared the field, and if the page
    // threw the selection away we empty it with End+Backspace instead of
    // typing over — never append to stale content. If real keystrokes cannot
    // clear a masked field at all (money/date/number masks keep refilling it),
    // fall back to setting the value directly through the DOM.
    const outcome = await setFocusedField(run, input, text, signal)

    if (outcome.error) {
      return { error: outcome.error, success: false }
    }

    if (signal?.aborted) {
      return stoppedType(signal, outcome.typed, text.length)
    }

    if (action.submit) {
      await pressKey(input, 'Enter')
    }
  } else if (action.kind === 'press') {
    const key = action.key || 'Enter'

    if (isPrintableKey(key) && action.allowShortcut !== true && isPageRoot(found.tag)) {
      return {
        error: `Refused to press a printable key on ${found.tag || 'body'}. That would be a page shortcut; pass allowShortcut to opt in.`,
        success: false
      }
    }

    await input.focus()
    await pressKey(input, key)
  }
  // hover is the glide and nothing else — the pointer is already sitting on the
  // target, which is the whole request.

  const target = String(found.acted || '').replace(/^looking at /, '')
  const after = await runJson(run, buildFinishScript(SETTLE_MS))
  verifyDelivery?.()
  const acted = describeDone(action, target)

  // The action itself already happened as real input, so a page that will not
  // answer the read-back is a page that navigated — never a failed click.
  if (after.kind !== 'answered') {
    return { acted, note: NAVIGATED, success: true }
  }

  const { hit, ...result } = after.result as PreviewActResult & { hit?: { tag: string; trusted: boolean } | null }

  // The witness the locate trip armed. No record means the input never reached
  // the document, which the agent must hear about — every other signal here
  // travels on the script channel and would report success regardless.
  if (!hit && CLICKS.indexOf(action.kind) !== -1) {
    return {
      ...result,
      error: 'The pointer input never reached the page, so nothing was ' + acted.split(' ')[0] + '.',
      success: false
    }
  }

  return { ...result, acted, note: hitNote(hit), success: true }
}

/** Flag a click the overlay intercepted, which would otherwise look like a page
 *  that simply ignored it. */
function hitNote(hit?: { tag: string; trusted: boolean } | null): string | undefined {
  return hit && hit.tag === 'HERMES-WATCH' ? 'The action overlay intercepted the click instead of the page.' : undefined
}

/** How far a screenful is, whether there is anywhere to go, and a spot to wheel
 *  over — the renderer cannot see the guest viewport to work any of it out. */
function buildScrollAnchorScript(): string {
  return `(function () {
${preamble()}
  var sc = document.scrollingElement || document.documentElement;
  var track = sc.clientHeight || window.innerHeight;
  return Promise.resolve(JSON.stringify({
    page: Math.round(window.innerHeight * 0.9),
    point: { x: Math.round(window.innerWidth / 2), y: Math.round(track / 2) },
    span: sc.scrollHeight - track,
    success: true
  }));
})()`
}

/** Scroll the page the way a hand does — wheel it. The scripted path calls
 *  `scrollBy`, which moves the page without the page ever seeing an input
 *  event, so scroll-linked headers, reveal animations and infinite-scroll
 *  loaders all stay asleep through a scroll that looked like it happened. */
async function driveScroll(
  run: PreviewScriptRunner,
  input: PreviewInputHandle,
  action: PreviewActAction
): Promise<PreviewActResult> {
  const far = action.amount ?? 0

  const trip = await runJson(run, buildScrollAnchorScript())

  if (trip.kind === 'failed') {
    return { error: trip.error, success: false }
  }

  if (trip.kind === 'silent') {
    return { acted: 'scrolled', note: NAVIGATED, success: true }
  }

  const anchor = trip.result as PreviewActResult & { page?: number; span?: number }

  if (!anchor.span) {
    return { ...anchor, acted: 'scrolled the page', note: 'The page has nothing to scroll — it all fits already.' }
  }

  // A person does not move the mouse to scroll; the wheel turns wherever their
  // hand already is. Only send it somewhere if it has never been anywhere.
  if (!pointerPlaced() && anchor.point) {
    await glideTo(input, anchor.point)
  }

  await wheelBy(input, action.amount ?? anchor.page ?? 600)

  const after = await runJson(run, buildFinishScript(SETTLE_MS))

  if (after.kind !== 'answered') {
    return { acted: 'scrolled the page', note: NAVIGATED, success: true }
  }

  return { ...after.result, acted: 'scrolled the page', success: true }
}

/** Run one action against the page of the ACTIVE tab among those `owner`
 *  (the requesting session's stored id; omitted = the focused session) may
 *  see. `kind` is a bare string: the verb arrives off the wire, and the
 *  history ones never reach the in-page engine. */
function ownerCheckedRunner(raw: ReturnType<typeof activePreviewScriptRunner>, binding: PreviewBinding | undefined, assertPage: () => void) {
  return raw && binding ? (code: string) => {assertPage();

 return raw(code)} : raw
}

function ownerCheckedInput(raw: PreviewInputHandle | null, binding: PreviewBinding | undefined, assertPage: () => void): PreviewInputHandle | null {
  return raw && binding ? {
    focus: () => {assertPage();

 return raw.focus()},
    send: event => {assertPage();

 return raw.send(event)}
  } : raw
}

function isPlainScroll(action: PreviewActAction) {
  return action.kind === 'scroll' && !action.to && !action.ref && !action.selector
}

const FRAME_REF = /^frame:([0-9a-f-]{36}):(.*)$/

function prefixFrameResult(result: PreviewActResult, token: string): PreviewActResult {
  const ref = (value: string) => `frame:${token}:${value}`

  if (result.elements) {result.elements = result.elements.map(item => ({ ...item, ref: ref(item.ref) }))}

  if (result.delta) {
    const delta = result.delta

    if (delta.added) {delta.added = delta.added.map(item => ({ ...item, ref: ref(item.ref) }))}

    if (delta.changed) {delta.changed = delta.changed.map(item => ({ ...item, ref: ref(item.ref) }))}

    if (delta.removed) {delta.removed = delta.removed.map(ref)}

    if (delta.rebound) {delta.rebound = delta.rebound.map(ref)}
  }

  return result
}

async function frameInventory(frames: PreviewFrameRunner, action: PreviewActAction, assertPage: () => void): Promise<PreviewActResult> {
  assertPage()
  const list = await frames.list()
  assertPage()
  const elements: NonNullable<PreviewActResult['elements']> = []
  const rows: NonNullable<PreviewActResult['elements']>[] = []
  let rootResult: PreviewActResult = { success: true }
  const requestedMax = Number.isFinite(action.max) ? Math.floor(action.max!) : 120
  const limit = Math.min(120, Math.max(1, requestedMax))

  for (let i = 0; i < list.length; i++) {
    const trip = await runJson(code => { assertPage();

 return frames.run(list[i].token, code) }, buildScriptedScript({ ...action, full: true, max: limit }, 0))

    assertPage()

    if (trip.kind !== 'answered') {return { success: false, error: trip.kind === 'failed' ? trip.error : UNANSWERED }}

    if (!trip.result.success) {return trip.result}
    const result = i === 0 ? trip.result : prefixFrameResult(trip.result, list[i].token)

    if (i === 0) {rootResult = result}
    rows.push(result.elements || [])
  }

  // A busy outer navigation must not consume the entire inventory budget
  // before any embedded application gets a chance to appear.
  for (let row = 0; elements.length < limit; row++) {
    let found = false

    for (const frameRows of rows) {
      if (frameRows[row]) { elements.push(frameRows[row]); found = true }

      if (elements.length === limit) {break}
    }

    if (!found) {break}
  }

  const result = { ...rootResult, success: true, elements }

  if (elements.length && result.note?.startsWith('No interactive elements found')) {delete result.note}

  return result
}

export async function actOnActivePreview(
  action: Omit<PreviewActAction, 'kind'> & { kind: string; expectedBinding?: PreviewBinding; wordInput?: unknown; wordSource?: unknown; wordInputAuthorized?: boolean; wordInputReceipt?: unknown; wordDraftWitness?: unknown; wordDraftRef?: unknown },
  signal?: AbortSignal,
  owner?: PreviewOwner
): Promise<PreviewActResult> {
  const expectedBinding = action.expectedBinding ?? activePreviewBinding(owner) ?? undefined
  let frameGuard = false

  const assertBoundPage = (afterInput = false) => {
    if ((expectedBinding || frameGuard) && signal?.aborted) { throw new Error('STALE_TARGET') }
    // Only a delivery receipt may tolerate navigation. Input and DOM reads
    // still require the original epoch, owner and guest.
    const code = expectedBinding ? bindingStatus(expectedBinding,afterInput,owner,afterInput) : null

    if (code) { throw new Error(code) }
  }

  assertBoundPage()
  const nav = NAV_ACTIONS.find(verb => verb === action.kind)

  if (nav) {
    const handle = activePreviewNav(owner)

    if (!handle) {
      return { error: NOTHING_OPEN, success: false }
    }

    handle[nav]()

    // Navigation is fire-and-forget through the webview; the new document has
    // its own refs, so the agent has to re-inventory either way.
    return { acted: nav, note: 'Page is loading — call elements to see what is on it.', success: true }
  }

  const run = ownerCheckedRunner(activePreviewScriptRunner(owner), expectedBinding, assertBoundPage)

  if (!run) {
    return { error: NOTHING_OPEN, success: false }
  }

  if(action.kind==='pin_word'){
    const session=ownerIdentity(owner??null).sessionId
    const captured=captureHostedProject()

    if(!action.expectedBinding||!session||!captured){
      return {success:false,code:'WORD_INPUT_AUTHORITY_UNAVAILABLE',error:'Current signed project task required'}
    }

    const assertCurrent=()=>{assertBoundPage();

if(!captured.isCurrent()){throw new Error('STALE_TARGET')}}

    try{
      const pin=await resolveWordInputPin(action.wordSource,session,selectHostedFile,readHostedProjectFileSelection,assertCurrent,signal,
        async bytes=>{wordDraftUploadName((await parseWordDraftWitness(bytes)).title)})

      return {success:true,code:'WORD_INPUT_PIN_READY',word_input:pin,note:'Read-only exact project/file pin; no upload or draft'}
    } catch {
      return {success:false,code:'WORD_ARTIFACT_PIN_MISMATCH',error:'Exact selected project file or task binding unavailable'}
    }
  }

  if(action.kind==='import_word'){
    // No inferred target or legacy/popped-out file resolver. The signed
    // gateway grant and actual named request's stored task own this transfer.
    const session=ownerIdentity(owner??null).sessionId
    const captured=captureHostedProject()
    const value=action.wordInput
    const refuse=(code:string)=>({success:false,code,error:code})

    if(!action.expectedBinding||!action.wordInputAuthorized||typeof action.wordInputReceipt!=='string'||!/^social-draft-[a-f0-9]{64}$/.test(action.wordInputReceipt)||!session||!captured||!validWordInputRequest(value)){
      return refuse('WORD_INPUT_AUTHORITY_UNAVAILABLE')
    }

    const assertCurrent=()=>{
      assertBoundPage()

      if(!captured.isCurrent()){throw new Error('STALE_TARGET')}
    }

    const inspect=await runJson(run,wordInputScript(value.accountName))

    if(inspect.kind!=='answered'){return refuse('NATIVE_WORD_INPUT_UNAVAILABLE')}

    if(!inspect.result.success||inspect.result.code!=='NATIVE_WORD_INPUT_READY'){return inspect.result}
    let pinned:Awaited<ReturnType<typeof preparePinnedWordInput>>

    try{
      pinned=await preparePinnedWordInput(value,session,readHostedProjectFileSelection,assertCurrent,signal)
      assertCurrent()
    } catch {return refuse('WORD_ARTIFACT_PIN_MISMATCH')}

    // An unanswered mutating trip is unknown, never a retry instruction.
    // The fixed guest function independently checks account/route/modal once
    // more before setting the file. It never clicks save or publish.
    try {
      const sourceWitness=await parseWordDraftWitness(pinned.bytes)
      const name=wordDraftUploadName(sourceWitness.title)
      assertCurrent()
      const payload={name,byteLength:pinned.bytes.length,bytesBase64:encodeWordBytes(pinned.bytes)}
      const trip=await runJson(run,wordInputScript(value.accountName,payload))

      if(trip.kind!=='answered'){return refuse('WORD_INPUT_OUTCOME_UNKNOWN')}
      assertBoundPage()

      return trip.result
    } catch {return refuse('WORD_INPUT_OUTCOME_UNKNOWN')}
  }

  if(['verify_word_preview','save_word_draft','observe_word_draft_listing','verify_word_draft_readback','open_word_draft_listing','open_verified_word_draft'].includes(action.kind)){
    const session=ownerIdentity(owner??null).sessionId
    const captured=captureHostedProject()
    const pin=action.wordInput
    const refuse=(code:string):PreviewActResult=>({success:false,code,error:code})
    const mutating=action.kind==='save_word_draft'

    if(!action.expectedBinding||!session||!captured||!validWordInputRequest(pin)){return refuse('WORD_INPUT_AUTHORITY_UNAVAILABLE')}

    if(mutating&&(!action.wordInputAuthorized||typeof action.wordInputReceipt!=='string'||!/^social-draft-[a-f0-9]{64}$/.test(action.wordInputReceipt)||typeof action.wordDraftWitness!=='string')){return refuse('WORD_INPUT_AUTHORITY_UNAVAILABLE')}

    const assertCurrent=()=>{assertBoundPage();

if(!captured.isCurrent()){throw new Error('STALE_TARGET')}}

    const observe=async(mode:'preview'|'listing'|'readback'|'save_control'|'listing_link'|'readback_link',title:string,ref?:string)=>{
      assertCurrent()
      const trip=await runJson(run,nativeWordDraftScript(pin.accountName,mode,title,ref))
      assertCurrent()

      if(trip.kind!=='answered'){throw new Error('NATIVE_DRAFT_OBSERVATION_UNAVAILABLE')}

      return trip.result as unknown as NativeDraftInspection
    }

    try{
      const source=await preparePinnedWordInput(pin,session,readHostedProjectFileSelection,assertCurrent,signal)
      const expected=await parseWordDraftWitness(source.bytes)
      const digest=await wordDraftWitnessDigest(expected)

      if(action.kind==='open_word_draft_listing'||action.kind==='open_verified_word_draft'){
        const mode=action.kind==='open_word_draft_listing'?'listing_link':'readback_link'
        const ref=typeof action.wordDraftRef==='string'?action.wordDraftRef:undefined

        if(mode==='readback_link'&&(!ref||!/^\d{1,32}$/.test(ref))){return refuse('DRAFT_COLD_NAVIGATION_IDENTITY_MISMATCH')}
        const link=await observe(mode,expected.title,ref)

        if(link.success&&link.code==='DRAFT_LIST_ALREADY_OPEN'){return {success:true,code:link.code}}
        const ready=mode==='listing_link'?'DRAFT_LIST_NAVIGATION_LINK_READY':'DRAFT_COLD_NAVIGATION_LINK_READY'

        if(!link.success||link.code!==ready||!link.point){return refuse(link.code)}
        // Native pointer delivery to an otherwise valid link failed in a
        // hidden Electron guest. For this nonmutating navigation use the
        // ordinary href of the exact visible account/link, requalified inside
        // the same current selected guest. Never provide an arbitrary URL.
        assertCurrent()

        try {
          const trip=await runJson(run,nativeWordDraftScript(pin.accountName,mode,expected.title,ref,true))

          if(trip.kind==='answered'&&trip.result.code!=='DRAFT_NAVIGATION_REQUESTED'){return refuse(trip.result.code??'DRAFT_NAVIGATION_UNAVAILABLE')}
        } catch {return refuse('DRAFT_NAVIGATION_OUTCOME_UNKNOWN')}

        return {success:true,code:'DRAFT_NAVIGATION_REQUESTED',note:'Only normal visible read-only draft navigation requested; verify the actual new page.'}
      }

      const mode=action.kind==='observe_word_draft_listing'?'listing':action.kind==='verify_word_draft_readback'?'readback':'preview'
      const actual=await observe(mode,expected.title)

      if(!actual.success){return refuse(actual.code)}

      if(mode==='listing'){return {success:true,code:'DRAFT_LIST_IDENTITY_VERIFIED',draft_ref:actual.draftRef,document_witness:digest}}

      if(!actual.observed){return refuse('NATIVE_DRAFT_OBSERVATION_UNAVAILABLE')}
      const mismatches=compareWordDraftWitness(expected,actual.observed)

      if(mismatches.length){return {success:false,code:'DRAFT_STRUCTURE_MISMATCH',error:'Source/actual structure mismatch: '+mismatches.join(', ')}}

      if(!mutating){return {success:true,code:mode==='readback'?'DRAFT_COLD_OBSERVATION':'DRAFT_PREVIEW_OBSERVATION',document_witness:digest,...(actual.draftRef?{draft_ref:actual.draftRef}:{})}}

      if(action.wordDraftWitness!==digest){return refuse('DRAFT_PREVIEW_PIN_MISMATCH')}
      const control=await observe('save_control',expected.title)

      if(!control.success||!control.point){return refuse(control.code)}
      const input=ownerCheckedInput(activePreviewInput(owner),expectedBinding,assertBoundPage)

      if(!input){return refuse('NATIVE_DRAFT_INPUT_UNAVAILABLE')}
      const x=Math.round(control.point.clientX),y=Math.round(control.point.clientY)
      await input.send({type:'mouseMove',x,y})
      // Check the unique native save control once again after movement; never
      // dispatch an inferred element or target whose layout has changed.
      const confirmed=await observe('save_control',expected.title)

      if(!confirmed.success||!confirmed.point||Math.round(confirmed.point.clientX)!==x||Math.round(confirmed.point.clientY)!==y){return refuse('DRAFT_SAVE_CONTROL_MOVED')}
      assertCurrent()

      try{
        await input.send({type:'mouseDown',button:'left',clickCount:1,x,y})
        await input.send({type:'mouseUp',button:'left',clickCount:1,x,y})
      }catch{return refuse('SAVE_OUTCOME_UNKNOWN')}

      return {success:true,code:'SAVE_OUTCOME_UNKNOWN',note:'One nonpublic draft save requested; independently reconcile list and cold reopen. Never retry save.'}
    }catch{return refuse(mutating?'SAVE_OUTCOME_UNKNOWN':'NATIVE_DRAFT_OBSERVATION_UNAVAILABLE')}
  }

  const typed = action as PreviewActAction

  const frameRunner = activePreviewFrameRunner(owner)
  frameGuard = Boolean(frameRunner)

  if (frameRunner && typed.kind === 'elements') {return frameInventory(frameRunner, typed, assertBoundPage)}
  const frameMatch = typed.ref?.match(FRAME_REF)

  if (typed.ref?.startsWith('frame:') && !frameMatch) {return { success: false, code: 'STALE_TARGET', error: 'Invalid frame reference; call elements again.' }}

  if (frameMatch) {
    if (!frameRunner) {return { success: false, code: 'STALE_TARGET', error: 'Frame is unavailable; call elements again.' }}
    const token = frameMatch[1]
    const localAction = { ...typed, ref: frameMatch[2] }

    const frameRun: PreviewScriptRunner = code => { assertBoundPage();

 return frameRunner.run(token, code) }

    const input = ownerCheckedInput(activePreviewInput(owner), expectedBinding, assertBoundPage)

    if (!input || DRIVEN.indexOf(localAction.kind) === -1) {return { success: false, error: 'This frame action requires trusted input.' }}
    let targetPoint: { x: number; y: number } | undefined

    const frameInput: PreviewInputHandle = {
      focus: () => { assertBoundPage();

 return input.focus() },
      send: event => { assertBoundPage();

 return frameRunner.input(token, event, targetPoint) }
    }

    const result = await driveAction(frameRun, frameInput, localAction, signal, point => {
      assertBoundPage()
      targetPoint = point

      return frameRunner.mapPoint(token, point)
    }, () => assertBoundPage(true))

    return prefixFrameResult(result, token)
  }

  // Annotation, not interaction: nothing is clicked, nothing settles, and the
  // page is not re-read, so these skip the whole act-then-inventory path.
  if (typed.kind === 'pin' || typed.kind === 'unpin' || typed.kind === 'hold' || typed.kind === 'strobe') {
    const mark =
      typed.kind === 'hold'
        ? buildHoldScript()
        : typed.kind === 'strobe'
          ? buildStrobeScript()
          : typed.kind === 'pin'
            ? buildPinScript(typed, typed.text || '')
            : buildUnpinScript(typed)

    const trip = await runJson(run, mark)

    if (trip.kind === 'failed') {
      return { error: trip.error, success: false }
    }

    return trip.kind === 'answered' ? trip.result : { acted: typed.kind, note: NAVIGATED, success: true }
  }

  const input = ownerCheckedInput(activePreviewInput(owner), expectedBinding, assertBoundPage)

  if (expectedBinding && !input && typed.kind !== 'elements') {
    return {success:false,error:'PANE_UNAVAILABLE'}
  }

  if (input && DRIVEN.indexOf(typed.kind) !== -1) {
    return driveAction(run, input, typed, signal, undefined, () => assertBoundPage(true))
  }

  // A plain page scroll is a wheel gesture. Jumping to an end is not — no hand
  // wheels to the bottom of a long article — so `to` stays a scripted glide.
  const plain = isPlainScroll(typed)

  if (plain && input) {
    return driveScroll(run, input, typed)
  }

  const settle = typed.kind === 'elements' ? 0 : SETTLE_MS
  const scripted = await runJson(run, buildScriptedScript(typed, settle))

  if (scripted.kind === 'failed') {
    return { error: scripted.error, success: false }
  }

  // The action almost certainly landed — a page that stops answering right
  // after a click is one that navigated. Say so instead of failing it.
  return scripted.kind === 'silent' ? { acted: typed.kind, note: NAVIGATED, success: true } : scripted.result
}

// Self-accept so an edit here, or to the in-page sources this module
// stringifies, doesn't reload the whole renderer out from under a live session.
// The bridge re-requests this module per action in dev, so it picks the change
// up without one (see loadPreviewEngine in gateway-event/desktop-bridge.ts).
if (import.meta.hot) {
  import.meta.hot.accept()
}
