# Desktop Design System

The Windows Setup retains the Semantier Asimov identity: light gray surface
(`#f3f4f5`), dark wordmark and typography, yellow primary action (`#e8c92d`),
the existing Semantier logo, and English/Chinese progress and recovery states.
Its native window lives in `win-native-installer/InstallerWindow.cs`;
changing the download transport must preserve this visual contract. The wordmark is `Semantier`. On constrained/high-DPI desktops, the action remains visible; status text uses bounded lines with ellipsis, optional edition/stage/note copy yields to available space, and complete errors remain in Technical details. Setup
resolves the latest release and must not bake an application version or size
into the interface.

Conventions for the Electron desktop app (`apps/desktop`). Read this before
adding a component, overlay, or style. The rule of thumb: **one source per
concern, tokens over literals, flat over boxed.** If you reach for a raw color,
a one-off shadow, a bespoke button, or a hardcoded `px-*` on a control — stop,
there's already a primitive for it.

This file owns the visual and interaction contract. Read
[`AGENTS.md`](./AGENTS.md) for architecture, state, resolver, transport, and
testing rules.

This doc contains two kinds of content, maintained differently:

- **Principles** (flatness, intent, feedback, motion, cancellation) are durable.
  They hold as components come and go.
- **Named contracts** (tokens, `Button` variants, primitive names) are the
  design system's current API. They are maintained *with* the code: if you
  change a primitive, token, or variant, update its entry here **in the same
  change** — a stale name in this file is a bug, exactly like a stale type.

When a rule and the code disagree, fix whichever is wrong rather than forking a
one-off at the call site.

## Principles

1. **Flat, not boxed.** No card-in-card, no divider borders inside a panel.
   Group with whitespace and a single hairline, never nested rounded boxes.
2. **Borderless elevation for floating panels.** Overlays float on
   `shadow-nous` + a `--stroke-nous` hairline, not thick framed boxes. In-panel
   structure may use token hairlines sparingly.
3. **One primitive per concern.** One `Button`, one set of control variants,
   one `SearchField`, one `Loader`, one `ErrorState`. Migrate onto them; don't
   fork.
4. **Tokens, not literals.** Reference CSS vars (`--ui-*`, `--shadow-nous`,
   `--theme-*`), never raw hex / ad-hoc rgba in components.
5. **Style lives in the primitive.** Variants and sizes own padding, radius,
   color, chrome. Call sites pass a `variant`/`size`, not `className` overrides
   that re-specify those.
6. **Intent before automation.** Surface useful actions and previews, but do not
   open panes, move focus, or navigate because a tool happened to produce
   something.
7. **Immediate feedback.** Direct manipulation updates the view first. Network
   or disk persistence reconciles afterward and rolls back visibly on failure.

The canonical native local desktop profile is **default**, displayed as **Semantier Agent** unless explicitly titled. Startup migrates the former `semantier-local` home into default with recoverable original data. Deliberate custom profiles and valid saved custom selections remain intact. Profile retirement belongs to the backend lifecycle; the UI must not hide still-live owners.

## Product presentation

Desktop-owned chrome and agent narration use **Semantier**, with **Semantier Agent** for application titles and the application name in About/updates. Locale-owned values, hardcoded native dialogs/menus and chat persona assets follow the same rule; machine keys are unchanged. User bot titles, aliases and organization names are never rewritten. The default Bot wordmark keeps Manrope.

**Hermes** remains when it identifies the actual upstream backend/CLI/version, profile/source path, protocol, catalog/theme, Hermes Cloud/Nous service, OAuth authorization identity or upstream legal/provenance notice. App update labels must not relabel a backend update or backend version as a Semantier product release. Keep native package identity/Publisher and existing version sources independent of display branding. No runtime-wide text replacement.

The Semantier Runtime source owns one Desktop UI composition (`semantierUi`)
for WSL and Windows. Hermes packaging variants, Windows installation identity,
local/Cloud execution topology and Gateway/provider choice do not select or
alter that composition. Preserve the native managed-runtime integration,
Semantier Cloud diagnostics path and independent Wingman capability selection.

The initial boot wordmark uses the existing DecodeText scramble treatment: **SĒMANTIKÓS → SÉMANTIQUE → SEMANTIER**, once per boot display. Keep each word's first four characters readable, including its own accent spelling. Hold each intermediate word for 1.4 seconds including decoding, then resolve and hold SEMANTIER. During normal startup the themed pre-paint document gives the shell a short head start. If the renderer is still preparing, it shows the decorative mark without intercepting input. The first shell commit removes it immediately, including mid-word. Explicit setup can show the mark until its flow advances. The shell reports ongoing connection through its existing status indicator. Reduced motion shows SEMANTIER immediately. Preserve the existing theme, typography, cursor, recovery and onboarding owners.

### Semantier Cloud and Wingman

Navigation copy is scoped to `common.wingmanTab`; generic `common.bots` remains available to plugin metadata. The existing roster toolbar uses plugin-owned `roster.heading` for **My Agents** and its approved Chinese translations.

The top navigation is **Sessions | Wingman** (ZH: **会话 | 僚机**; ZH-Hant: **會話 | 僚機**). The existing agent roster remains in `hermes-bots:pane`, headed **My Agents** / **我的僚机** / **我的僚機**. Its managed Cloud entry is **Wingman — Semantier Cloud**, alongside **Semantier Local — Local** and existing user-created agents. Preserve explicitly customized names and aliases. Use Wingmen only when referring to multiple Wingman agents. Profile IDs, routes and RPC methods retain their machine spellings.

Cloud Sessions reads and sends belong to the same authenticated Runtime workspace and original server conversation/message IDs used by Hermes Workspace. The explicit `semantier-workspace-http` connection provenance selects authenticated HTTP resources and finite, on-demand SSE; it does not imply a Native WebSocket handshake. Legacy Nous and Local/Remote/SSH connections retain their existing transports. Cloud credentials remain in the origin-owned Electron session. Cached reads are pinned to the user/workspace/organization that opened the connection. Unsupported operations must surface as unavailable rather than fall back to a local profile. Passive synchronization never submits a model turn or changes the visible conversation.

Wingman opens its server-resolved canonical Bot Chat. It is not a second management page or inbox, and Windows must never create a duplicate local Wingman profile. Original Main Agent conversations also retain Wingman-authored messages and reminders. These are required product behaviors; implementation checkpoints and transport tests do not establish full Windows parity.

## Information architecture

Windows App Installer channel builds expose one **Update source** selector in Version and Update: Channel 1 · Alibaba Cloud ECS, Channel 2 · Cloudflare, Channel 3 · Local development. This is separate from stable/main release-track controls. Native Electron owns the install-wide persisted source; a source change clears the prior actionable target and rechecks. Retain the existing Select primitive, keyboard behavior, localized copy and compact layout. Display the resolved endpoint or its missing-configuration state; never silently fall back to another provider.

Model service Accounts leads with **Semantier Cloud** followed by **Custom endpoint** and a disclosure for other available account providers. API Keys and Custom Endpoints preserve saved providers and credentials. Desktop does not manage model installation/downloads or expose a Local Models destination; obsolete `pview=local` links resolve to Accounts. Custom endpoint accepts independently running local (including localhost) or remote OpenAI-compatible servers. The local Hermes agent runtime and advanced remote/SSH runtime controls are separate and remain available.

Semantier Cloud remains one connection. Its Main model search and Composer search
match every trimmed, case-insensitive partial term across provider display names,
provider IDs/aliases and model display/public/source IDs; terms may span fields
(`azure gpt-4o`). Search narrows the already scoped catalog. Composer shows upstream
groups inside that connection; Settings names the upstream beside each discovered
model. Both reuse the existing search and option primitives. Unknown/draft inventory
is not a custom chat-model entry, and declared non-chat modalities cannot become Main
or Composer choices. Cached provider/price metadata stays with the authenticated
source snapshot, with existing stale/retry status; it never grants invocation rights.


- **Chat is the home surface.** The transcript and composer stay primary; tools,
  previews, files, review, and terminal complement the conversation.
- **Pages are durable destinations.** The shared shell exposes Chat, Work,
  Capabilities, Knowledge, and Applications. Work owns Cron, Artifacts and
  contributed Kanban. Capabilities owns Skills, Agents and Webhooks. Messaging
  connection, access approval and recovery controls remain together in Settings.
  Keep the existing routes, shortcut commands and overlay return behavior.
- **Route overlays are short tasks.** Settings, Command Center, Cron, Profiles,
  Agents, and Starmap render as `OverlayView` cards and return to the previous
  route on close. Model/session pickers and dialogs layer above the current
  surface; they are not navigation stacks.
- **Panes are working context.** Preview, files, review, and terminal remain
  attached to the current task. Their state survives temporary hiding and chat
  switches where the underlying tool is meant to persist.
- **One action, one home.** A command may have keyboard, palette, and visible
  affordances, but they invoke the same action and state. Do not fork behavior
  per entry point.
- **Projects own workspace cwd.** Use Sidebar → Projects for local folders and
  worktrees; do not reintroduce a per-session/right-sidebar folder-picker flow.

Profile icons and condensed profile rows offer **Open in new window** and
**Set as default** in their existing context menus. Opening a profile creates a
full peer window without switching the source window. The desktop default
applies at startup and to generic new chats; explicit profile/project actions
and profile-specific windows keep their own destinations. Changing the default
does not move existing sessions or replace the active conversation.
Ordinary **New Window** (`⌘⇧N` / `Ctrl+Shift+N`) inherits its opener's device and
profile only at startup, not as a window-specific default. Later device/profile
selections remain authoritative for new chats unless a desktop default is set.

Navigation must preserve context. A background session finishing, a tool result
arriving, or a project refresh may update badges and cached data; it must not
replace the foreground transcript or steal focus.

## Surfaces & elevation

Floating panels (base `Dialog`, route overlays, boot/install/update surfaces,
model-picker, onboarding, prompt overlays, notifications) use:

```
shadow-nous           /* downward-weighted, layered contact→ambient falloff */
border-(--stroke-nous) /* currentColor hairline, theme-adaptive */
```

Both are CSS vars in `src/styles.css` — tune in one place, everything inherits.
Don't add per-overlay `shadow-[…]` or `border-(--ui-stroke-secondary)`
one-offs; if elevation needs to change, change the token.

Menus and popovers use their own shared `shadow-md` +
`--ui-stroke-secondary` primitive treatment. Every floating list —
`DropdownMenu`, `Select`, and Popover + cmdk pickers
(`<PopoverContent variant="menu">` + `<Command variant="menu">`) — paints
through `src/components/ui/menu.ts`, so a list reads the same wherever it
opens. Typed fields with suggestions use `ComboboxInput`, never
`<input list>` + `<datalist>` (Chromium paints that as its own OS popup).

Drag affordances may use tokenized
dashed targets and local blur. These are semantic surface classes, not licenses
for call-site shadow or border inventions.

**Queued cards:** `CardStack` (`src/components/ui/card-stack.tsx`) consumes a live,
keyed list, retaining the current item when more arrive. Inline and floating
approvals and both toast placements share its gesture handling and geometry.
The Cursor-reference treatment uses one 96%-scale silhouette 7px above the
front, 220ms promotion, and 180ms upward clearance; no rotation or lateral throw
on button/keyboard decisions. Consumers supply the existing surface tokens and
own the exact-request response. Gestures never grant approval. Departing cards
are immediately inert; toasts can expand to the full live list. One persistent
transcript-level host owns approvals, independent of tool rows and assistant
message boundaries. Prepared approvals can precede tool.start: execution must
not relocate or remount the stack. While approvals remain, a real activity line
above the cards changes from awaiting approval to current-turn command status;
represented execution rows appear only when explicitly expanded. Empty text
continuations must not introduce paragraph gaps. Keep inline approvals beside
the conversation and let genuine content scroll normally; do not inject padding
or write scroll offsets to pin the decision. Preview this order with delayed
start and completion events, not pre-created tool rows. Final approval removal
retires both the painted card and its measured layout footprint; restoring tool
rows must not insert their full height before the outgoing stack can settle.
No completion callback may clear the measurement of a newly arrived card.
Reduced motion settles immediately without retaining empty clearance.

## Window background behavior

Settings → Appearance → Window layout offers **Minimize to tray**, off by default and
local to this desktop installation. When enabled, minimizing ordinary windows
hides them without stopping their work. On Windows, Close and Alt+F4 on chat
windows offer **Keep Running in Background**, **Quit Hermes Desktop**, and
**Cancel**. Background mode enables the tray for this run without changing the
saved preference; a failed tray creation leaves the window visible with a warning.
On macOS and Linux, the saved preference controls close-to-tray on the main window;
secondary windows close normally. Cmd+Q keeps its normal quit behavior.
The tray's **Show Hermes** restores hidden windows;
**Quit Hermes** keeps the ordinary active-work confirmation and teardown.
On macOS the tray lives in the menu bar; the Dock icon hides only when no normal
window remains visible and returns on restore. If the tray is unavailable,
ordinary minimize/close behavior is retained rather than hiding an unreachable app.

## Window glass

Glass defaults to **29% Tint, Sidebar only** in both light and dark appearances.
Fade defaults to zero so the content column and text stay opaque. Native frost
keeps its platform/appearance defaults. Explicitly saved settings take precedence;
changing defaults must not overwrite a user's existing choices. The shared
`apps/shared/src/translucency.ts` resolver owns these defaults for both the
renderer and Electron's first window paint.

## Stroke & color tokens

The native header, caption and statusbar implement the [canonical borderless global chrome contract](../../../docs/operational/design.md#borderless-global-chrome-ui-fix-10).

| Token | Use |
| --- | --- |
| `--ui-stroke-primary…quaternary` | hairlines, in descending strength |
| `--ui-stroke-tertiary` | the default in-panel divider / list hairline — and every bordered surface in the transcript |
| `--stroke-nous` | the overlay hairline (pairs with `shadow-nous`) |
| `--ui-text-primary / -secondary / -tertiary` | text hierarchy |
| `--ui-bg-quaternary` | soft control fill (secondary button) |
| `--ui-widget-surface-background` | fill for inline chat widgets (`WIDGET_SHELL_CLASS`) |
| `--chrome-action-hover` | hover fill for quiet controls |
| `--theme-primary`, `--ui-accent` | brand/accent |

Never hardcode `border-gray-*`, `bg-white`, `text-black`, etc. The two tiles in
`BrandMark` (white in light mode, `#0d1117` in dark) are the sanctioned literals
(the mark needs a fixed backdrop).

## Buttons — one component

`src/components/ui/button.tsx` is the single source. Pick a `variant` + `size`;
do **not** pass `h-*`, `px-*`, `py-*`, or icon-size overrides.

**Variants:** `default` (primary), `destructive`, `secondary` (soft fill —
the default non-primary look), `outline` (transparent + 1px inset ring, no
fill/shadow), `ghost`, `floating` (a control loose from any surface — opaque
popover fill + `shadow-md`, hover lifts the glyph only), `link`, `text`
(boxless quiet inline — "Cancel", "Clear"), `textStrong` (bold underlined
inline affordance — "Change", "Open logs").
`grip` is the quiet, fill-free drawer handle; pair it with size `grip` for a
48×16 hit area around a small horizontal ridge.

**Sizes:** `default`, `xs`, `sm`, `lg`, `inline` (flush, zero box — for buttons
that sit inside a heading/sentence; replaces `h-auto px-0 py-0`), `micro`
(status-stack/table-footers), and the icon family `icon` / `icon-xs` /
`icon-sm` / `icon-lg` / `icon-titlebar`.

**Tooltips only when hover teaches something new.** `<Tip>` is for discovery,
not a tax on every icon. Ask: does hover reveal something the user cannot
already see or infer? If not, skip the tip; keep an `aria-label` for a11y.

Tip unlabeled chrome when the job (or a keybind / truncated path / host /
other detail) is not already on screen — toolbar / titlebar / statusbar icons,
`TipKeybindLabel` shortcuts, ownership chips, unlabeled icon grids.

Do **not** tip:

- Menu triggers (kebabs / ⋯ / `ActionsMenu` / `DropdownMenuTrigger`) — the
  affordance is "open menu"; verbs live in the menu. Never tip
  `"Actions for ${row title}"` / `"Project actions"` / `"Actions"`.
- Close / dismiss X buttons — the glyph is the label (`aria-label` only).
- Controls whose visible label already says what the tip would ("click to…",
  paraphrases of the same words, timer labels restating "Running").

Never use native HTML `title=` on buttons — unstyled, ~500ms OS delay, clashes
with the themed `Tip`. `src/components/ui/__tests__/no-native-title.test.ts`
fails on any `<button>` / `<Button>` that still carries `title=`.

**Tooltip timing.** A hover is not a click — the cursor crosses triggers on
the way somewhere else. `Tip` waits 200ms before the first open so a sweep
does not flash a trail. After a tip has opened the page is warm: the next
trigger within 300ms opens instantly. The cooldown starts on close, so a
hover a second later waits again. Once triggered, entrance has no animation.
Exit fades over 100ms and moves 0.125rem toward the anchor; reduced motion
disables the exit animation. `OverflowTip` stays on its own longer delay
(list titles must not trail while scanning). Bubbles use a 0.25rem radius.

**Tooltip placement.** Choose intent through `placement`: `control` above (default), `toolbar` below, `row` to the right, and `left-rail` / `right-rail` inward. Explicit `side` and `align` override the preference. Radix flips and shifts for collisions, keeps the arrow attached, and hides detached triggers. Controls and toolbars use their owning pane as a boundary; row descriptions and rails may extend into the window. Use `boundary="viewport"` for an intentional escape. Short labels size to content; descriptions wrap within 24rem and the available space, in one rounded bubble.

**Slash descriptions.** Keep autocomplete rows single-line and ellipsized, but reveal the complete catalog description to the right of the hovered row. Use the shared bounded tooltip, collision padding, and word wrapping; it must not intercept row selection. Catalog and completion producers preserve the full author-supplied description.

**Model search.** Model filters and their highlighted labels treat hyphens, dots, underscores and spaces equivalently. Preserve original label spelling inside marks. The shared highlighter remains literal for other surfaces such as the command palette; model callers explicitly opt in. Model identifier search does not use dictionary spellcheck.

**Keybind hints in tooltips.** On a tipped button bound to a rebindable hotkey,
use `<TipKeybindLabel actionId="..." />` — it reads the i18n label and the
current combo from `$bindings`. Pass `text={...}` only when the label is
context-dependent (e.g. "Show" / "Hide"). Never hardcode combos; always use
`useKeybindHint` or `TipKeybindLabel`.

Notes:
- Text buttons are square (no radius) and sized by padding + line-height (no
  fixed heights). Only icon buttons carry the shared 4px radius.
- SVGs inherit `size-3.5` (`size-3` at `xs`). Don't re-set icon size.
- Polymorph with `asChild` when the button must render as a link/Slot.

## Badges — one component

`src/components/ui/badge.tsx`. Variants: `default` (tinted primary), `muted`,
`warn`, `destructive`, `outline`, `solid` (primary fill — icon-corner counts).
Sizes: `default`, `xs`, `overlay` (titlebar glyph counts).

## Profile rail

The profile rail keeps its create/import actions outside the scrolling squares.
Clipped horizontal edges reuse `edgeMask(edges, 'x')` from `fade-scroll.tsx`;
the default axis remains vertical for `FadeScroll`. Fitting content is unmasked,
and profile drag gestures temporarily remove the mask so the dragged square stays legible.

## Context-sensitive dialogs

Sudo password dialogs keep the backdrop unblurred (`DialogContent`'s
`blurBackdrop={false}`) and show the complete, selectable command before the
password field. Long commands wrap and scroll; missing backend context is
explicit, never inferred from another tool row. Other dialogs retain the shared
blurred backdrop.

## Form controls

- **`controlVariants`** (`src/components/ui/control.ts`) is the shared shape for
  `Input` / `Textarea` / `SelectTrigger`. New text-entry controls compose it.
  In the Semantier Asimov theme, focused controls use their existing thin border
  as the single highlight, without an additional outline or glow. Adorned inputs
  use their group's border. Buttons and selectable cards use one highlighted edge,
  without an outer ring; other keyboard-focusable controls retain an inset outline.
- **`SearchField`** — borderless, underline-on-focus, auto-width. The only
  search input. Don't build boxed search bars; don't wrap it in a bordered tile.
  Empty lists hide their search field.
- **`SegmentedControl`** — the choice control for small mutually-exclusive sets
  (color mode, tool-call display, usage period). Replaces radio piles and
  pill rows.
- **`Switch`** (`size="xs"`) — bare, with `aria-label`. No bordered text wrapper.
- **`FanMenu`** (`src/components/ui/fan-menu.tsx`) — one hub control that
  fans sibling toggles out on hover: `direction` `vertical` | `horizontal`
  (split around the hub) | `arc`. Discs are `Button` `floating` off /
  `default` on; tips face outside the fan according to its geometry. Use it where a row of rarely
  touched toggles is costing input width (the composer's voice controls).

## Layout

- **Gutters:** `PAGE_INSET_X` (`src/app/layout-constants.ts`) for page side
  padding; `PAGE_INSET_NEG_X` to bleed a child to the edge. Don't hardcode
  `px-6`/`px-8` on pages.
- **Master/detail overlays:** `OverlaySplitLayout` + `OverlaySidebar` /
  `OverlayMain`. Cron, profiles, etc. ride this — don't rebuild a titlebar
  shell.
- **Settings subpages:** `OverlayNav` keeps navigation and disclosure separate:
  labels navigate; the shared `DisclosureCaret` button opens a branch without
  changing the page. Active paths reveal automatically, inactive paths stay
  folded unless manually opened. General comes first wherever present; parent
  labels and parent URLs open the first ordered subpage, never an overview or
  the last visited child. Explicit child links retain their destination;
  every parent and child uses the same Settings breadcrumb, without a duplicate
  icon-and-title heading. Page-level `SectionHeading page` retains actions and
  counts under breadcrumb-owned chrome; embedded callers keep their headings.
  Narrow windows keep every destination available in the shared navigation dropdown.
  Search and saved field links resolve to the owning child before highlighting.
- **Rows:** `ListRow` (settings `primitives.tsx`) for label/description/action
  rows. Flat, flush-left; no per-row indentation that fights flush headers.
- **No dividers between rows** unless the list genuinely needs them; prefer
  spacing. When you do need one, it's a single `--ui-stroke-tertiary` hairline.

## Panel titlebars

Top-edge panels extend into the native titlebar band. Their tab strips remain
inside their own zones so tab drops, focus, and split boundaries use the same
geometry. Panels without room beside the measured window controls place their
tabs on a full-width row below the controls. Minimized row groups use vertical
restore rails, including groups with multiple tabs. Sidebar buttons and shortcuts
restore minimized or fully hidden side groups without changing the selected tab.
Lower panels keep local headers. Empty header space moves the window;
tabs and actions remain no-drag, with native-control space reserved from the
existing traffic-light and Window Controls Overlay measurements.

The left cluster shows sidebar, settings, layout editor, and HUD controls. Flip
and the right-sidebar toggle sit on the right; haptics remain in settings.
In Simple interface mode only sidebar, settings and the layout editor render,
and the reserved cluster width shrinks with them (`TITLEBAR_FIXED_TOOLS` is the
one table both the buttons and the width reservation read).
Holding Cmd (Ctrl off macOS) reveals small slot numbers over the target strip's
status dots after 400ms, without changing tab widths. Hints follow the same
binding and hovered/focused-zone resolver as the number shortcuts.

Tab close buttons fade the label with a content mask, not a painted gradient.
The tab reads its surface token directly so glass tint is painted only once.

Sticky user messages clip covered scrolling content, including the gap above
them. Their wrappers stay unpainted; only the rounded user bubble owns a fill.
Clipping follows the pinned prompt and its live height without changing layout,
so glass and message-bubble transparency do not reveal scrolling text.

## Feedback & empty/error/loading states

- **Loading:** `Loader` (`src/components/ui/loader.tsx`) — animated math/ascii
  curves (`lemniscate-bloom` for long ops). Never ship the literal text
  "Loading…".
- **Errors:** `ErrorState` + the canonical `ErrorIcon` (no bg chip). One look
  for the React boundary, in-dialog errors, and the boot-failure banner. Pass
  nodes for title/description so Radix `DialogTitle`/`Description` can flow
  through for a11y.
- **Logs:** `LogView` — no bg, hairline border, tight padding, small mono.
  Every place we surface raw logs uses it.
- **Empty:** `EmptyState` for plain page bodies; `PanelEmpty` for overlay
  master/detail empties with an icon and action. Don't hand-roll a third
  centered empty.
- **Confirmation:** `ConfirmDialog` is the only way we ask "are you sure". It
  opens focused on Confirm; Enter confirms there or from the body, while
  focused Cancel/secondary buttons keep their native keyboard actions. Esc cancels. It owns
  the pending → done → close beat and the inline error — a call site passes an
  async `onConfirm` and nothing else. A third way out (e.g. "Remove from
  sidebar" beside "Delete worktree") goes in the one `secondaryAction` slot.
  Never `window.confirm`: it's an unstyled blocking Chromium modal. A handler
  that wants the answer inline instead of a mounted dialog calls `confirm()`
  from `src/store/confirm.ts`, which renders this same primitive through the
  single `ConfirmHost` at the shell — the way `notify()` backs notifications.

## Chat typography

Appearance → Typography keeps **UI Scale** as whole-window zoom (100% by
default). **Chat Text Size** is a separate desktop-local multiplier (110% by
default) on conversation text and the composer editor, including floating and
inline-edit composers.
It does not resize the sidebar, settings, toolbars, media, or pane geometry.
Conversation size and line-height tokens are derived inside the transcript/editor
from their root base tokens; do not multiply the global tokens or nest CSS zoom.

## Chat, tools & boot surfaces

- The transcript and composer are built on `@assistant-ui/react`. Extend the
  existing components under `src/components/assistant-ui` and
  `src/app/chat/composer`; do not fork a second markdown, message, tool-call, or
  approval renderer for one feature.
- **Inline widgets** — a tool result that renders as a panel the user reads or
  acts on (clarify, artifact card) wears `WIDGET_SHELL_CLASS`
  (`src/components/chat/widget-shell.ts`): shared radius, the
  `--ui-widget-surface-background` fill, no border. Its actions sit *outside*
  the panel, below it. Don't give one widget its own radius or fill.
- Bordered surfaces in the transcript (tables, fences, callouts, attachments)
  use `--ui-stroke-tertiary`. Not `border-border` — that's the app-wide
  default and reads too hot against the thread.
- Interactive directive chips in the composer expose their action on hover.
  The action stays visible for a 500ms grace period while the pointer crosses
  from the chip to the floating pill; leaving both dismisses it.
- A tool result may expose an inline action that opens a preview. It must not
  open the rail automatically.
- Tool rows reserve destructive red for explicit failures. Missing read paths and
  ambiguous exit-1 results use neutral notices, with details still available.
  Errors described inside returned data are not tool failures. Expanded failures
  show the actual explanation; supporting output keeps its normal text color.
- Nested transcript scrollers keep their height caps and hand vertical scrolling
  back to the thread at either edge (`overscroll-behavior-y: auto`), even when
  their content fits. Only the outer thread contains vertical overscroll;
  horizontal code/output boundaries may remain contained. Thinking previews
  follow new tokens only while near the bottom, preserving the user's reading
  position until they scroll back down.
- Composer status groups start collapsed except todos. Progress updates and queue
  pause/resume preserve the user's disclosure choice. Error banners meet the
  stack's top edge without a blank padding strip. File and preview links remain
  visible at the bottom of the stack, below the queue and all status groups.
  A centered ridge on the composer's top edge hides/reveals the entire stack,
  including the git row, with a short downward/upward drawer slide. Its choice
  persists per conversation and owner, not globally. Hidden sections stay
  mounted but inert so their disclosure choices survive; reduced motion is instant.
- Popping out a composer makes it the window's only visible composer. It keeps
  its viewport placement while hover or keyboard focus selects a chat pane;
  moving back into the editor retains that recipient. Drafts, attachments and
  queues stay session-owned. Docking restores the individual pane composers.
  In either placement, moving into a chat pane gives its editor typing focus
  immediately and preserves its caret. Layout-only hover events and delayed
  focus callbacks cannot replace that choice, and a live transcript selection
  is never cleared by focus-follow. Movement within the same pane
  must not flush React; deliberate Tab navigation and clicked controls still work.
  An inline message edit is a typing target of its own: opening one keeps focus
  in the edit editor, and neither its mount-time focus nor mouse movement while
  it is open hands the caret back to the pane composer.
  Active dictation or voice conversation pins the recipient until capture ends,
  keeping the microphone's stop controls and shortcut attached to its owner.
- Status-stack rows use `StatusRow` with a leading `dismiss` action, a state
  icon and optional trailing actions. `StatusDismissButton` owns the Codicon
  close button for previews, background tasks and queued prompts; do not swap
  it for a trash icon or a CSS glyph. Icons and controls align to the first text
  line, including messages with attachment metadata.
- `status-stack.css` owns the shared columns and `0.25rem` nesting step. Rows
  own their padding and full-width hover fill. `StatusControlRow` uses the same
  columns for goal/loop/heartbeat details; `StatusPendingIcon` supplies the
  dashed marker for tasks and criteria. The first row keeps its normal padding;
  the stack adds no extra top inset.
- Keep the rounded status card stationary, with the bounded scroll viewport
  inside it. The outer scroll boundary uses `overscroll-behavior-y: contain`;
  nested rosters and transcripts use `auto` so wheel input can hand off at an
  edge without trapping it or scrolling the chat behind the stack.
- Install, onboarding, connecting, boot failure, and reauthentication are
  distinct states with shared visual primitives. Preserve their recovery
  semantics when unifying appearance.
- Guide startup has a dedicated landing screen with the shared long-operation
  Loader and a localized startup label. It remains active until the guide's
  saved conversation is loaded. No greeting, composer, Skip setup, or statusbar
  appears early. Reduced motion uses a static BrandMark and the same label.
  On readiness, reveal the real conversation and fade controls in over 100ms.
  Never fabricate progress, delay readiness for motion, or replace a resumed
  conversation with a new greeting.
- Respect `AppShell` overlay ownership. Persistent terminal/content layers,
  route overlays, dialogs, and boot surfaces must not compete through ad-hoc
  z-index literals. Pick a rung of the ladder in `styles.css` instead —
  `--z-modal-backdrop` / `--z-modal` / `--z-modal-popover`, `--z-over-modal`
  (toasts, tooltips, command surfaces) and `--z-over-modal-content`,
  `--z-switcher-backdrop` / `--z-switcher`, then the boot chain
  `--z-connecting` → `--z-onboarding` → `--z-setup` → `--z-crash`. Plain
  `z-10`/`z-20` are still right for stacking *within* one component.

## Iconography & brand

**Semantier product shell precedence (2026-12-08):** the canonical [CONTROL-01 shell icon boundary](../../../docs/operational/design.md) governs all maintained Asimov shell chrome, including ordinary utility, navigation, menu, disclosure and status glyphs supplied by shared primitives and contributed panes. Use the Phosphor Thin adapter in `src/lib/icons.ts`; the legacy Tabler/Codicon guidance below applies only to non-Asimov compatibility and explicitly scoped specialized roles. Ordinary account fallbacks, titlebar utilities, menu carets/checkmarks, rail actions and contextual toolbar controls are not native/editor exceptions. Preserve actual avatars, brand logos, native caption controls, approved state-bearing lane toggle and genuine specialized file/editor marks. Correct bypasses at their existing shared owner where possible; do not introduce another icon library or per-call/route-specific weight overrides.

- **Tabler** is the default component/chrome set. Import its curated aliases and
  `iconSize` scale from `src/lib/icons.ts`; do not import icon packages directly
  in feature code.
- **`Codicon`** is the compact editor/tool/status vocabulary. Use
  `src/components/ui/codicon.tsx`, including `codiconIcon()` where a
  Tabler-shaped component is required.
- Pick the vocabulary by semantic context and reuse the existing icon for an
  action. Do not introduce a third icon set or mix styles within one control
  group.
- **`BrandMark`** (`src/components/brand-mark.tsx`) is the brand glyph — the
  `nous-girl` mark on a fixed tile, theme-aware: black girl on white in light
  mode, white girl on the `#0d1117` dark tile in dark mode (keyed off
  `renderedMode` so bright surfaces in dark skins stay on the light mark).
  The marks are generated by `scripts/generate_icons.py` from the girl SVGs
  + squircle backgrounds (`assets/nous-girl-*.svg` × `assets/backgrounds/`).
  It replaced scattered Sparkles glyphs in updates / onboarding / about. Use it
  for hero/brand moments; don't reintroduce decorative star/sparkle icons.

The local default bot uses a Semantier green (`#9fe870`) avatar. Its untitled
empty-chat home wordmark displays lowercase `semantier` in bundled Manrope 700
with natural casing, tight tracking and the existing fitted-text layout (a
1.5rem floor lets customized names fit compact panes). Explicit
bot names, colors, shapes and uploaded images retain precedence; aliases and
remote connection identities keep their existing scope. This presentation never
changes a profile's name outside this home fallback, its machine identifier,
or native package/product identity.

## Motion

- Visible windows keep animating when another app takes focus. Hidden/minimized
  windows and inactive panes may pause; background polling stays focus-gated.
- Animated integer counts reuse `AnimatedInt` in `src/components/ui/diff-count.tsx`.
  Its spring updates the DOM directly without per-frame React renders.
- Quick, functional transitions (~100ms on controls). Respect
  `prefers-reduced-motion` for anything beyond a fade.
- Choreographed exits (e.g. onboarding's "matrix" fade-down) stagger per-element
  then settle the surface — the outer container's fade is *delayed* so it
  doesn't swallow the inner animation. Don't let a global fade race the detail.
- Motion follows state; it never delays state. Selection, drag targets, cancel,
  and pressed feedback paint in the current frame.
- Do not animate layout geometry with `transition-all` on a hot interaction.
  Name the properties, avoid backdrop-filter repaints during movement, and
  remove animation before masking a performance problem.

## Direct manipulation & performance

The app should feel instant under real load — long transcripts, several panes,
live streams. Design toward that:

- Direct manipulation paints first; persistence reconciles after and rolls back
  visibly on failure.
- Keep interaction feedback cheap: hot-path state stays local or narrowly
  derived, not wired into heavy trees; pointer work coalesces per frame.
- One drop region has one visual owner, and drop targets speak one affordance
  language across files, sessions, tabs, and panes. Overlapping targets resolve
  to the active one instead of stacking overlays.
- Forgiving geometry beats pixel-perfect triggers; edge actions live near their
  edge, not clustered in the center.
- Expensive stateful surfaces stay mounted when hidden. Visibility is not
  lifecycle.

Prove speed with realistic content. A fast empty-state demo says nothing about a
long transcript or a busy terminal.

## Keyboard & cancellation

- Keyboard ownership follows focus. The focused surface wins its keys; shell
  shortcuts must not steal a terminal's or editor's bindings.
- Focusing the Sessions sidebar preserves the last active chat's visual emphasis.
  Dimming still distinguishes session panes; sidebar navigation must not desaturate
  the chat or transfer its active highlight to a hidden primary tab.
- Focused and hovered chat panes both retain full color and opacity. Only panes
  that are neither focused nor hovered recede, with 20% desaturation.
- Register global shortcuts through the shared layer, not ad-hoc listeners.
- One cancel gesture does one thing: cancel the active interaction, or close the
  topmost dismissable surface — never both, never the control underneath.
- Cancellation is synchronous in the UI even if cleanup is async: overlays,
  cursors, and pending gesture state clear at once.
- Flows that deliberately cannot be dismissed (install/onboarding, destructive
  confirmation) must make that explicit.

## i18n

- Every user-facing string goes through `useI18n()` (`src/i18n/context.tsx`).
  No literals in JSX.
- **Update all locales together** — every catalog registered in
  `src/i18n/catalog.ts`. A string change in `en.ts` that skips the others is a
  regression (drifted punctuation, stale labels). Keep trailing-punctuation and
  tone consistent across all of them. `fr`, `de`, and `es` are complete
  `Translations` objects, so a key missing there fails the type check; the
  `defineLocale()` overlays fall back to English instead.
- **Sparse locales** (`ar`, `ru`) override the English base through
  `defineLocale()`. Large catalogs are split by topic: the Arabic source lives
  in `src/i18n/ar_<topic>.ts`, recomposed by `src/i18n/ar.ts`.

## State (TypeScript)

The detailed state contract lives in the scoped
[`AGENTS.md`](./AGENTS.md). Visual code follows these essentials:

- Shared/cross-component state → small **nanostores**, not prop-drilling.
  Each feature owns its atoms; shared atoms live in `src/store`.
- Rendering components subscribe with `useStore`; non-render actions read with
  `$atom.get()`.
- Subscribe to derived coarse facts instead of high-frequency source atoms when
  the component does not render the full value.
- Colocated action modules over god hooks. A hook owns one narrow job.
- Keep persistence beside the atom that owns it. Route roots stay thin.
- Prefer `interface` for public props; extend React primitives
  (`React.ComponentProps<'button'>`, `Omit<…>`).

## Affordances

- `cursor-pointer` at the primitive level (Button, dropdown/select) — don't
  hardcode it per call site.
- Global focus-ring reset; titlebar actions have no active-background state.
- `Esc` closes every dismissable overlay/dialog (install/onboarding excluded);
  close is an x-icon, not the word "Close".

## Before you add something — checklist

- [ ] Reuse a primitive (`Button`, `SearchField`, `SegmentedControl`,
      `ListRow`, `Loader`, `ErrorState`, `LogView`, `ConfirmDialog`) instead of
      forking one?
- [ ] Tokens (`--ui-*`, `shadow-nous`, `--stroke-nous`) — zero raw colors /
      one-off shadows?
- [ ] No `className` overriding a primitive's padding / size / radius / chrome?
- [ ] Tips only where hover teaches something new (no kebab / menu-trigger
      tips; unlabeled chrome that needs discovery gets `<Tip>` + `aria-label`)?
- [ ] No native `title=` on buttons?
- [ ] Keybind hints on tipped buttons use `useKeybindHint` / `TipKeybindLabel`?
- [ ] Overlay uses `shadow-nous` + `border-(--stroke-nous)`, no hard border?
- [ ] Flat — no card-in-card, no gratuitous row dividers?
- [ ] No automatic navigation, focus steal, or pane opening from background
      events?
- [ ] Direct manipulation paints immediately and rolls back cleanly on failure?
- [ ] Hot interactions avoid broad subscriptions, layout thrash, and
      `transition-all`?
- [ ] Keyboard ownership and single-action `Esc` behavior are correct?
- [ ] All registered locales updated for any new/changed string?
- [ ] `cursor-pointer`, focus ring, and `Esc`-to-close behave?
- [ ] Touched a primitive, token, or variant? Its named-contract entry in this
      file is updated in the same change.

## Local organization display branding

Settings → Appearance → Customize follows the existing settings NavLink, Input, Button and SectionHeading contracts. Menu rows retain icons and neutral selection; no colored edge. One locale follows global app language, including localized Semantier attribution. `customize-settings.tsx` owns the editable draft and eight explicit placement previews; previews pass draft identity into the same `OrganizationBrand` fragment used by real consumers and never mount live workflows. Apply commits only after native success; invalid/stale image work and failed saves retain the prior identity and recoverable draft. Separate Chinese and English name inputs are always visible with labels in the app locale. Chinese locales select Chinese then English; other locales select English then Chinese. Empty names (initial/reset) display 司序科技 or Semantier respectively; placeholders communicate that fallback. Missing/removed/reset logos use the bundled Semantier PNG supplied by the user (512×512 RGBA, SHA-256 6f0205ccd7273ef1ada21ebf707a85aebbcbd6663bcdf3f49d4ad04c9dbe644c), copied unchanged from the parent repo brand asset; uploaded raster logos replace it without altering native/package icons. The additive Chinese field normalizes absent legacy values to empty. Both names retain independent 120-character/control-character validation. Reset is a draft action until Apply and clears both names; remove keeps both.

`electron/desktop-branding.ts` owns the installation-wide versioned appearance record in userData, atomic serialized writes, safe raster revalidation and cold reads. `desktop-branding-ipc.ts` admits only registered top-level desktop windows; the sandbox-safe bridge supplies initial state before first paint and peer publications. `src/store/desktop-branding.ts` caches that committed native truth with stale-response guards. `OrganizationBrand` projects it into welcome, shared sidebar, Customize, About/version, updates, install, first remote connection and model onboarding. Upstream BrandMark, native identity, provider icons, version facts and notices retain their existing owners.

Name/logo are display preferences, never organization authority. Organization ID stays read-only from authenticated Semantier context only; no such binding is currently exposed, so an explicit unavailable status is valid and non-blocking. Never derive it from Nous billing, a logo/name or local persistence. `SemantierAttribution` localizes quiet product attribution separately from preserved upstream notices.

## Organization-logo Windows shortcuts

Windows Customize appends a current-user shortcuts section after the existing editor and Apply controls. Reuse SectionHeading, Input, Button, OrganizationBrand and normal destination icons. The name follows the app locale’s draft organization name until edited. Desktop starts selected; Start menu means All apps, with manual Pin to Start help. Preview remains a draft; Apply & create saves first and creates nothing after a failed save. Creation uses the committed snapshot, disables editing while pending, reports each destination independently and retries only failures. Show in folder reveals only a verified owned result. Changing/resetting branding never deletes OS shortcuts; Update shortcuts explicitly refreshes their icon snapshot.

The sandbox-safe branding bridge admits registered main frames only. Electron owns known-folder resolution, native image-to-ICO conversion, immutable icon snapshots and its ownership registry. Never overwrite unrelated links or accept renderer paths/commands. Installed MSIX shortcuts activate the registered package family/ApplicationID through AppsFolder; unpacked builds target their running executable. Package identity, Publisher, taskbar and tray remain separately owned. Verification uses real Windows shell links and isolated user-data/destination roots; no user desktop or Start-menu fixtures.

## Windows native branding

The supplied `src/assets/semantier-logo.png` is the source for Windows EXE/window/tray ICO, MSIX installer/StoreLogo, Start/search/taskbar scale/targetsize/unplated PNGs and Desktop public PNG marks. The existing icon generator resizes it automatically, preserving color and transparency across light/dark themes and commit/canary builds. Build flavors do not recolor or badge this artwork. Actual product/version/Publisher/package identity and upstream notices remain truthful; macOS, bootstrap and website artwork retain their separate owners.

## Voice defaults and interface language

Changing the Desktop interface language saves matching default transcription hints (global and local Whisper) and the Edge TTS voice in the same profile-bound config write. Simplified and Traditional Chinese both use Whisper `zh`, with Mainland and Taiwan Edge voices respectively. Existing custom languages, voices, providers and models remain explicit choices. Clean Voice controls reconcile refreshed config; drafts being edited retain user input. Failed language saves retain the prior persisted speech configuration and roll the interface language back. The existing settings fields and primitives remain the only controls.


## Voice interruption confirmation

During Voice Chat, microphone activity starts a candidate capture; it does not
cancel an in-flight model request. Audible playback may be silenced immediately.
Only a nonempty transcription that passes the existing echo guard confirms a
user interruption and sends Stop to the backend. Silence, unavailable capture or
failed transcription keeps the original answer awaited. If the answer arrives
while a candidate is being transcribed, retain it for playback after the empty
candidate resolves; a confirmed interruption consumes the superseded answer.
This uses the existing listening/thinking/speaking states and controls.

## Provider settings entry order

Settings → Model service owns the ordinary model connection task. Place the featured Semantier Cloud action before Custom endpoint; Custom endpoint opens the existing profile-scoped URL/key/model form in both Accounts and API-key views. Place the API key immediately after the endpoint URL, with Test beside the key input and API mode/model controls afterward. The sample endpoint URL is `http://localhost:4000/v1`; it is a placeholder, never a replacement for a saved URL. Test connection reads catalog/authentication only and states that coverage; retain the typed URL, masked unchanged key and manual model when discovery is unavailable. Sign in to Semantier Cloud starts the existing captured-profile native device flow and opens its backend-returned, validated verification URI through the native bridge. Browser return is not connection completion; native polling works without a deep link. Keep account connection and inference readiness distinct. Preserve other providers, actual connected accounts and disconnect behavior.

Advanced · Agent runtime retains existing local, remote, SSH and upstream-hosted controls and machine identifiers. Runtime hosting is separate from model service selection. Passive startup does not start model onboarding. Ordinary startup uses canonical default or an intentionally selected valid custom profile; it never creates `semantier-local`.

For a native SDK-bound Semantier Cloud connection, every main-model confirmation and model-switch owner preserves the logical `semantier-cloud` provider identity and the protected provider credential reference. The OpenAI-compatible transport adapter does not turn that persisted selection into Custom endpoint. Do not carry inline or environment key pointers into its model block. Legacy explicitly configured environment-backed gateways retain their existing custom transport shape. Read-only recovery may recognize an older custom pin only through its existing protected native binding and matching configured route; a URL alone cannot establish native account identity.

## Managed desktop default in Settings

Native startup resolves the canonical `default` home before gateway launch, migrating legacy state safely. Settings shows the backend-confirmed roster without cosmetic profile suppression. Saved valid custom selection remains authoritative, and profile requests keep their exact owning scope.

## Endpoint Test feedback and action-yellow accent

Test reports explicit localized reachability/model-discovery success immediately below the API key/Test row, with the catalog/authentication-only coverage note. Clear the previous result when another test starts; announce the fresh result through the existing polite status region. Failure remains failure even when the endpoint is reachable. Testing does not save configuration or send inference.

The optional legacy `nous` preset retains its existing yellow accent treatment. The desktop default and the replacement for Nous Alt are owned by the Semantier native theme contract below.

## Managed desktop bot roster

The native saved default route is mirrored through `host.state.defaultProfileRoute`. Prefer the canonical default for initial roster selection when no valid selection exists. Keep every live owner visible until backend migration confirms retirement; preserve group membership, mentions, canonical chats and explicit selections.

## Managed bot avatar and Windows close choice

The canonical local default uses Semantier green `#9fe870` and the `square` shape when no explicit avatar customization exists. Preserve explicit photos, colors, shapes and remote profile identity.

The Windows Close Semantier Agent choice renders through shared ConfirmDialog/Dialog/Button primitives and the current yellow action theme. Keep running is the focused primary action; Quit is secondary and Cancel/Escape leaves the window open. Main owns coalescing, request IDs, exact registered-window/main-frame validation, tray creation/hiding and app.quit. Recover a request made before React mounts from the native snapshot; reject stale, foreign-frame/window and duplicate busy answers. Tray failure remains inline and retryable with the window visible. Choosing background mode changes only this run, not the saved preference. Existing active-work confirmation, session-end/handoff and quit teardown remain with their original owners. This styling change covers the close-choice dialog, not a wholesale native-dialog/style migration.


## Windows packaged update channels

Version & updates reuses the UpdateChannelRow/ListRow/SegmentedControl to select Production or Development for Semantier-owned channel packages. The native update preference owner persists the choice, exposes it even on check failure, and invalidates the prior target. Selecting a stream checks availability only; it does not install, downgrade, reset profiles, enable reporting or start inference. Keep installation and active-work review explicit. Production with no qualified matching release displays the existing no-published-release state. Installed package identity, signer and provenance do not change with the preference. Other publishers and source-checkout Stable/Every commit behavior remain with their existing owners.

## Semantier execution environment and Configuration Center

Use one 32px statusbar environment selector with a readable readiness state. Its single popup owns target selection, Gateway and inference readiness, diagnostics, existing recovery actions, and Manage gateways. Keep active context visible while a new environment connects. The Cloud choice invokes the existing hosted sign-in when needed and activates the requested environment after verified identity and connection. Closing sign-in leaves the active context in place.

The unified Semantier header contains no Settings, account/profile administration, language, theme, HUD or Layout utility. Use the 36 CSS px Asimov header baseline and the existing native macOS titlebar reservations. Move the existing HUD and Layout actions into the statusbar; keep lane toggles, project context, right-aligned domain navigation, contextual pane controls and native captions in the header. The 28 CSS px footer groups Account, Execution environment and Approval Mode, Interface controls, and passive telemetry in that order. Do not add a separate Settings gear, Gateway health trigger, language control, CWD label, profile picker or generic Connected badge.

The footer account avatar opens the existing signed Cloud identity menu. Its User account submenu contains verified identity, Cloud account editing, Cloud Workspace access, and sign-in/out only when supported by actual auth state. Its Settings submenu contains Configuration Center and supported Messaging and Agent profile/Soul destinations, retaining the current settings and session owners. Account edits use the signed Cloud identity independently of the agent credential vault. Configuration Center groups navigation by account and model setup, agent and workspace operation, preferences, and advanced controls, with About last. Wingman profile edits resolve the corresponding roster row and its owning connection. No human profile editor, Billing or Help destination is shown unless the existing host provides it.

The default Semantier theme follows the Runtime unified application shell contract. The Windows application header follows the measured Window Controls Overlay, with a 44 DIP native overlay and three contiguous 44 DIP square caption cells. Keep renderer controls centered on the native caption centerline and preserve the other controls’ existing dimensions; the project selector may use 36 DIP with balanced 4 DIP clearance. macOS keeps native traffic-light reservations. Keep the existing brand size. The trailing edge of the left toggle's hit area aligns to the default expanded lane boundary and holds that position during resize or collapse. The mirrored right toggle sits before the native caption controls. At compact widths, keep both lane toggles and Chat reachable. Use More for the remaining global destinations and keep the project options readable independently of the compact trigger width. The narrow layout can show one overlay at a time. Each toggle reports the currently visible overlay at those widths; the normal-width lanes remain independent. Keep native hit regions and the existing caption face widths. Use the existing popup layer and preserve live Browser and Inspector state in one contextual lane. Each card has at most one local chrome band. Sessions/Wingman and Inspector use a header. Chat uses its full-width bottom-docked composer footer. Collapsing a lane returns its width to the stage. The Sessions/Wingman line tabs retain their localized labels, canonical 2px Action Yellow underline and independent keyboard focus cue. Other themes retain their existing appearance and project entry.

### Unified Semantier shell adaptation (owner direction, 2026-12-05)

The native shell shares the Workspace IA, visual grammar and interaction semantics. Pixel-identical implementation is not required where legitimate native constraints apply. Classify each observed difference as A — approved platform adaptation (preserve), B — unjustified design inconsistency (correct), or C — insufficient comparable evidence (measure before deciding). Preserve only measured platform adaptations: the square Windows caption-button target (44 DIP cells aligned to the 44 DIP overlay), macOS traffic-light reservations, 14px Desktop versus 18px Workspace rendering of the same approved rounded toggle SVG, legitimate native Browser/voice/system chrome and keyboard behavior, responsive drawer behavior, and capabilities that are actually supported on Desktop. Different implementations, inherited upstream defaults, and previously passing tests alone do not justify visual divergence.

Normal-width left and right lane transitions use the shared 220ms `cubic-bezier(0.22,1,0.36,1)` motion, based on the existing Desktop right-lane motion. Preserve independent state, remembered widths, reduced motion and synchronous sash dragging. This shell rule supersedes older native lane-transition timings without changing unrelated control feedback motion.

Use the shared compact full-width composer dock at rest. At comparable viewport/theme/font settings, measure complete row, editor, padding, controls and text baselines. Target 36–40px for the complete resting row where the native editor supports it; the prior 31.08px editor-only measurement is not comparable to Workspace's 44px textarea. Reuse compact ~24px controls, align vertical padding and model/common controls, and let multiline text and attachments expand upward. Preserve native attachment, model, effort, voice, send, stop, error handling and IME behavior; any internal editor difference must be justified by actual platform requirements.

Global navigation keeps title-case 12px medium Sans UI labels and a 2px Action Yellow underline aligned with the bottom of the project selector. The expanded Sessions and contextual work rails each use one integrated 28px recessed header with 8px inline inset, 13px labels, and 24px utility hit areas. Center the labels and glyphs in the same strip. The rail close actions use the same lane state as the global restore controls. Keep the 28px session search and its visible magnifier next to the 24px yellow New session action. Preserve the 250px default left lane, 8px lane gaps and radii, fixed global toggles, native pane docking, and independent rail bodies. Full-page capability destinations belong to global Capabilities navigation. Embedded capability setup retains its local tabs and fixed profile and connection scope.

The unified header keeps the native contextual right-pane control and caption controls with project context and functional navigation. Language, theme, HUD and Layout are footer or Settings-owned actions, not header utilities. Theme toggles the resolved light or dark mode directly through the existing preference owner; Appearance continues to expose system mode.

The native window targets 44 DIP square caption cells. Align the workbench rail tops with the bottom of the application header and center the left 1 by 12 CSS px divider between the measured card edges. The visual gutter is 4 CSS px and the native resizable pane keeps its independent 8 CSS px sash grab band. The space between the right lane toggle and the native caption controls stays clear. Reuse the palette adapter for the recessed rail headers and panel bodies, and keep the stage and command dock on their distinct surface roles.

The compact 28 CSS px status band follows the [canonical footer interaction contract](../../../docs/operational/design.md#compact-global-footer-ui-fix-07). Native icon controls use the approved 24 CSS px ring inside their existing hit targets. The native statusbar shares one bounded neutral highlight for Gateway and Approval Mode dropdown triggers and preserves visible keyboard focus.

The startup recovery dialog uses neutral Asimov surface, border and foreground roles for the notice and expanded details. The small error icon carries the destructive color. Recovery actions keep intrinsic width and use the shared button and disclosure interactions.

Asimov value selects, command menus and searchable dropdowns share an opaque, clipped neutral surface, compact rows, a single selection indicator and visible keyboard focus. Menu-role popovers follow the same contract. Desktop retains its Radix and cmdk interaction owners, including the catalog’s grouped results, favorites, effort and commands. Open header dropdowns return blank drag chrome to ordinary dismissal hit testing until closed. The composer reserves the Voice button and engine-chevron width together for Voice, Send and Stop, with an empty noninteractive slot when the engine menu is absent. The dictation fan has no decorative hint chevron. Browser Ctrl+Enter completes only a bare hostname with .com through the existing navigation owner.

The default and Reset arrangements put Sessions/Wingman, the primary stage, and a contextual work card in three lanes. The contextual strip begins with the tools menu, followed by the optional tool, Browser tabs, Add Browser tab, and the rail close control. Files, Terminal and Git Review replace the single optional tool through the menu. Activating an existing tab retains the optional tool and independent Browser tabs. Tab close remains available through the tab menu and existing shortcuts. Native docking remains available. The global header toggle restores the selected surface, including live terminal and Browser state. The Files and Terminal surfaces and the native Browser guest follow the card’s inner bottom corners. The account avatar owns Configuration Center and supported account/settings destinations. The combined environment popup includes the Gateway diagnostics route and existing recovery actions. The Sessions/Wingman sidebar has no separate branding row.

Project selection follows the Showcase AsimovSelect contract through the native Radix portal adapter. The controlled selection changes only through a user option action. Review scope uses the shared animated, neutral rail treatment for a pressed-choice group, with the native Asimov select below the group’s minimum width.

Desktop's shared `AsimovSelect` implements the Runtime dropdown sizing contract. The surrounding layout sets the trigger width and the compact trigger is 24 CSS px tall. The Radix popup sizes to the option labels, selection indicator, and padding. It uses the lesser of the trigger width and collision-safe available width as its minimum, and the available width as its maximum. Labels use one line when they fit and wrap at natural boundaries when space is tight. Preserve the existing placement, scrolling, focus return, and disabled option behavior.

The Runtime interaction-state contract also applies to native Asimov controls. Unfilled icon utilities use one neutral 1 CSS px inset circle with a transparent interior. The standard face is 32px, and established compact controls keep their smaller faces. The status-bar avatar keeps its 24px footprint and existing hit target. When its 1px muted-text ring is visible, a 1px clear gap separates the ring from the clipped 20px fill. Keyboard focus remains independent of the hover edge. Line tabs change foreground on hover and retain their active underline for selection. Menu and inventory rows use the shared neutral row hover. Preserve native caption behavior and functional source highlighting.

The default dark Semantier theme uses Graphite Blue `#282c32` for recessed controls, global chrome and menus, and `#343a42` for neutral hover and selected inventory rows. Content panels remain `#191c1d`, the canvas remains `#1a1b1e`, and the work stage remains black.

The density refinement keeps Project filtering in the global header. The footer folder menu belongs to the focused session and retains change-directory, copy and permitted reveal actions. An exact local project-root match needs only the folder icon. A different working directory, a different worktree or All sessions uses an explicit CWD label and exposes the full path in the tooltip. The footer device and backend controls retain their existing scope.

Horizontal Asimov tab groups use one square-ended 2px Action Yellow underline at the active label width when real alternatives are present. Pane boundaries, resize sashes, utility separators and drag insertion marks remain visible. Quiet controls, status actions and menu rows use foreground feedback on hover and a separate keyboard focus cue. Windows owns the native caption buttons and their hover painting through Electron Window Controls Overlay. The [Electron 40.10.2 Windows frame patch](patches/electron-40.10.2-windows-square-captions.patch) is the local DEV candidate for Asimov square captions. It opts in through the existing overlay update and keeps Windows responsible for the composed window shape. Apply the [Chromium Views accessibility companion patch](patches/electron-40.10.2-windows-square-captions-chromium-ax.patch) from the Chromium `src` root; it keeps UI Automation caption bounds in physical pixels under Windows text scaling. WSLg renderer captions use the shared header height and glyph feedback.


## Semantier native theme

The default desktop theme ID is `semantier`, displayed as **Semantier**. It is the native adapter of [Semantier's canonical Asimov design law](../../../docs/operational/design.md), whose stable laws and color/type roles take precedence over the legacy glass/elevation guidance above when this theme is active. `src/themes/presets.ts` owns the native palette adapter and terminal ANSI palettes; `src/styles.css` binds the existing desktop surface/control roles. Keep optional legacy and imported presets independent. Do not introduce route-local theme styles.

Light uses the canonical cool neutral surfaces. Dark keeps the primary chat/terminal work stage black and the attached command surfaces on the panel role. Action controls retain visible keyboard focus in the action family. Text entry uses the quiet neutral focus cue on its owning edge, including the attached composer. Intelligence/identity uses a separate green/ink pair, and success/warning/danger/info remain independent. Readable quiet text uses an opaque contrast-safe role. Destructive buttons consume the theme's foreground pair in both appearances. Opaque panels, menus, dialogs and composers use flat borders and no decorative shadow or backdrop blur; this theme does not activate window glass. Explicit native accessibility/window preferences and special-purpose transparent windows retain their existing owners.

The Semantier theme uses bundled Source Sans 3 for Latin functional UI and conversation, with Noto Sans SC as Chinese glyph fallback in one locale-independent priority stack. Manrope is for identity (including the empty-chat wordmark), not routine UI or chat; Latin machine values use bundled JetBrains Mono with slashed zero. The Asimov machine and identity roles explicitly fall back to bundled Noto Sans SC for Chinese glyphs, ahead of system fonts. This applies to shared controls, including mixed-script dropdown and status values. The terminal owns its font stack independently. Actual 400/500/600/700 functional and CJK weights are bundled, with no remote font stylesheet for Semantier. Chat uses a mixed-script-readable line-height (~1.64 at its default size); prefer measured local punctuation fixes over locale-wide font reordering. Controls use the control radius, content the content radius, and panels the panel radius from the canonical law. Semantic circles/binary controls retain their geometry. The shared icon boundary selects Phosphor Thin in Semantier and its accent variants; filled semantic glyphs, native file-type codicons and external service logos retain their roles. Shared primitives retain keyboard, loading, disabled, error and reduced-motion behavior.

New installations and `/skin default` select Semantier. Persisted global/per-profile `nous-alt` picks migrate to `semantier` before first paint; the old preset is absent from the gallery and cannot be resurrected by backend/theme caches. Other explicitly selected presets and light/dark/system choices remain valid. Native titlebar and boot cache follow the same resolved canvas. Accent variants keep the same Asimov geometry and reset cleanly when another preset is chosen.

IA review: **NOT_APPLICABLE** to restructuring. This is a presentation and default-preference replacement for the existing chat/settings tasks; navigation, information order, tool ownership and task flows are preserved. Task-effort acceptance is first launch with no theme setup, direct theme/mode selection in the existing Appearance page, keyboard operation, and persistence across reload. This is not a measured human cognitive-load claim.

Verification: `npx vitest run --project ui src/themes`; `npx tsc -p . --noEmit`; `SEMANTIER_THEME_CDP=<owned-Windows-Chrome-endpoint> node e2e/verify-semantier-theme.mjs`. The rendering fixture uses the production ThemeProvider, AppearanceSettings and shared controls at desktop/narrow widths in both appearances; native installer delivery is a separate check.

The offline `semantier-setup-ch0.exe` uses the same Setup window and installs the adjacent `SemantierAgent.msix` (or the single adjacent MSIX if that filename is absent), independent of the working directory. It rejects missing or ambiguous packages, checks product identity, and delegates signature enforcement to Windows. Build it with `scripts/deploy-ecs.ps1 -LocalSetup -BuildMode Prod`; this mode never publishes.

Cloud account transitions clear the outgoing account's rendered messages, roster selection and Cloud-owned tabs through the existing connection lifecycle. Cached UI preferences are scoped by authenticated user, workspace and organization as well as origin/profile. Local and SSH tabs retain their owners. Late results from the previous account cannot repopulate the view; server-owned conversations and durable work remain unchanged.

Settings → Gateway → Cloud presents Semantier Cloud first. It opens the hosted sign-in through the existing origin-owned native cookie jar, recovers the authenticated workspace and reuses a saved HTTP connection at that origin, preserving its customized label. Service address is editable for regional/self-hosted use. Sign-in cancellation retains the address and never saves a connection or submits a turn. Inherited Hermes Cloud discovery remains available under Other cloud agents; Local/Remote/SSH retain their native connection contracts. Existing Settings primitives and Asimov tokens own this form; EN/ZH/ZH-Hant follow the application locale.

For Workspace HTTP connections, resumed conversations reconcile through authenticated read-only history checks. Online/focus/visibility restoration requests immediate reconciliation; unchanged foreground reads back off from two to thirty seconds and hidden-window checks wait at least two minutes. A changed snapshot uses the existing source-scoped pane recovery handler, without selecting another conversation or submitting a prompt. Closing/changing the connection drops watched snapshots and ignores late reads. Main conversations use the Runtime-owned row cursor for incremental history reads when available, with a full authoritative snapshot at least once per minute to recover changes such as rewind. Native Bot Chat and servers without cursor support retain snapshot reconciliation. Cursors remain scoped to the authenticated connection and conversation.

Bot-authored assistant business messages in the original Main conversation show the server-provided author display name immediately above their content, using existing caption typography and secondary text tokens. Preserve customized names, row IDs and author boundaries during tool folding. User-authored metadata cannot relabel a user message as a Bot; this presentation grants no authority and creates no new conversation destination.

The first explicit Wingman roster open may ensure its canonical Bot Chat through the authenticated Workspace owner. The existing title registry, Native title lock and durable creation identity determine the chat; the renderer supplies no Bot/profile/session identity to the HTTP mutation. Use the existing create/read lifecycle and follow-profile-config policy, without a model submission or a local Wingman profile. Subsequent opens resolve the same title registry.

The agent roster treats group discovery as an optional host capability. An explicit JSON-RPC method-not-found response omits that group section, leaving My Agents available. Supported Native group rooms retain their existing controls; connection and authorization failures remain visible with retry. Never fabricate a successful group capability response to hide an unsupported Cloud operation.

For Semantier Workspace HTTP, an explicit canonical Wingman open from the focused Main pane preserves that Main conversation on the server before navigating. Bind only the same authenticated connection, and keep background refresh/cold recovery read-only. If the user leaves Main during the binding request, completion must not take over navigation. Serialize overlapping explicit bindings so a later open wins. The Native chat keeps its expected server token during ordinary refreshes; a changed token must reject a send rather than silently choosing another Main conversation.

Direct Native sends retain the submitted request identity and use the same scoped cookie owner. Read the Native receipt through authenticated history while waiting for completion; unknown, failed or timed-out work never triggers an automatic resubmit. Completed history retains server row IDs and updates the matching pane through existing recovery, without opening a model turn from synchronization.

The registered Workspace HTTP transport also governs legacy primary/prewarm resolution. Preserve its authenticated workspace scope through the primary descriptor and use the existing HTTP identity owner for readiness. A Cloud HTTP source must not enter Native WebSocket-ticket or Native health-probe setup. Registered Native Local/Remote/SSH and legacy Cloud sources retain their declared transport and existing routing precedence.

Cloud HTTP language preferences use the existing Desktop UI preference storage, keyed by canonical origin plus authenticated user, workspace and organization. They do not proxy Native `/api/config`. Missing identity cannot select an ambient Cloud preference owner; the i18n provider reconciles on identity changes. Local, Remote and SSH retain their existing Native configuration owner.

An explicit Cloud Main-to-Wingman open retains the existing owner connection lease from original-chat binding through canonical chat opening. The binding token must remain on that same connection until it becomes the retained chat owner; releasing a per-request lease between those steps would lose the expected token and force another dial. Superseded opens release the lease and never navigate.

Managed model access is named **Semantier Model Provider** (ZH **Semantier 模型服务**, ZH-Hant **Semantier 模型服務**) in onboarding, model selectors and provider settings. **Semantier Cloud** continues to name the shared Workspace/Runtime connection and Wingman's Cloud source. Provider IDs such as `semantier-cloud`, routes, environment variables, model aliases and account identities remain unchanged; localize presentation through the existing model-service copy owner.

The narrow sidebar overlay uses each pane's existing `tabTitle` callback, matching the full-width strip. Overlay tabs expose their selected state and keyboard focus and support Enter/Space activation; collapsed navigation retains the approved localized Sessions/Wingman labels and the same pane IDs.

Workspace HTTP Stop is bound to the foreground renderer's retained request ID, shared by client aliases of the same authenticated origin/user/workspace/organization and server conversation. Closing another alias cannot discard the sender's pending identity. Main Stop closes that request's finite authenticated stream; it does not authorize a retry or claim server-side termination. Native Wingman Stop waits for the original admission response, then cancels that exact admission through Runtime's canonical profile owner and Native generation guard. Queued cancellation and active interruption retain the Native receipt; UNKNOWN is action-needed, not permission to replay. A stopped chat generation does not cancel the separate durable meeting responsibility. Late Stop requests cannot target a later request in the same conversation.


## Provider → Model → Chat

API Keys presents built-in API-key provider identities only. Saved custom providers remain exclusively in Custom Endpoints, with their existing credentials and configuration intact. One responsive toolbar places **Add Provider** immediately right of Search on wide layouts and keeps it visible at compact widths, including empty/filtered lists; it reuses the profile-owned custom endpoint editor. A provider needs a name, inference base URL and credential (existing local keyless endpoints remain supported); its separate model-list API URL and model are optional. Save preserves Main unless the user explicitly requests a default model. Provider identity remains stable while editing.

Main selects a configured, enabled provider before a model. A missing, unsupported, empty or failed catalog leaves an explicit manual model-ID lane available. A provider switch clears the draft model; it preserves the saved default. Catalog observations retain fresh/cached/stale/missing/unsupported/error provenance; explicitly declared or entered models are labeled unverified. Account eligibility and unavailable-model limits still apply independently.

Composer searches provider and model names, retains provider identity beside manual IDs, and shows empty configured providers with a manual-entry recovery. Live selections are conversation-only; Settings Main owns defaults. The optional **Test Model** action discloses possible tokens/charges and invokes one bounded request through the existing provider client route after confirmation. Connection Test verifies only catalog/authentication; it never implies inference success. Failed tests preserve the conversation and selection. Detailed discovery status belongs to the selected provider, rather than repeated waiting messages across the catalog.

Source/profile changes discard stale form/test completions. Saved credentials stay in backend profile storage; the renderer receives presence/reference metadata only. Manual choices use the existing custom-model preference owner with a connection/profile scope. Existing favorites and visibility preferences continue to reshape only the currently scoped inventory.

Local regression owners: `tests/hermes_cli/test_provider_model_journey.py`, Desktop Settings/Composer tests, and `e2e/provider-model-journey.mjs` against the production canonical gateway through `scripts/provider_model_journey_bridge.py`. The bridge adapts OS transport and supplies a no-cost external provider fixture; it is not an installed Windows/DPAPI/MSIX qualification.

Backup and Auxiliary use the same searchable Provider → Model controls and query-only, source/profile-bound discovery as Main. Search filters loaded options locally; it never requests a catalog per keystroke. Manual IDs remain explicitly unverified and respect provider availability/eligibility. Same-named models retain the selected provider identity. Auxiliary preserves reasoning effort and saves only complete assignments through Apply; provider changes clear only the draft model. Backup edits the entire ordered chain as a draft, including provider, model, reasoning, addition and removal. One Apply commits through ConfigSettings’ scoped serialized persistence owner; Cancel restores the acknowledged chain. Incomplete rows cannot be applied, and failed saves retain the draft for retry. Each row supports Inherit (no entry override), Off and the shared reasoning levels. Each ordered entry places its number and quiet text action Remove (ZH: 移除) together above the controls. Provider, Model and Reasoning have persistent associated labels above their selectors; fields align on wide layouts and stack on compact layouts. Remove changes the draft chain, with Cancel restoring it; it does not delete a provider or credentials. Runtime precedence is entry override, existing per-model override, then global default; returning to the primary restores its original reasoning configuration. Same-provider model edits retain authored routing metadata, and a different provider starts without prior endpoint/credential overrides. Profile/source changes discard picker drafts and stale completions.

The API Keys toolbar reserves the shared focus outline’s full 4px extent above Search inside the settings scrollport. This local inset preserves the top stroke at scroll top in both themes without changing shared overflow or focus-visible styling.

## v0.99 profile, identity and browser repair

Semantier-managed identity is loaded from the distribution’s canonical SOUL asset, including runtime and Codex fallbacks. Refresh only recognized managed text; retain user-authored instructions and explicit custom personas. New profiles use that same template.

Browser backend selection is independent of real-browser cookie/login consent. Installed built-in Chromium is the default; system Chrome, Edge, Brave, Brave Origin and Chromium remain discoverable explicit alternatives. Discovery never saves a choice. Saved system/cloud choices survive restart. Missing built-in Chromium falls back to an available system executable with a diagnostic and an isolated profile.

Native profile deletion is a host mutation: the target is in the URL path and Electron requests a purpose-bound default-owner grant. Do not add a profile query to this request. The backend continues rejecting ordinary profile grants, conflicting scope selectors, default deletion, browser origins and replayed grants. Refresh profile lists only after successful backend confirmation.


### Browser context in Desktop chat

A URL clicked in chat opens a Browser Pane tab owned by the current conversation. In the default Semantier theme, the contextual card’s tabs switch between native work surfaces while preserving their context. The separate right rail toggle controls visibility. Other themes retain the Browser action in the chat toolbar. Navigating or activating a tab establishes the conversation's current page. References such as “the website” use that selected page when the model requests browser work. With no matching page, the assistant asks which page the user means. Ordinary replies do not capture preview context or run browser-intent inference. The Gateway verifies the live page and session owner before using a browser tool.

### Semantier provider authorization inside Browser Pane (2026-11-12)

The Semantier Model Provider sign-in action first opens the configured Cloud login/signup entry in an owned Browser Pane tab, even when native provider discovery or device authorization is unavailable. A selected Workspace HTTP connection uses its own origin; native profiles use their configured portal origin, with the public Semantier Cloud entry available when native settings cannot be read. Workspace account browsing does not initiate a native device installation. Native profiles then continue through the backend-issued device verification URL in an owned Billing tab. It works before model configuration; no inference turn, external-browser fallback or profile-cookie import is required. Reuse only the exact owned Billing target or create a separate tab; retain other guests and agent bindings. The pending flow is non-blocking beside the pane. Other providers keep their existing OAuth behavior. Installation preserves the previous working default until explicit model confirmation, and catalog/readiness recovery never restarts device authorization for transient read failures. Canonical Billing UI/auth details remain in Runtime's derived Billing specifications.

Semantier Cloud Composer selections belong to the current draft or live session. Starting a fresh chat clears that Cloud override and lets Settings supply the new default. Existing live/stored sessions and BYOK sticky selections retain their current behavior. Cloud choices must not display the legacy persistent-pin message.

### Semantier Billing navigation

Semantier-owned Billing, package, top-up, order and readiness links open in the existing Browser Pane, scoped to the initiating profile/session/runtime. Settings closes through its normal return callback after opening a task. Signup/login and same-origin redirects stay in that pane. The Browser Pane toolbar retains explicit external navigation. Billing entry metadata is presentation only; it cannot select an account or grant device access. A fixed same-origin return hash closes only the visible originating pane and focuses its chat, without activation, credential installation or automatic navigation. Workspace Billing returns to Workspace Chat.

### Capability discovery controls

Skills & Tools uses the shared `SegmentedControl` with `animated` for the Asimov List/Cards group. Its one active primary-colored indicator slides within the group; reduced motion settles immediately, and native button focus/pressed state remain intact. Other segmented-control callers retain their existing appearance by default.

The page search returns scoped Skills, Toolsets, installed/catalog Plugins, Connectors and Marketplace matches together in labeled groups. It composes the existing read/catalog owners; unavailable sources retain their own error/retry and do not hide installed matches. Selecting a match opens its existing tab/inspector; Back to search restores the query and search focus. Navigation does not install or enable anything.
