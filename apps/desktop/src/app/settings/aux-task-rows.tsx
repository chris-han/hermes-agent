import { catalogModelMetadata, isReasoningEffort, type ModelOptionProvider } from '@hermes/shared'
import { type ReactNode, useCallback, useMemo } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import type { AuxiliaryTaskAssignment, ModelAssignmentRequest } from '@/types/hermes'

import { useDeepLinkHighlight } from './use-deep-link-highlight'

// Built-in auxiliary tasks, in the order `_AUX_TASK_SLOTS` (hermes_cli/web_server_config.py)
// serves them. Friendly labels and hints come from i18n `m.tasks`; raw task keys (vision,
// mcp, …) are opaque to most users. Plugin-registered tasks are not listed here: the backend
// appends them to `/api/model/auxiliary` with their own `label`/`hint` (see `auxTaskRows`).
interface AuxTaskMeta {
  key: string
  /** Server-declared copy for a plugin task; built-ins resolve through i18n instead. */
  label?: string
  hint?: string
  /** Plugin task that follows this slot until it is pinned itself. */
  inheritFrom?: string
}

const AUX_TASKS: readonly AuxTaskMeta[] = [
  { key: 'vision' },
  { key: 'compression' },
  { key: 'skills_hub' },
  { key: 'approval' },
  { key: 'mcp' },
  { key: 'title_generation' },
  { key: 'review' },
  { key: 'voice_chat' },
  // Same three canonical slots the backend serves but the list below used to
  // omit (#97297): triage_specifier, kanban_decomposer, profile_describer.
  { key: 'triage_specifier' },
  { key: 'kanban_decomposer' },
  { key: 'profile_describer' },
  { key: 'curator' }
]

// Rows to render: the built-ins above, then every task the backend reported that is not a
// built-in — i.e. plugin-registered auxiliary tasks (PluginContext.register_auxiliary_task),
// which arrive with the plugin's own label/hint and inherited base. Older backends never send
// extra rows, so this is a no-op against them. Built-ins stay first so the layout is stable.
export function auxTaskRows(tasks: readonly AuxiliaryTaskAssignment[] | undefined): AuxTaskMeta[] {
  const builtin = new Set(AUX_TASKS.map(meta => meta.key))

  const extra = (tasks ?? [])
    .filter(entry => !builtin.has(entry.task))
    .map(entry => ({
      key: entry.task,
      label: entry.label || entry.task,
      hint: entry.hint || '',
      inheritFrom: entry.inherit_from || undefined
    }))

  return extra.length ? [...AUX_TASKS, ...extra] : [...AUX_TASKS]
}

/** The rows plus a label resolver that knows plugin tasks (i18n for built-ins, server copy else). */
export function useAuxTaskRows(
  tasks: readonly AuxiliaryTaskAssignment[] | undefined,
  list: { loading: boolean; visible: boolean }
) {
  const { t } = useI18n()
  const labels = t.settings.model.tasks
  const auxRows = useMemo(() => auxTaskRows(tasks), [tasks])

  // Deep link from the vision Capabilities detail (?tab=config:model&aux=vision):
  // scroll the auxiliary task row into view and flash it once the list loads.
  useDeepLinkHighlight({
    elementId: task => `aux-task-${task}`,
    param: 'aux',
    ready: task => list.visible && !list.loading && auxRows.some(meta => meta.key === task)
  })

  const auxiliaryTaskLabel = useCallback(
    (key: string) => labels[key]?.label ?? auxRows.find(meta => meta.key === key)?.label ?? key,
    [labels, auxRows]
  )

  return { auxRows, auxiliaryTaskLabel }
}

/**
 * Route line of one auxiliary-model row: the pinned route, "auto · use main model", or, for an
 * unpinned plugin task registered with `inherit_from`, `inherits <Base> · <route it resolves to>`.
 */
export function AuxTaskRouteSummary({
  current,
  inheritLabel
}: {
  current?: AuxiliaryTaskAssignment
  inheritLabel?: string
}) {
  const { t } = useI18n()
  const m = t.settings.model
  const isAuto = !current || !current.provider || current.provider === 'auto'
  const effective = current?.effective
  const effort = current?.reasoning_effort

  const effectiveRoute =
    effective?.provider && effective.provider !== 'auto'
      ? `${effective.provider} · ${effective.model || m.providerDefault}`
      : m.autoUseMain

  const autoLine = inheritLabel ? `${m.inheritsFrom(inheritLabel)} · ${effectiveRoute}` : m.autoUseMain

  return (
    <span className="font-mono text-[0.68rem]">
      {isAuto ? (current?.managed_explicit ? t.common.notSet : autoLine) : `${current.provider} · ${current.model || m.providerDefault}`}
      {!isAuto && current.base_url && <span className="text-muted-foreground"> · {current.base_url}</span>}
      {effort && (
        <span className="text-muted-foreground">
          {' · '}
          {effort === 'none'
            ? `${m.reasoning} ${m.reasoningOff}`
            : isReasoningEffort(effort)
              ? t.shell.modelOptions[effort]
              : effort}
        </span>
      )}
    </span>
  )
}

/** The generic routing and reasoning controls do not apply to an explicit managed slot. */
export function AuxStandardControls({ current, children }: { current?: AuxiliaryTaskAssignment; children: ReactNode }) {
  return current?.managed_explicit ? null : <>{children}</>
}

export function auxSelectionIdentity(current: AuxiliaryTaskAssignment | undefined, provider: ModelOptionProvider | undefined, model: string) {
  const profile = current?.managed_explicit ? catalogModelMetadata(provider, model) : undefined
  return { accountId: profile?.account_id, revision: profile?.revision }
}

export function auxControlState({ current, draft, applying, providerReady, eligibilityUnknown, unavailable }: {
  current?: AuxiliaryTaskAssignment
  draft: { provider: string; model: string; accountId?: string; revision?: string }
  applying: boolean
  providerReady: boolean
  eligibilityUnknown: boolean
  unavailable: boolean
}) {
  const managed = current?.managed_explicit === true
  return {
    providerDisabled: applying || managed,
    applyDisabled: !draft.provider || !draft.model || eligibilityUnknown || unavailable || !providerReady || applying ||
      (managed && (!draft.accountId || !draft.revision))
  }
}

/** Route that puts a pinned inheriting plugin slot back on its base: "auto" + no model on such a
 *  slot means "no preference here" (agent/auxiliary_task_config.py::_layer_over_inherited). */
export const AUX_FOLLOW_BASE: Omit<ModelAssignmentRequest, 'scope' | 'task'> = {
  model: '',
  provider: 'auto',
  reasoning_effort: null
}

/** "Set to main": pin a slot to the main model (plus the endpoint a custom/local main needs). */
export function auxMainRoute(
  main: { model: string; provider: string },
  endpointFor: (provider: string) => object
): Omit<ModelAssignmentRequest, 'scope' | 'task'> {
  return { model: main.model, provider: main.provider, ...endpointFor(main.provider) }
}

/** "Follow <Base>" on a pinned plugin slot registered with `inherit_from`. */
export function AuxFollowBaseButton({
  baseLabel,
  disabled,
  onFollow
}: {
  baseLabel: string
  disabled: boolean
  onFollow: () => void
}) {
  const { t } = useI18n()

  return (
    <Button disabled={disabled} onClick={onFollow} size="sm" variant="text">
      {t.settings.model.followTask(baseLabel)}
    </Button>
  )
}
