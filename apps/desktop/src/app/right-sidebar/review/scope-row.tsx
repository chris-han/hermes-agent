import { useStore } from '@nanostores/react'
import { useContext } from 'react'

import { AsimovSelect } from '@/components/asimov/asimov-select'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { TabDropdown } from '@/components/ui/tab-dropdown'
import type { HermesReviewScope } from '@/global'
import { useI18n } from '@/i18n'
import { AsimovIconContext } from '@/lib/icons'
import { $reviewScope, clearReviewSelection, refreshReview } from '@/store/review'

function selectScope(id: HermesReviewScope) {
  $reviewScope.set(id)
  clearReviewSelection()
  void refreshReview()
}

/** Scope switcher row under the Review header. Label + tabs + icons can't share
 *  the 28px header in a pane that narrows to 10rem, so the tabs get their own
 *  row; below their natural width it collapses to the app's narrow-width tab
 *  dropdown rather than ellipsizing every option. */
export function ReviewScopeRow() {
  const { t } = useI18n()
  const c = t.statusStack.coding
  const asimov = useContext(AsimovIconContext)
  const scope = useStore($reviewScope)

  const options: { id: HermesReviewScope; label: string }[] = [
    { id: 'uncommitted', label: c.scopeUncommitted },
    { id: 'branch', label: c.scopeBranch },
    { id: 'lastTurn', label: c.scopeLastTurn }
  ]

  return (
    <div className="@container shrink-0 px-2 pb-1.5" data-suppress-pane-reveal-side="">
      <SegmentedControl<HermesReviewScope>
        animated={asimov}
        className="hidden w-full auto-cols-[minmax(0,auto)] @[13.5rem]:grid [&>button]:px-2"
        onChange={selectScope}
        options={options}
        value={scope}
        variant={asimov ? 'asimov-rail' : undefined}
      />
      <div className="flex h-[1.5625rem] items-center pl-1.5 @[13.5rem]:hidden">
        {asimov ? (
          <AsimovSelect
            label={c.review}
            onValueChange={value => {
              const option = options.find(entry => entry.id === value)

              if (option) {
                selectScope(option.id)
              }
            }}
            options={options.map(({ id, label }) => ({ value: id, label }))}
            value={scope}
          />
        ) : (
          <TabDropdown
            align="start"
            items={options.map(option => ({
              active: option.id === scope,
              id: option.id,
              label: option.label,
              onSelect: () => selectScope(option.id)
            }))}
          />
        )}
      </div>
    </div>
  )
}
