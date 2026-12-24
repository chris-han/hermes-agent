/** User-facing choice, independent of reactive layout reveal. */
export type RightPaneChoice = 'automatic' | 'files' | 'other' | 'closed'

export function createRightPaneDeliveryIntent() {
  let revision = 0
  let choice: RightPaneChoice = 'automatic'

  return {
    record(next: Exclude<RightPaneChoice, 'automatic'>) {
      choice = next
      revision += 1
    },
    capture() {
      const captured = revision
      const eligible = choice === 'automatic' || choice === 'files'

      return () => eligible && captured === revision
    },
  }
}

export const rightPaneDeliveryIntent = createRightPaneDeliveryIntent()
export const recordRightPaneChoice = rightPaneDeliveryIntent.record
