import { atom } from 'nanostores'
import type { ReactNode } from 'react'

export const $wingmanReviewInspector = atom<ReactNode>(null)
export const $wingmanWorkRail = atom<ReactNode>(null)

export const wingmanReviewEnabled =
  import.meta.env.DEV &&
  import.meta.env.VITE_WINGMAN_IA_REVIEW === '1' &&
  Boolean(import.meta.env.VITE_WINGMAN_IA_SCENARIOS)

export const $wingmanReviewAssignments = atom<{ id: string; goal: string }[]>([])

export function submitWingmanReview(goal: string): boolean {
  const text = goal.trim()

  if (!wingmanReviewEnabled || !text || text.startsWith('/')) {return false}
  $wingmanReviewAssignments.set([...$wingmanReviewAssignments.get(), {
    id: `WIA-${crypto.randomUUID()}`,
    goal: text
  }])

  return true
}
