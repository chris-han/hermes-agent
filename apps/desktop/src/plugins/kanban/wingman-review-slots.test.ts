import { afterEach, describe, expect, it, vi } from 'vitest'

describe('Wingman Chat review', () => {
  afterEach(() => {
    vi.unstubAllEnvs()
    vi.resetModules()
  })

  it.each([
    [false, '1', '[]'],
    [true, '0', '[]'],
    [true, '1', '']
  ])('refuses synthetic assignments without all review gates (%s, %s, %s)', async (dev, flag, scenarios) => {
    vi.stubEnv('DEV', dev)
    vi.stubEnv('VITE_WINGMAN_IA_REVIEW', flag)
    vi.stubEnv('VITE_WINGMAN_IA_SCENARIOS', scenarios)
    const review = await import('./wingman-review-slots')

    expect(review.wingmanReviewEnabled).toBe(false)
    expect(review.submitWingmanReview('Review fictional sources')).toBe(false)
    expect(review.$wingmanReviewAssignments.get()).toEqual([])
  })

  it('records a renderer-local responsibility only when explicitly activated', async () => {
    vi.stubEnv('DEV', true)
    vi.stubEnv('VITE_WINGMAN_IA_REVIEW', '1')
    vi.stubEnv('VITE_WINGMAN_IA_SCENARIOS', '[]')
    const review = await import('./wingman-review-slots')

    expect(review.wingmanReviewEnabled).toBe(true)
    expect(review.submitWingmanReview('/resume')).toBe(false)
    expect(review.submitWingmanReview('Review fictional sources')).toBe(true)
    expect(review.$wingmanReviewAssignments.get()).toEqual([
      { id: expect.stringMatching(/^WIA-/), goal: 'Review fictional sources' }
    ])
  })
})
