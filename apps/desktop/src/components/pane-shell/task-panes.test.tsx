import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { AllocationPlot } from './allocation-plot'
import { createTaskPanes } from './task-panes'

it('preserves typed review drafts through folding and can inspect without stealing focus on entry', () => {
  const panes = createTaskPanes()
  const show = vi.fn()
  panes.bind(show)

  function app(folded: boolean) {
    return <>
      <panes.Title fallback="Sessions" />
      {!folded && <panes.Pane side="inspector">Default</panes.Pane>}
      <panes.Rail title="Diligence">Sources</panes.Rail>
      <panes.Inspector revealOnMount={false}><textarea aria-label="Judgment" /></panes.Inspector>
    </>
  }

  const view = render(app(false))
  expect(screen.getByText('Diligence')).toBeTruthy()
  expect(show).not.toHaveBeenCalled()
  fireEvent.change(screen.getByLabelText('Judgment'), { target: { value: 'Annex missing' } })
  view.rerender(app(true))
  expect(screen.queryByLabelText('Judgment')).toBeNull()
  panes.reveal('inspector')
  expect(show).toHaveBeenCalledWith('inspector')
  view.rerender(app(false))
  expect(screen.getByDisplayValue('Annex missing')).toBeTruthy()
})

it('projects only supplied vertices and distinguishes an off-chart point from a missing region', () => {
  const label = 'Allocation'
  const vertices: [number, number][] = [[2000, 0], [10000, 0], [2000, 8000]]
  const plot = render(<AllocationPlot label={label} vertices={vertices} x={3000} y={4500} />)
  const region = screen.getByRole('img', { name: label })
  expect(region.querySelector('span')?.style.left).toBe('30%')
  expect(region.querySelector('span')?.style.bottom).toBe('45%')
  plot.rerender(<AllocationPlot label={label} vertices={vertices} x={-1} y={100} />)
  expect(region.querySelector('span')).toBeNull()
  plot.rerender(<AllocationPlot label={label} vertices={null} x={0} y={0} />)
  expect(screen.queryByRole('img')).toBeNull()
})

it('marks a saved comparison point distinctly from the current point on the same axes', () => {
  const plot = render(
    <AllocationPlot
      baseline={[1000, 4500]} label="Funding"
      vertices={[[2000, 0], [10000, 0], [2000, 8000]]} x={2000} y={3000}
    />
  )

  const marker = plot.container.querySelector<HTMLElement>('[data-point="baseline"]')
  expect(marker?.style.left).toBe('10%')
  expect(marker?.style.bottom).toBe('45%')
  expect(plot.container.querySelector('[data-point="selected"]')).toBeTruthy()
  const panes = createTaskPanes()
  const reveal = vi.fn()
  panes.bind(reveal)
  panes.reveal('sidebar')
  expect(reveal).toHaveBeenCalledWith('sidebar')
})
