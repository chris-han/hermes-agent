import { fireEvent, render, screen } from '@testing-library/react'
import { useRef, useState } from 'react'
import { expect, it, vi } from 'vitest'

import { AllocationPlot } from './allocation-plot'
import { PendingComparison, ReviewSummary, useSourceInspection } from './review-inspection'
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

it('places context in the global Inspector even when the page has no custom left rail', () => {
  const panes = createTaskPanes()
  const tree = (open: boolean) => <>
    <panes.Pane side="sidebar"><span>Sessions</span></panes.Pane>
    <panes.Pane side="inspector"><span>Default Inspector</span></panes.Pane>
    {open && <panes.Inspector revealOnMount={false}>Exact execution context</panes.Inspector>}
  </>

  const view = render(tree(true))
  expect(screen.getByText('Sessions')).toBeTruthy()
  expect(screen.getByText('Exact execution context').closest('[data-slot="workspace-global-inspector"]')).toBeTruthy()
  expect(screen.queryByText('Default Inspector')).toBeNull()
  view.rerender(tree(false))
  expect(screen.getByText('Default Inspector')).toBeTruthy()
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

it('returns to the exact mounted citation and preserves scroll and the inspector draft', () => {
  function Review() {
    const [source, setSource] = useState(false)
    const reader = useRef<HTMLDivElement>(null)
    const nav = useSourceInspection('workspace/subject', () => reader.current)

    return <>
      <textarea aria-label="opinion" />
      <div onKeyDown={e => {
        if (source && e.key === 'Escape') {nav.restore(() => setSource(false))}
      }} ref={reader} tabIndex={-1}>
        {source ? <p>Original</p> : ['one', 'two'].map(id =>
          <button id={id} key={id} onClick={() => nav.open(id, () => setSource(true))}>Same clause</button>)}
      </div>
    </>
  }

  vi.useFakeTimers()

  try {
    render(<Review />)
    fireEvent.change(screen.getByLabelText('opinion'), { target: { value: 'unfinished' } })
    const trigger = screen.getAllByText('Same clause')[1]!
    const stage = trigger.parentElement!
    stage.scrollTop = 125
    trigger.focus()
    fireEvent.click(trigger)
    vi.advanceTimersToNextFrame()
    expect(stage.ownerDocument.activeElement).toBe(stage)
    stage.scrollTop = 4
    fireEvent.keyDown(stage, { key: 'Escape' })
    vi.advanceTimersToNextFrame()
    expect(stage.ownerDocument.activeElement).toBe(screen.getAllByText('Same clause')[1])
    expect(stage.scrollTop).toBe(125)
    expect(screen.getByDisplayValue('unfinished')).toBeTruthy()
  } finally { vi.useRealTimers() }
})

it('distinguishes the proposed answer, current reviewer and superseded basis from input edits', () => {
  const renderSummary = (pending: boolean) => <>
    <ReviewSummary judgment="Reviewer — still disputed" previous={<summary>Previous version</summary>}
      proposal="Proposed answer" status="Exception missing" />
    <PendingComparison pending={pending}>Edited terms</PendingComparison>
  </>

  const view = render(renderSummary(true))
  expect(screen.getByText('Proposed answer').dataset.reviewPart).toBe('proposal')
  expect(screen.getByText('Reviewer — still disputed').dataset.reviewPart).toBe('judgment')
  expect(screen.getByText('Previous version').closest('details')?.open).toBe(false)
  expect(screen.getAllByRole('status')).toHaveLength(2)
  view.rerender(renderSummary(false))
  expect(screen.getByRole('status').textContent).toBe('Exception missing')
})

it('keeps ordinary Files when only the left task rail is published and projects task deliveries independently', () => {
  const panes = createTaskPanes()
  const allow = vi.fn(() => true)
  const reveal = vi.fn()
  panes.bind(reveal, () => allow)
  function Body({ scope }: { scope?: string }) {
    return <>
      <panes.Rail title="Inputs">Materials</panes.Rail>
      <panes.Pane side="files">Authorized project files</panes.Pane>
      {scope && <panes.Files labels={{ deliverables: 'Deliverables', projectFiles: 'Project files' }} scope={scope}>
        <span>Receipt {scope}</span>
      </panes.Files>}
    </>
  }
  const view = render(<Body />)
  expect(screen.getByText('Authorized project files')).toBeTruthy()
  view.rerender(<Body scope="A" />)
  expect(screen.getByText('Receipt A').closest('[data-slot="workspace-global-task-files"]')).toBeTruthy()
  expect(reveal).not.toHaveBeenCalled()
  const before = panes.captureDeliveryIntent()
  fireEvent.click(screen.getByRole('button', { name: 'Project files' }))
  expect(screen.getByText('Authorized project files')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', { name: 'Deliverables' }))
  expect(before()).toBe(false)
  const old = panes.captureDeliveryIntent()
  view.rerender(<Body scope="B" />)
  expect(old()).toBe(false)
  expect(screen.queryByText('Receipt A')).toBeNull()
  expect(screen.getByText('Receipt B')).toBeTruthy()
  expect(reveal).not.toHaveBeenCalled()
  view.rerender(<Body />)
  expect(screen.getByText('Authorized project files')).toBeTruthy()
})
