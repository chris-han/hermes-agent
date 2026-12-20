/** Tender and other allocation views supply exact basis points and a governed slice. */
export function AllocationPlot({ vertices, x, y, baseline, label }: {
  vertices: readonly (readonly number[])[] | null | undefined
  baseline?: readonly [number, number]
  x: unknown
  y: unknown
  label: string
}) {
  if (!vertices?.length) {return null}
  const percent = (bp: number) => `${bp / 100}%`
  const polygon = vertices.map(([a, b]) => `${percent(a)} ${percent(10000 - b)}`).join(', ')
  const inRange = (value: unknown): value is number => typeof value === 'number' && value >= 0 && value <= 10000

  return (
    <div aria-label={label} role="img" style={{
      position: 'relative', height: 150, maxWidth: 360,
      borderInlineStart: '1px solid currentColor', borderBlockEnd: '1px solid currentColor'
    }}>
      <div style={{ position: 'absolute', inset: 0, background: 'currentColor', opacity: 0.18, clipPath: `polygon(${polygon})` }} />
      {baseline && inRange(baseline[0]) && inRange(baseline[1]) && (
        <span data-point="baseline" style={{
          position: 'absolute', left: percent(baseline[0]), bottom: percent(baseline[1]),
          border: '2px solid currentColor', width: 14, height: 14, transform: 'translate(-50%, 50%)'
        }} />
      )}
      {inRange(x) && inRange(y) && (
        <span data-point="selected" style={{
          position: 'absolute', left: percent(x), bottom: percent(y), borderRadius: '50%',
          background: 'currentColor', width: 8, height: 8, transform: 'translate(-50%, 50%)'
        }} />
      )}
    </div>
  )
}
