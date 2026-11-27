import { useSyncExternalStore } from 'react'

import { getLedProgressGeometry } from './led-progress-geometry'

interface LedProgressBarProps {
  value?: number
  totalSegments?: number
  className?: string
  label: string
}

function getPixelRatio() {
  return Number.isFinite(window.devicePixelRatio) && window.devicePixelRatio > 0 ? window.devicePixelRatio : 1
}

function subscribePixelRatio(onChange: () => void) {
  let query: MediaQueryList | undefined

  const update = () => {
    query?.removeEventListener('change', update)
    query = window.matchMedia?.(`(resolution: ${getPixelRatio()}dppx)`)
    query?.addEventListener('change', update)
    onChange()
  }

  update()
  window.addEventListener('resize', update)

  return () => {
    query?.removeEventListener('change', update)
    window.removeEventListener('resize', update)
  }
}

const getServerPixelRatio = () => 1

export function LedProgressBar({ value, totalSegments = 24, className, label }: LedProgressBarProps) {
  const pixelRatio = useSyncExternalStore(subscribePixelRatio, getPixelRatio, getServerPixelRatio)
  const geometry = getLedProgressGeometry(totalSegments, pixelRatio)
  const normalized = value !== undefined && Number.isFinite(value) ? Math.max(0, Math.min(100, value)) : 0
  const activeSegments = Math.round((normalized / 100) * geometry.count)

  return (
    <div
      aria-label={label}
      aria-valuenow={value === undefined ? undefined : normalized}
      className="inline-block align-middle"
      role="progressbar"
      style={{ width: geometry.trackWidth, flex: 'none' }}
    >
      <div
        className={`flex bg-transparent ${className ?? ''}`}
        data-indeterminate={value === undefined || undefined}
        style={{
          width: geometry.trackWidth,
          gap: geometry.gap,
          flex: 'none'
        }}
      >
        {Array.from({ length: geometry.count }, (_, index) => (
          <span
            aria-hidden="true"
            className="block h-full shrink-0 transition-colors duration-150 motion-reduce:transition-none"
            data-active={index < activeSegments}
            data-slot="led-progress-segment"
            key={index}
            style={{
              animationDelay: `${index * 45}ms`,
              backgroundColor:
                index < activeSegments ? 'currentColor' : 'color-mix(in srgb, currentColor 12%, transparent)',
              width: geometry.segmentWidth,
              minWidth: geometry.segmentWidth,
              maxWidth: geometry.segmentWidth,
              flexBasis: geometry.segmentWidth
            }}
          />
        ))}
      </div>
    </div>
  )
}
