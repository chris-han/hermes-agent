import { useStore } from '@nanostores/react'
import { useEffect, useEffectEvent, useRef } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { iconSize, Loader2, Volume2, VolumeX } from '@/lib/icons'
import { cn } from '@/lib/utils'
import { stopVoicePlayback } from '@/lib/voice-playback'
import { $voicePlayback } from '@/store/voice-playback'

import type { VoiceActivityState } from './types'

type BrowserAudioContext = typeof AudioContext

interface ElementAnalyser {
  analyser: AnalyserNode
}

const elementAnalysers = new WeakMap<HTMLAudioElement, ElementAnalyser>()
let playbackAudioContext: AudioContext | null = null

function getPlaybackAudioContext(): AudioContext | null {
  if (playbackAudioContext && playbackAudioContext.state !== 'closed') {
    return playbackAudioContext
  }

  const audioWindow = window as Window & { webkitAudioContext?: BrowserAudioContext }
  const AudioContextCtor = window.AudioContext || audioWindow.webkitAudioContext

  if (!AudioContextCtor) {
    return null
  }

  playbackAudioContext = new AudioContextCtor()

  return playbackAudioContext
}

function formatElapsed(seconds: number) {
  const safeSeconds = Math.max(0, Math.floor(seconds))
  const minutes = Math.floor(safeSeconds / 60)
  const remainingSeconds = safeSeconds % 60

  return `${minutes}:${remainingSeconds.toString().padStart(2, '0')}`
}

export function VoiceElapsedText({ seconds }: { seconds: number }) {
  return <span aria-hidden="true" className="font-mono text-xs tabular-nums text-muted-foreground">{formatElapsed(seconds)}</span>
}

// The recorder already owns the audio stream. Keep just a few seconds of
// peak levels and paint them without re-rendering the editor on every tick.
export function VoiceLevelWaveform({ level, backdrop = false }: { level: number; backdrop?: boolean }) {
  const path = useRef<SVGPathElement>(null)
  const readLevel = useEffectEvent(() => level)

  useEffect(() => {
    const trace = path.current

    if (!trace) {return}
    const history: number[] = []
    const motion = window.matchMedia?.('(prefers-reduced-motion: reduce)')

    const paint = () => {
      const count = Math.max(1, Math.floor((trace.ownerSVGElement?.clientWidth ?? 0) / 5))
      const amplitude = Math.min(1, Math.sqrt(Math.max(0, readLevel())))
      history.push(amplitude)

      if (history.length > count) {history.splice(0, history.length - count)}
      let line = ''

      for (let i = 0; i < count; i++) {
        const sample = motion?.matches ? 0 : (history[history.length - 1 - i] ?? 0)
        const height = 0.25 + (backdrop ? 8 : 9) * sample
        line += 'M' + ((count - i) * 5 - 3) + ' ' + ((backdrop ? 10 : 11) - height) + 'v' + (height * 2)
      }

      trace.setAttribute('d', line)
    }

    paint()
    const timer = window.setInterval(paint, 55)

    return () => window.clearInterval(timer)
  }, [backdrop])

  return (
    <svg aria-hidden="true" className={backdrop ? undefined : 'h-[22px] min-w-0 flex-1'} data-slot={backdrop ? 'duplex-level-backdrop' : 'dictation-waveform'}>
      <path ref={path} stroke="currentColor" strokeLinecap="round" strokeWidth="2.25" />
    </svg>
  )
}

function getElementAnalyser(audioElement: HTMLAudioElement): ElementAnalyser | null {
  let entry = elementAnalysers.get(audioElement)

  if (!entry) {
    const context = getPlaybackAudioContext()

    if (!context) {
      return null
    }

    const source = context.createMediaElementSource(audioElement)
    const analyser = context.createAnalyser()

    analyser.fftSize = 512
    analyser.smoothingTimeConstant = 0.65
    source.connect(analyser)
    analyser.connect(context.destination)
    entry = { analyser }
    elementAnalysers.set(audioElement, entry)
  }

  void playbackAudioContext?.resume()

  return entry
}

const WAVE_W = 88
const WAVE_H = 16
const BAR_W = 2
const BAR_GAP = 5
const STEP = BAR_W + BAR_GAP
const BARS = Math.floor((WAVE_W + BAR_GAP) / STEP)
const X0 = Math.round((WAVE_W - (BARS * STEP - BAR_GAP)) / 2)

function PlaybackWaveform({ audioElement }: { audioElement: HTMLAudioElement | null }) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null)

  useEffect(() => {
    const canvas = canvasRef.current

    if (!canvas || !audioElement) {
      return
    }

    const entry = getElementAnalyser(audioElement)
    const ctx = canvas.getContext('2d')

    if (!entry || !ctx) {
      return
    }

    const dpr = Math.max(1, window.devicePixelRatio || 1)
    const { analyser } = entry
    const buf = new Uint8Array(analyser.frequencyBinCount)
    const hi = Math.floor(buf.length * 0.9)

    canvas.width = Math.round(WAVE_W * dpr)
    canvas.height = Math.round(WAVE_H * dpr)
    canvas.style.width = `${WAVE_W}px`
    canvas.style.height = `${WAVE_H}px`
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.imageSmoothingEnabled = false
    ctx.fillStyle = getComputedStyle(canvas).color

    let raf = 0

    const tick = () => {
      analyser.getByteFrequencyData(buf)
      ctx.clearRect(0, 0, WAVE_W, WAVE_H)

      for (let i = 0; i < BARS; i++) {
        const a = Math.floor((i / BARS) * hi)
        const b = Math.floor(((i + 1) / BARS) * hi)
        let peak = 0

        for (let j = a; j < b; j++) {
          peak = Math.max(peak, buf[j] ?? 0)
        }

        const amp = Math.sqrt(peak / 255)
        const bh = Math.max(3, Math.round((0.18 + amp * 0.82) * WAVE_H))
        ctx.fillRect(X0 + i * STEP, Math.round((WAVE_H - bh) / 2), BAR_W, bh)
      }

      raf = requestAnimationFrame(tick)
    }

    tick()

    return () => cancelAnimationFrame(raf)
  }, [audioElement])

  return <canvas aria-hidden="true" className="block h-4 w-[88px]" ref={canvasRef} />
}

export function VoiceActivity({ state }: { state: VoiceActivityState }) {
  const { t } = useI18n()

  if (state.native || state.status === 'idle') {
    return null
  }

  const recording = state.status === 'recording'
  const title = recording ? t.composer.dictating : t.composer.transcribing

  return (
    <div
      aria-live="polite"
      className="flex min-w-0 items-center gap-2 px-1 text-xs text-foreground"
      role="status"
    >
      <span className="sr-only">{title}</span>
      <span aria-hidden="true" className="shrink-0 font-mono text-xs tabular-nums">
        {formatElapsed(state.elapsedSeconds)}
      </span>
      {recording ? (
        <VoiceLevelWaveform level={state.level} />
      ) : (
        <span aria-hidden="true" className="truncate text-muted-foreground">{title}</span>
      )}
      {recording && state.partial && (
        <span aria-hidden="true" className="max-w-1/2 truncate" title={state.partial}>{state.partial}</span>
      )}
    </div>
  )
}

export function VoicePlaybackActivity() {
  const { t } = useI18n()
  const playback = useStore($voicePlayback)

  if (playback.status === 'idle') {
    return null
  }

  const preparing = playback.status === 'preparing'

  const title = preparing
    ? t.composer.preparingAudio
    : playback.source === 'voice-conversation'
      ? t.composer.speakingResponse
      : t.composer.readingAloud

  return (
    <div
      aria-live="polite"
      className="flex h-8 items-center gap-2 rounded-xl border border-border/55 bg-muted/55 px-2.5 text-xs text-(--asimov-info-fg)"
      role="status"
    >
      <div className="flex size-5 shrink-0 items-center justify-center rounded-full bg-(--ui-control-active-background) text-(--ui-text-primary)">
        {preparing ? <Loader2 className={cn('animate-spin', iconSize.xs)} /> : <Volume2 className={iconSize.xs} />}
      </div>

      <div className="flex min-w-0 flex-1 items-center gap-2">
        <span className="truncate font-medium text-foreground/85">{title}</span>
        {!preparing && <PlaybackWaveform audioElement={playback.audioElement} />}
      </div>

      <Button
        className="h-6 shrink-0 gap-1 rounded-full px-2 text-[0.6875rem]"
        onClick={stopVoicePlayback}
        size="sm"
        type="button"
        variant="ghost"
      >
        <VolumeX className={iconSize.xs} />
        Stop
      </Button>
    </div>
  )
}
