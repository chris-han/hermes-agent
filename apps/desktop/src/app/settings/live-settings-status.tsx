import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { getApiRequestConnection } from '@/api/client'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { nativeCopy } from '@/i18n/native-voice'
import { type LiveCatalog, type NativeVoice, requestNativeVoices, type VoiceRoute } from '@/lib/native-voice-catalog'
import { nativeTransport } from '@/lib/native-voice-transport'
import { $activeGatewayRoute, requestGatewayForAgent } from '@/store/gateway'
import { $connection } from '@/store/session'

import { ListRow } from './primitives'

function selectionCopy(voice: NativeVoice, locale: string, zh: boolean) {
  if (voice.state !== 'available') { return { label: zh ? '选用' : 'Select', bytes: '' } }

  return {
    label: zh ? '下载并选用' : 'Download and select',
    bytes: ' · ' + voice.bytes.toLocaleString(locale) + (zh ? ' 字节' : ' bytes')
  }
}

interface Pending {
  id: string
  action: 'download' | 'preview' | 'select' | 'list'
  percent?: number
}

export function LiveSettingsStatus({ localVoice, scopeProfile }: { localVoice: boolean; scopeProfile?: string }) {
  const active = useStore($activeGatewayRoute)
  const connection = useStore($connection)
  const { locale } = useI18n()
  const { address, transportIdentity } = nativeTransport(connection)
  const profile = scopeProfile ?? active
  const connectionId = getApiRequestConnection()

  if (!localVoice || !address || !transportIdentity || !profile) {
    return <ListRow
      description={locale.startsWith('zh') ? '本地 Live 音色需要受支持的 Windows 本机连接。' : 'Live voices require a local Windows connection.'}
      title={nativeCopy(locale).engine}
    />
  }

  return <VoiceChoices
    key={JSON.stringify([transportIdentity, profile, connectionId, locale])}
    route={{ profile, endpoint: address, connectionId, locale }}
  />
}

function VoiceChoices({ route }: { route: VoiceRoute }) {
  const { profile, endpoint, connectionId, locale } = route
  const copy = nativeCopy(locale)
  const zh = locale.startsWith('zh')
  const [catalog, setCatalog] = useState<LiveCatalog>()
  const [pending, setPending] = useState<Pending>()
  const [failed, setFailed] = useState(false)
  const controller = useRef<AbortController | null>(null)

  const cancelRequest = useCallback(() => {
    controller.current?.abort()
    controller.current = null
  }, [])

  const stop = useCallback(() => {
    cancelRequest()
    setPending(undefined)
  }, [cancelRequest])

  const perform = useCallback(async (action: Pending['action'], id = '') => {
    if (controller.current) { return }
    const task = new AbortController()
    controller.current = task
    const { signal } = task
    const target = { profile, endpoint, connectionId, locale }
    setPending({ id, action })
    setFailed(false)

    try {
      if (action === 'preview') {
        await requestNativeVoices(target, 'preview', id, signal)

        return
      }

      if (action === 'download') {
        await requestNativeVoices(target, 'download', id, signal, (done, size) => {
          if (!signal.aborted) { setPending({ id, action, percent: Math.floor(100 * done / size) }) }
        })
      }

      if (action !== 'list') {
        signal.throwIfAborted()
        setPending({ id, action: 'select' })
        await requestGatewayForAgent(connectionId, profile, 'config.set', { key: 'voice.local_duplex_voice', value: id }, 10000, signal)
      }

      signal.throwIfAborted()
      const next = await requestNativeVoices(target, 'list', '', signal)

      if (!next || (action !== 'list' && next.selected !== id)) { throw new Error('Voice not selected') }

      if (!signal.aborted) { setCatalog(next) }
    } catch {
      if (!signal.aborted) {
        setFailed(true)
        setCatalog(undefined)
      }
    } finally {
      if (controller.current === task) { stop() }
    }
  }, [profile, endpoint, connectionId, locale, stop])

  useEffect(() => {
    void perform('list')

    const change = () => {
      if (document.visibilityState !== 'visible') {
        stop()
        setCatalog(undefined)
      } else {
        void perform('list')
      }
    }

    document.addEventListener('visibilitychange', change)

    return () => {
      document.removeEventListener('visibilitychange', change)
      cancelRequest()
    }
  }, [perform, stop, cancelRequest])

  const reason = catalog?.reason

  const status = failed ? (zh ? '无法验证音色，请重新检查。' : 'Could not verify voices. Check again.')
    : !reason ? (zh ? '正在检查' : 'Checking')
      : reason === 'idle' ? (zh ? '尚未启动' : 'Not started')
        : reason === 'unavailable' ? (zh ? '所选音色不可用' : 'Selected voice unavailable')
          : copy.reason[reason]

  const state: Record<NativeVoice['state'], string> = zh
    ? { available: '可从离线分发包下载', bundled: '内置默认', installed: '已安装', unavailable: '不可用' }
    : { available: 'Offline pack available', bundled: 'Bundled default', installed: 'Installed', unavailable: 'Unavailable' }

  return <>
    <ListRow
      action={<Button disabled={Boolean(pending)} onClick={() => void perform('list')} size="sm" type="button" variant="outline">
        {zh ? '重新检查' : 'Check again'}
      </Button>}
      description={zh
        ? '下次会话使用所选音色。试听播放预制片段，不开启麦克风。不会保存原始录音。'
        : 'Your choice applies next session. Previews play a sample with the mic off. Original recordings are never saved.'}
      hint={<span className={reason === 'ready' ? 'text-muted-foreground' : 'text-amber-700 dark:text-amber-400'} role="status">
        {zh ? '上次检查 · ' : 'Last check · '}{status}
      </span>}
      title={copy.engine + ' · 1.2×'}
    />
    {catalog?.voices.map(voice => {
      const selected = catalog.selected === voice.id && (voice.state === 'bundled' || voice.state === 'installed')
      const mine = pending?.id === voice.id ? pending : undefined
      const download = voice.state === 'available'
      const { label, bytes } = selectionCopy(voice, locale, zh)
      const playing = mine?.action === 'preview'
      const saving = mine?.action === 'select'
      const previewLabel = playing ? (zh ? '停止试听' : 'Stop preview') : (zh ? '试听' : 'Preview')
      const chooseLabel = saving ? (zh ? '正在保存' : 'Saving') : label
      const cancelLabel = zh ? '取消' : 'Cancel'

      return <ListRow
        action={<div className="flex flex-wrap items-center gap-2">
          {mine?.action === 'download' ? <>
            <span aria-live="polite" className="text-sm tabular-nums">{mine.percent ?? 0}%</span>
            <Button aria-label={cancelLabel + ' ' + voice.label} onClick={stop} size="sm" type="button" variant="outline">
              {cancelLabel}
            </Button>
          </> : <>
            {voice.preview && <Button
              aria-label={previewLabel + ' ' + voice.label}
              disabled={Boolean(pending) && !playing}
              onClick={() => playing ? stop() : void perform('preview', voice.id)}
              size="sm"
              type="button"
              variant="ghost"
            >{previewLabel}</Button>}
            {selected ? <span className="text-sm font-medium">{zh ? '已选用' : 'Selected'}</span>
              : voice.state !== 'unavailable' && <Button
                aria-label={chooseLabel + ' ' + voice.label}
                disabled={Boolean(pending)}
                onClick={() => void perform(download ? 'download' : 'select', voice.id)}
                size="sm"
                type="button"
                variant="outline"
              >{chooseLabel}</Button>}
          </>}
        </div>}
        description={<>
          <span className="block text-foreground">{voice.style}</span>
          <span className="block">{state[voice.state] + bytes}</span>
        </>}
        key={voice.id}
        title={voice.label}
      />
    })}
  </>
}
