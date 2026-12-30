import { useMutation, useQuery } from '@tanstack/react-query'

import { getApiRequestConnection } from '@/api/client'
import { Button } from '@/components/ui/button'
import { getAuxiliaryModels, saveHermesConfig } from '@/hermes'
import type { VoiceRoute } from '@/lib/native-voice-catalog'

import { invalidateHermesConfig } from '../hooks/use-config-record'

import { ListRow, ListRowSkeleton } from './primitives'
import { type TranscriptionChoice, TranscriptionModelRow, transcriptionPatch } from './transcription-model-row'

/** Only the backend's scoped PCM projection can offer a model or report its availability. */
export function LiveTranscriptionSettings({ route }: { route: VoiceRoute }) {
  const { profile, connectionId, locale } = route
  const zh = locale.startsWith('zh')

  const model = useQuery({
    queryKey: ['live-transcription', connectionId, profile],
    queryFn: async () => {
      if (getApiRequestConnection() !== connectionId) { throw new Error('Connection changed') }

      return (await getAuxiliaryModels(profile)).transcription ?? null
    },
    retry: false,
    gcTime: 0
  })

  const save = useMutation({
    mutationFn: async (value: TranscriptionChoice) => {
      const result = await saveHermesConfig(transcriptionPatch(value), { profile, connectionId })

      if (!result.ok || getApiRequestConnection() !== connectionId) { throw new Error('Live settings not confirmed') }
      void invalidateHermesConfig(profile)
      const fresh = (await model.refetch({ throwOnError: true })).data

      if (!fresh || (typeof value === 'boolean' ? fresh.enabled !== value :
        fresh.provider !== value.provider || fresh.model !== value.model)) {
        throw new Error('Live transcription selection changed')
      }
    },
    retry: false
  })

  if (model.isPending) { return <ListRowSkeleton /> }

  if (model.isError || !model.data || save.isError) {
    return <ListRow
      action={<Button disabled={model.isFetching} onClick={() => {
        save.reset()
        void model.refetch()
      }} size="sm" type="button" variant="outline">{zh ? '重试' : 'Retry'}</Button>}
      description={<span role="alert">{zh ? '无法确认此配置的本地转写模型。' : 'Could not verify the local model for this profile.'}</span>}
      id="setting-field-stt.post_model"
      title={zh ? '后台转写模型' : 'Background transcription model'}
    />
  }

  return <TranscriptionModelRow disabled={save.isPending || model.isFetching} live onChange={save.mutate} route={model.data} />
}
