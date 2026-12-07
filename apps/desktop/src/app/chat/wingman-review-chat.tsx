import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import { Link } from 'react-router'

import { useI18n } from '@/i18n'
import type { ChatMessage } from '@/lib/chat-messages'
import { $wingmanReviewAssignments, submitWingmanReview } from '@/plugins/kanban/wingman-review-slots'
import { createComposerAttachmentScope } from '@/store/composer'

import { ChatBar } from './composer'
import { FloatingComposerSurface } from './composer/floating-surface'
import { type ComposerScope, ComposerScopeProvider } from './composer/scope'

const reviewScope: ComposerScope = {
  $awaitingInput: atom(false),
  $messages: atom<ChatMessage[]>([]),
  attachments: createComposerAttachmentScope(),
  target: 'tile:wingman-review'
}

export function WingmanReviewChat() {
  const { locale } = useI18n()
  const zh = locale === 'zh'
  const assignments = useStore($wingmanReviewAssignments)

  return (
    <ComposerScopeProvider value={reviewScope}>
      <section
        aria-label={zh ? 'Wingman 合成数据预览' : 'Wingman synthetic review'}
        className="relative flex h-full min-h-0 flex-col bg-(--ui-chat-surface-background)"
        data-slot="composer-bounds"
      >
        <div className="mx-auto w-full max-w-3xl flex-1 space-y-4 overflow-auto px-4 py-3">
          <div className="flex items-center justify-between gap-2 text-xs text-(--ui-text-secondary)">
            <p>{zh ? '合成数据预览。请用文本输入虚构的目标。' : 'Synthetic review. Enter a fictional goal as plain text.'}</p>
            <Link className="underline" to="/">{zh ? '退出预览' : 'Exit synthetic review'}</Link>
          </div>
          {assignments.map(item => (
            <div className="space-y-1" key={item.id}>
              <p>{item.goal}</p>
              <p className="text-sm">
                {zh ? 'Wingman 已在预览中接受。' : 'Wingman accepted in this preview.'}{' '}
                <Link className="underline" to={`/kanban?work=${encodeURIComponent(`task:${item.id}`)}`}>
                  {zh ? '在工作台打开' : 'Open in Workbench'}
                </Link>
              </p>
            </div>
          ))}
        </div>
        <FloatingComposerSurface>
          <ChatBar
            busy={false}
            disabled={false}
            freshDraftKey="wingman-review"
            onCancel={() => {}}
            onSubmit={(text, options) => !options?.attachments?.length && submitWingmanReview(text)}
            state={{
              model: { model: '', provider: '', canSwitch: false, supportsReasoning: false },
              tools: { enabled: false, label: '' },
              voice: { enabled: false, active: false }
            }}
            syntheticReview
          />
        </FloatingComposerSurface>
      </section>
    </ComposerScopeProvider>
  )
}
