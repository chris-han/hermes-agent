import { useStore } from '@nanostores/react'
import { useState } from 'react'

import { SemantierBootMark } from '@/components/semantier-boot-mark'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { $desktopBoot } from '@/store/boot'
import { $decideExit, $introStartExit, $introView } from '@/store/onboarding-intro'
import { $onboardingDecided } from '@/store/onboarding-presence'
import { isMainWindow } from '@/store/windows'

function forcedPreview(): boolean {
  if (!import.meta.env.DEV || typeof window === 'undefined') {
    return false
  }

  try {
    return new URLSearchParams(window.location.search).get('connecting') === '1'
  } catch {
    return false
  }
}

/** The first-run start outlasted the boot budget: it keeps waiting, and the person may go on without setup. */
function SlowSetupStart({ onExit }: { onExit: () => void }) {
  const { t } = useI18n()

  return (
    <div className="grid max-w-xs justify-items-center gap-3 text-center" role="status">
      <div className="text-sm font-medium text-foreground">{t.onboarding.setupSlowTitle}</div>
      <div className="text-xs text-muted-foreground">{t.onboarding.setupSlowBody}</div>
      <Button onClick={onExit} size="sm" type="button" variant="secondary">
        {t.onboarding.continueWithoutSetup}
      </Button>
    </div>
  )
}

// Passive boot uses the shell's existing backend status. Only an explicit
// onboarding transition may cover the shell. Its owner releases it immediately.
export function GatewayConnectingOverlay() {
  const boot = useStore($desktopBoot)
  const onboardingDecided = useStore($onboardingDecided)
  const introView = useStore($introView)
  const introStartExit = useStore($introStartExit)
  const decideExit = useStore($decideExit)
  const [previewing] = useState(forcedPreview)

  const introStarting = introView === 'starting'
  const decisionNeedsAction = !onboardingDecided && Boolean(decideExit)

  if (!previewing && (boot.error || !isMainWindow() || (!introStarting && !decisionNeedsAction))) {
    return null
  }

  const onExit = previewing ? null : introStarting ? introStartExit : decideExit

  return (
    <div
      className="fixed inset-0 z-(--z-connecting) grid place-items-center bg-(--ui-chat-surface-background)"
      data-glass-opaque=""
    >
      {onExit ? <SlowSetupStart onExit={onExit} /> : <SemantierBootMark active className="pl-[0.4em] text-primary" />}
    </div>
  )
}
