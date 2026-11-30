import { expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'

test('signed-out Local completes a turn with the Cloud account origin unreachable', async () => {
  const provider = await startScriptedProvider()
  const sandbox = createCoreSandbox('signed-out-local')

  try {
    writeProviderHome(sandbox.hermesHome, provider.url)
    const { app, page } = await launchCoreApp(coreAppEnv(sandbox))

    try {
      await app.evaluate(({ session }) => {
        session.defaultSession.webRequest.onBeforeRequest(
          { urls: ['https://cloud.semantier.cn/*'] },
          (_details, callback) => callback({ cancel: true })
        )
      })

      const primaryConnection = () => page.evaluate(async () => {
        const { hermesDesktop } = window as unknown as {
          hermesDesktop: { connections: { list(): Promise<{ primary: string }> } }
        }

        return (await hermesDesktop.connections.list()).primary
      })

      await waitForInteractive(app, page)
      expect(await primaryConnection()).toBe('local')

      const prompt = 'U1-local'
      const reply = 'Local provider completed the turn.'
      provider.script(prompt, [{ text: [reply] }])
      await send(page, prompt, 'Enter', recordWebSockets(page))
      await expect(page.getByText(reply, { exact: true })).toBeVisible()
      expect(provider.completions.some(call => call.marker === prompt && call.finished)).toBe(true)
      expect(await primaryConnection()).toBe('local')
    } finally {
      await app.close()
    }
  } finally {
    await provider.close()
    sandbox.cleanup()
  }
})
