import * as fs from 'node:fs'
import * as http from 'node:http'
import type { Socket } from 'node:net'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import {
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  providerConfigYaml,
  recordWebSockets,
  send,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'
import { startRemoteBackend } from './remote-helpers'

async function startCloudOutage() {
  const requests: Array<{ authorization: string; path: string }> = []
  let pendingRemoteCatalog: Socket | null = null
  let resolveRemoteCatalog!: () => void
  const remoteCatalogSeen = new Promise<void>(resolve => { resolveRemoteCatalog = resolve })

  const server = http.createServer((request, response) => {
    const authorization = String(request.headers.authorization || '')
    const requestPath = String(request.url || '')
    requests.push({ authorization, path: requestPath })

    if (authorization === 'Bearer remote-cloud-key' && requestPath.startsWith('/api/cloud-provider/catalog')) {
      pendingRemoteCatalog = request.socket
      resolveRemoteCatalog()

      return
    }

    // Every other Cloud operation gets a transport failure. This keeps the
    // fixture an outage while making any stale Billing request observable.
    response.destroy()
  })

  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve))
  const address = server.address()

  if (!address || typeof address === 'string') { throw new Error('Cloud outage fixture did not bind a TCP port') }

  return {
    origin: `http://127.0.0.1:${address.port}`,
    requests,
    remoteCatalogSeen,
    releaseRemoteCatalog() {
      pendingRemoteCatalog?.destroy()
      pendingRemoteCatalog = null
    },
    close: () => new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()))
  }
}

function writeLocalCloudBoundHome(hermesHome: string, providerUrl: string, cloudOrigin: string) {
  const config = providerConfigYaml(providerUrl).replace(
    'auxiliary:',
    `  semantier-cloud:\n    base_url: ${cloudOrigin}/v1\n    key_env: CLOUD_API_KEY\nauxiliary:`
  ) + '\nbilling:\n  backend: semantier\n'

  fs.writeFileSync(path.join(hermesHome, 'config.yaml'), config)
  fs.writeFileSync(path.join(hermesHome, '.env'), 'MOCK_API_KEY=core-e2e-key\nCLOUD_API_KEY=local-cloud-key\n')
}

function writeCloudRemoteHome(hermesHome: string, cloudOrigin: string) {
  fs.writeFileSync(path.join(hermesHome, 'config.yaml'), `model:\n  default: cloud-model\n  provider: semantier-cloud\nproviders:\n  semantier-cloud:\n    base_url: ${cloudOrigin}/v1\n    key_env: CLOUD_API_KEY\nbilling:\n  backend: semantier\n`)
  fs.writeFileSync(path.join(hermesHome, '.env'), 'CLOUD_API_KEY=remote-cloud-key\n')
}

function writeCloudConnectionRegistry(userDataDir: string, url: string, token: string) {
  fs.writeFileSync(path.join(userDataDir, 'connections.json'), JSON.stringify({
    version: 2,
    primary: 'local',
    launchMode: 'primary',
    lastUsed: 'local',
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'cloud', kind: 'remote', label: 'Cloud gateway', url, authMode: 'token', token: { encoding: 'plain', value: token } }
    ]
  }), { encoding: 'utf8', mode: 0o600 })
}

function seedProfiles(hermesHome: string, names: string[], providerUrl: string) {
  for (const name of names) {
    const profileHome = path.join(hermesHome, 'profiles', name)
    fs.mkdirSync(profileHome, { recursive: true })
    fs.writeFileSync(path.join(profileHome, 'config.yaml'), providerConfigYaml(providerUrl))
  }
}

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

test('switching from a Cloud Gateway to Local drops stale Cloud Billing work and keeps Local turns available', async () => {
  test.setTimeout(240_000)
  const provider = await startScriptedProvider()
  const cloud = await startCloudOutage()
  const local = createCoreSandbox('cloud-to-local-outage-local')
  const cloudBox = createCoreSandbox('cloud-to-local-outage-cloud')
  writeLocalCloudBoundHome(local.hermesHome, provider.url, cloud.origin)
  seedProfiles(local.hermesHome, ['default', ...Array.from({ length: 12 }, (_, index) => `local${index + 1}`)], provider.url)
  writeCloudRemoteHome(cloudBox.hermesHome, cloud.origin)
  const remote = await startRemoteBackend(cloudBox)
  writeCloudConnectionRegistry(local.userDataDir, remote.url, remote.token)

  try {
    const { app, page } = await launchCoreApp(coreAppEnv(local))

    try {
      await app.evaluate(({ session }) => {
        session.defaultSession.webRequest.onBeforeRequest(
          { urls: ['https://cloud.semantier.cn/*'] },
          (_details, callback) => callback({ cancel: true })
        )
      })
      const ws = recordWebSockets(page)
      await waitForInteractive(app, page)

      await page.getByRole('button', { name: 'default · Cloud gateway' }).click()
      await expect.poll(() => page.locator('[data-active="true"][data-connection-id="cloud"]').count()).toBe(1)
      await cloud.remoteCatalogSeen

      await page.locator('[data-slot="connection-switcher"]').getByRole('button').click()
      await page.getByRole('menuitemradio', { name: 'This device', exact: true }).click()
      const primaryConnection = () => page.evaluate(async () => {
        const { hermesDesktop } = window as unknown as {
          hermesDesktop: { connections: { list(): Promise<{ primary: string }> } }
        }

        return (await hermesDesktop.connections.list()).primary
      })
      const confirmSwitch = page.getByRole('dialog').locator('button').last()
      await expect.poll(async () => await primaryConnection() === 'local' || await confirmSwitch.isVisible()).toBe(true)
      if (await confirmSwitch.isVisible()) await confirmSwitch.click()
      await expect.poll(primaryConnection).toBe('local')
      await page.getByRole('button', { name: /^(New session|新建会话)$/ }).click()
      await expect.poll(() => ws.sent.some(frame =>
        frame.method === 'setup.runtime_check' && frame.params?.provider === 'mock'
      )).toBe(true)
      const billingBeforeRelease = cloud.requests.filter(request => request.path.startsWith('/api/billing/')).length
      cloud.releaseRemoteCatalog()

      const prompt = 'U1-cloudtolocal'
      const reply = 'Local provider completed the turn after the Cloud switch.'
      provider.script(prompt, [{ text: [reply] }])
      await send(page, prompt, 'Enter', ws)
      await expect.poll(() => provider.completions.some(call => call.marker === prompt && call.finished), { timeout: 20_000 }).toBe(true)
      await expect(page.getByText(reply, { exact: true })).toBeVisible()

      // Let the deferred Cloud runtime_check unwind. Its obsolete source must
      // not issue billing.state through the now-active Local Gateway.
      const observationStarted = Date.now()
      await expect.poll(() => {
        const billingNow = cloud.requests.filter(request => request.path.startsWith('/api/billing/')).length
        if (billingNow > billingBeforeRelease) { return 'stale-billing-request' }

        return Date.now() - observationStarted >= 1_000 ? 'quiet-window-complete' : 'observing'
      }, { timeout: 2_000, intervals: [100, 250] }).toBe('quiet-window-complete')
      expect(ws.sent.some(frame => frame.method === 'prompt.submit' && JSON.stringify(frame.params).includes(prompt))).toBe(true)
    } finally {
      await app.close()
    }
  } finally {
    cloud.releaseRemoteCatalog()
    await remote.kill()
    await cloud.close()
    await provider.close()
    local.cleanup()
    cloudBox.cleanup()
  }
})
