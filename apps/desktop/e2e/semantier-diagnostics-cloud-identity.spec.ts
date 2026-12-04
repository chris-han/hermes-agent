import { spawn, type ChildProcess } from 'node:child_process'
import fs from 'node:fs'
import net from 'node:net'
import path from 'node:path'

import { expect, test } from '@playwright/test'

import { setupMockBackend } from './fixtures'

const HERMES_ROOT = path.resolve(import.meta.dirname, '../../..')
const RUNTIME_ROOT = process.env.SEMANTIER_RUNTIME_ROOT
const PYTHON = process.env.HERMES_DESKTOP_PYTHON || process.env.HERMES_PYTHON

async function freePort(): Promise<number> {
  const server = net.createServer()
  await new Promise<void>((resolve, reject) => server.listen(0, '127.0.0.1', resolve).once('error', reject))
  const address = server.address()
  const port = typeof address === 'object' && address ? address.port : 0
  await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()))
  return port
}

async function waitReady(origin: string): Promise<void> {
  const deadline = Date.now() + 30_000
  while (Date.now() < deadline) {
    try {
      const response = await fetch(origin + '/fixture/state')
      if (response.ok) return
    } catch { /* server is starting */ }
    await new Promise(resolve => setTimeout(resolve, 200))
  }
  throw new Error('diagnostic acceptance server did not start')
}

test('signed-in Desktop submits allowlisted diagnostics without a second browser authorization', async () => {
  test.skip(!process.env.HERMES_DESKTOP_DEV_SERVER, 'Use scripts/run-fixture-e2e.mjs')
  test.skip(!RUNTIME_ROOT || !PYTHON, 'Runtime root and Python are required')
  test.setTimeout(180_000)
  const port = await freePort()
  const origin = `http://127.0.0.1:${port}`
  let server: ChildProcess | undefined
  let fixture: Awaited<ReturnType<typeof setupMockBackend>> | undefined

  try {
    server = spawn(PYTHON!, [
      path.join(RUNTIME_ROOT!, 'tests/client_operations/electron_acceptance_server.py'),
      '--container', 'semantier-dev-persistent-v1-postgres-1', '--port', String(port)
    ], {
      cwd: RUNTIME_ROOT,
      env: { ...process.env, PYTHONPATH: `${path.join(RUNTIME_ROOT!, 'hermes-agent')}:${path.join(RUNTIME_ROOT!, 'src')}` },
      stdio: ['ignore', 'pipe', 'pipe']
    })
    await waitReady(origin)

    fixture = await setupMockBackend({
      extraConfig: `providers:\n  semantier-cloud:\n    base_url: ${origin}/v1\n    credential_ref: diagnostic-e2e-device\nclient_feedback:\n  service_url: ${origin}\n  portal_origin: ${origin}\n`,
      prepareSandbox: sandbox => {
        const injection = path.join(sandbox.root, 'python-injection')
        fs.mkdirSync(injection)
        fs.writeFileSync(path.join(injection, 'sitecustomize.py'), [
          'import os',
          'if os.environ.get("HERMES_E2E_DIAGNOSTIC_IDENTITY") == "1":',
          ' from hermes_cli import cloud_device_client as device',
          ` device.DEFAULT_CLOUD_ORIGIN = ${JSON.stringify(origin)}`,
          ' device.credential = lambda ref, base_url: "smg_e2e_diagnostic_device_fixture"',
          ''
        ].join('\n'))
        const pythonWrapper = path.join(sandbox.root, 'diagnostic-python')
        fs.writeFileSync(pythonWrapper, [
          '#!/bin/sh',
          `export PYTHONPATH=${JSON.stringify(`${injection}:${HERMES_ROOT}`)}`,
          `exec ${JSON.stringify(PYTHON!)} "$@"`,
          ''
        ].join('\n'), { mode: 0o700 })
        return {
          HERMES_DESKTOP_PYTHON: pythonWrapper,
          HERMES_PYTHON: pythonWrapper,
          HERMES_DESKTOP_VARIANT: 'bundled',
          HERMES_BUILD_COMMIT: 'a'.repeat(40),
          HERMES_E2E_DIAGNOSTIC_IDENTITY: '1'
        }
      }
    })

    await expect(fixture.page.getByRole('button', { name: /Backend ready|后端已就绪/ })).toBeVisible({ timeout: 90_000 })
    const identity = await fixture.page.evaluate(() => (window as any).hermesDesktop.api({
      connectionId: 'local',
      profile: 'default',
      path: '/api/client-feedback/status',
      method: 'POST',
      body: {}
    }))
    expect(identity).toMatchObject({ diagnostic_signed_in: true })
    const directPreview = await fixture.page.evaluate(() => (window as any).hermesDesktop.api({
      connectionId: 'local', profile: 'default', path: '/api/client-feedback/preview', method: 'POST', body: {
        submission_key: crypto.randomUUID(), app_version: '0.0.141.0', note: '', include_update: false,
        technical_context: { source: 'failed_turn' }, update_context: {}
      }
    }))
    expect(directPreview).toMatchObject({ payload: { error_code: 'desktop_failed_turn' } })
    await fixture.app.evaluate(({ shell }) => {
      ;(process as any).__diagnosticExternalOpenCount = 0
      shell.openExternal = async () => { ;(process as any).__diagnosticExternalOpenCount += 1 }
    })
    await fixture.page.evaluate(() => window.dispatchEvent(new CustomEvent('semantier:send-diagnostics', {
      detail: { source: 'failed_turn', code: 'Alice 张伟 alice@example.com token customer' }
    })))
    const dialog = fixture.page.getByRole('dialog', { name: /Send diagnostics|发送诊断/ })
    await expect(dialog).toBeVisible({ timeout: 60_000 })
    await dialog.getByRole('textbox', { name: /Optional problem description|问题描述/ }).fill(
      'Alice 张伟 alice@example.com /home/alice/secret token customer'
    )
    await expect(dialog.getByRole('button', { name: /Send diagnostic report|发送诊断报告/ })).toBeEnabled()
    await dialog.getByRole('button', { name: /Send diagnostic report|发送诊断报告/ }).click()
    const receiptDialog = fixture.page.getByRole('dialog', { name: /Diagnostic receipt|诊断回执/ })
    await expect(receiptDialog.getByText(/Report sent|诊断报告已发送/)).toBeVisible({ timeout: 30_000 })

    const beforeErase = await fetch(origin + '/fixture/state').then(response => response.json())
    expect(beforeErase).toMatchObject({ rows: 1, canonical_owner_match: true, payload_allowlist_verified: true, deleted: false })
    expect(beforeErase.diagnostic_id).toMatch(/^[a-f0-9]{32}$/)
    expect(await fixture.app.evaluate(() => (process as any).__diagnosticExternalOpenCount)).toBe(0)

    await receiptDialog.getByRole('button', { name: /Remove uploaded log|删除已上传日志/ }).click()
    const confirm = fixture.page.getByRole('dialog', { name: /Remove uploaded log|删除已上传日志/ })
    await confirm.getByRole('button', { name: /Confirm|确认/ }).click()
    await expect.poll(async () => (await fetch(origin + '/fixture/state').then(response => response.json())).deleted).toBe(true)
  } finally {
    await fixture?.cleanup()
    if (server && server.exitCode === null) {
      server.kill('SIGTERM')
      await new Promise(resolve => server!.once('exit', resolve))
    }
  }
})
