import { execFile } from 'node:child_process'
import { randomUUID } from 'node:crypto'
import fs from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'

import { expect, it } from 'vitest'

import { FileSyncSupervisor } from './file-sync-supervisor'

const fixture = process.env.FILEX_PORTABLE_FIXTURE
it.skipIf(!fixture)(
  'runs the portable production supervisor through real login, scoped Web transport and durable CLI state',
  async () => {
    const f = JSON.parse(await fs.readFile(fixture!, 'utf8'))
    const services = JSON.parse(await fs.readFile(path.resolve(path.dirname(fixture!), '..', 'services.json'), 'utf8'))
    const origin = services.containerWeb || services.web

    const login = await fetch(origin + '/auth/password/login', {
      method: 'POST',
      headers: { 'content-type': 'application/json', Origin: origin },
      body: JSON.stringify({ login: f.login, password: f.password })
    })

    expect(login.status).toBe(200)

    const cookie = login.headers
      .getSetCookie()
      .map(value => value.split(';')[0])
      .join('; ')

    async function request(url: string, init?: RequestInit) {
      return fetch(origin + url, { ...init, headers: { cookie, 'X-Semantier-User-Id':f.user_id,'X-Semantier-Workspace-Id':f.workspace_id, ...init?.headers } })
    }

    const root = await fs.mkdtemp(path.join(os.tmpdir(), 'semantier-filex-real-'))
    const folder = path.join(root, 'documents')
    await fs.mkdir(folder)
    const name = 'portable-supervisor-' + randomUUID() + '.md'
    let hadBinding = false
    let credential: { userId: string; workspaceId: string; remoteRoot: string; token: string; enginePath: string; version: string } | null = null
    let bindingCalls = 0
    const priorFiles = await request('/api/file-sync/files')

    expect([200, 404]).toContain(priorFiles.status)
    if (priorFiles.status === 200) {
      hadBinding = true
      expect((await priorFiles.json()).files).toEqual([])
    }

    const options = {
      stateDir: path.join(root, 'private'),
      binary: process.env.FILEX_TEST_BINARY!,
      helper: fileURLToPath(new URL('./filex-child.mjs', import.meta.url)),
      identity: async () => {
        const response = await request('/auth/context')
        expect(response.status).toBe(200)
        const value = await response.json()

        return { userId: value.user.user_id, workspaceId: value.workspace.id }
      },
      binding: async () => {
        bindingCalls++
        const response = await request('/api/file-sync/binding', {
          method: 'POST',
          headers: { Origin: origin, 'x-semantier-csrf': '1' }
        })

        expect(response.status).toBe(200)

        credential = await response.json()

        return credential
      },
    }

    let supervisor = new FileSyncSupervisor(options)

    try {
      await supervisor.enable(origin, folder)
      const persisted = await fs.readFile(supervisor.registryPath, 'utf8')

      expect(persisted).not.toContain('sealedToken')
      expect(persisted).not.toContain('"token"')
      expect(credential).not.toBeNull()
      const activeFolder = await supervisor.activeWorkspaceFolder(origin, await options.identity())

      expect(activeFolder).toBe(await fs.realpath(folder))
      await fs.writeFile(path.join(activeFolder!, name), 'Portable supervisor upload\n')
      await expect.poll(() => supervisor.status().state, { timeout: 20000 }).toBe('Synced')
      const activeOwner = (await supervisor.owners())[0]
      const currentCredential = credential!
      const cliConfig = await fs.readFile(path.join(options.stateDir, activeOwner.id, 'cli.yaml'), 'utf8')

      expect(cliConfig).not.toContain(currentCredential.token)
      expect(persisted).not.toContain(currentCredential.token)
      const bytes = await request('/api/file-sync/files?download=true&path=' + name)
      expect(bytes.status).toBe(206)
      expect(await bytes.text()).toBe('Portable supervisor upload\n')
      const lockCredential = await options.binding()
      let lockCode = 0

      try {
        await promisify(execFile)(options.binary, ['sync', 'run', '--json', '--account', activeOwner.id], {
          env: {
            ...process.env,
            FILEX_URL: origin + lockCredential.enginePath,
            FILEX_TOKEN: lockCredential.token,
            FILEX_SYNC_DIR: path.join(options.stateDir, activeOwner.id),
            FILEX_CLI_CONFIG: path.join(options.stateDir, activeOwner.id, 'cli.yaml'),
            FILEX_LANG: 'en'
          },
          timeout: 15000
        })
      } catch (error) {
        lockCode = Number((error as { code?: number }).code)
      }

      expect(lockCode).toBe(4)
      await supervisor.pause()
      const oldOwners = await supervisor.owners()
      const baseline = await fs.readFile(path.join(options.stateDir, oldOwners[0].id, 'baseline', 'pair-1.json'))
      const bindingsBeforeRestart = bindingCalls

      supervisor = new FileSyncSupervisor(options)
      await supervisor.enable(origin, folder)
      expect(bindingCalls).toBe(bindingsBeforeRestart + 1)
      await expect.poll(() => supervisor.status().state, { timeout: 20000 }).toBe('Synced')
      expect((await supervisor.owners())[0].id).toBe(oldOwners[0].id)
      expect(await fs.readFile(path.join(options.stateDir, oldOwners[0].id, 'baseline', 'pair-1.json'))).toEqual(
        baseline
      )

      const saved = await request('/api/file-sync/files', {
        method: 'POST',
        headers: { Origin: origin, 'x-semantier-csrf': '1', 'content-type': 'application/json' },
        body: JSON.stringify({ path: name, content: 'Web returned portable supervisor bytes\n' })
      })

      expect(saved.status).toBe(200)
      await expect
        .poll(() => fs.readFile(path.join(folder, name), 'utf8'), { timeout: 15000 })
        .toBe('Web returned portable supervisor bytes\n')
    } finally {
      await supervisor.shutdown()

      if (credential) {
        const removed = await request(credential.enginePath + '/api/files/manager?action=delete', {
          method: 'POST',
          headers: {
            Authorization: 'Bearer ' + credential.token,
            'content-type': 'application/json'
          },
          body: JSON.stringify({ path: credential.remoteRoot, items: [{ path: credential.remoteRoot + name }] })
        })

        expect(removed.ok).toBe(true)

        if (!hadBinding) {
          const revoked = await request('/api/file-sync/binding', {
            method: 'DELETE',
            headers: { Origin: origin, 'x-semantier-csrf': '1' }
          })

          expect(revoked.status).toBe(204)
        }
      }

      await fs.rm(root, { recursive: true, force: true })
    }
  },
  60000
)
