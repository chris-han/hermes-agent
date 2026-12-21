import { build } from 'esbuild'
import { spawnSync } from 'node:child_process'
import { mkdtempSync, rmSync } from 'node:fs'
import { createRequire } from 'node:module'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = dirname(dirname(fileURLToPath(import.meta.url)))
const require = createRequire(import.meta.url)
const directory = mkdtempSync(join(tmpdir(), 'semantier-popup-bundle-'))
try {
  const bundle = join(directory, 'preview-popup.cjs')
  await build({ entryPoints: [join(root, 'electron/preview-popup.ts')], outfile: bundle,
    bundle: true, platform: 'node', format: 'cjs', external: ['electron'] })
  const result = spawnSync(require('electron'), [join(root, 'electron/preview-popup-native.cjs'), bundle],
    { stdio: 'inherit', timeout: 30000, env: { ...process.env, ELECTRON_RUN_AS_NODE: '' } })
  if (result.error) throw result.error
  process.exitCode = result.status ?? 1
} finally {
  rmSync(directory, { recursive: true, force: true, maxRetries: 3 })
}
