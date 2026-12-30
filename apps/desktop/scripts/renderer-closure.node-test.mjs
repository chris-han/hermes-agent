import assert from 'node:assert/strict'
import { test } from 'node:test'
import { assertRendererClosure } from './renderer-closure.mjs'

function bundle(extra = [], code = 'export {}') {
  const paths = [
    'C:/host/node_modules/react/cjs/react.production.js',
    'C:/host/node_modules/react/jsx-runtime.js',
    'C:/host/node_modules/react-dom/cjs/react-dom.production.js',
    'C:/host/node_modules/react-dom/cjs/react-dom-client.production.js',
    ...extra
  ]
  return [{ type: 'chunk', fileName: 'assets/shared.js', modules: Object.fromEntries(paths.map(id => [id, {}])), code }]
}

test('one renderer serves the host, SDK and dynamically installed applications', () => {
  assert.doesNotThrow(() => assertRendererClosure(bundle(['C:/host/src/sdk/react-dom-entry.ts'])))
  for (const name of ['react', 'react-dom']) {
    assert.throws(() => assertRendererClosure(bundle(['C:\\app\\node_modules\\' + name + '\\index.js'])), /one copy/)
    assert.throws(() => assertRendererClosure(bundle([], '__require("' + name + '")')), /CommonJS/)
  }
  assert.throws(() => assertRendererClosure([]), /one copy/)
})

test('refuses an app hidden behind a lazy import, copied asset or old compiled route', () => {
  assert.throws(() => assertRendererClosure(bundle(['D:/work/src/screens/tender-case-review/view.tsx'])), /built-in application/)
  assert.throws(() => assertRendererClosure([...bundle(), { type: 'asset', fileName: 'examples/tender-review-practice.docx' }]), /built-in application/)
  assert.throws(() => assertRendererClosure(bundle([], "navigate('/tender-law-review')")), /built-in application/)
})
