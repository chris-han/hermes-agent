// Inspect the output graph, including lazy chunks, before packaging discards module IDs.
export function assertRendererClosure(outputs) {
  const roots = { react: new Set(), 'react-dom': new Set() }
  const applicationPath = /(?:^|\/)(?:plugins\/tender_journey|(?:screens\/(?:ontology-workbench2\/)?|routes\/|examples\/)?tender(?:[-_/.]|$))/i
  for (const output of outputs) {
    if (applicationPath.test(output.fileName)) {
      throw new Error('Renderer includes built-in application asset ' + output.fileName)
    }
    if (output.type !== 'chunk') continue
    for (const rawId of Object.keys(output.modules)) {
      const id = rawId.replaceAll('\\', '/').replace(/^\0/, '').split('?')[0]
      if (applicationPath.test(id.split('/src/').at(-1)) || /\/plugins\/tender_journey\//i.test(id)) {
        throw new Error('Renderer includes built-in application module ' + id)
      }
      const dependency = id.match(/^(.*\/node_modules\/(react|react-dom))\//)
      if (dependency) roots[dependency[2]].add(dependency[1])
    }
    if (/\b(?:__)?require\d*\s*\(\s*['"]react(?:-dom)?(?:\/[^'"]*)?['"]\s*\)/.test(output.code)) {
      throw new Error('Renderer contains a CommonJS React load in ' + output.fileName)
    }
    if (/\/tender-(?:law-review|case-review|gold-workbench)|tender_journey|semantier:tender-/i.test(output.code)) {
      throw new Error('Renderer includes a built-in application in ' + output.fileName)
    }
  }
  for (const [name, paths] of Object.entries(roots)) {
    if (paths.size !== 1) throw new Error('Expected one copy of ' + name + ', found ' + paths.size)
  }
}
