import { realpathSync } from 'node:fs'
import path from 'node:path'

/** @param {string} workspaceSrc */
export function createWorkspaceSourceMatcher(workspaceSrc) {
  const roots = [workspaceSrc]

  try {
    // Windows packaging stages Workspace as an NTFS junction. Rolldown can
    // supply the physical importer while the pinned source root is the link.
    const physical = realpathSync.native(workspaceSrc)
    if (physical !== workspaceSrc) { roots.push(physical) }
  } catch (error) {
    // Agent can still build on its own, without the optional Workspace source.
    if (error?.code !== 'ENOENT' && error?.code !== 'ENOTDIR') { throw error }
  }

  /** @param {string | undefined} importer */
  return (importer) => {
    const file = importer?.split('?', 1)[0]
    if (!file || !path.isAbsolute(file)) { return false }

    return roots.some(root => {
      // Native relative() normalizes separators and respects drive casing;
      // unlike string prefixes, it also excludes similarly named siblings.
      const relative = path.relative(root, file)
      return relative !== '' && relative !== '..' &&
        !relative.startsWith('..' + path.sep) && !path.isAbsolute(relative)
    })
  }
}
