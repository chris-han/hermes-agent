/** Model identity comes only from the signed exact-session detail, not the
 * inventory, the preceding conversation, or an ambient model selection. */
export async function readWorkspaceResumeModel(
  requested: string,
  resumed: string,
  readDetail: (() => Promise<unknown>) | undefined,
  recheckScope: () => Promise<void>
): Promise<{ model: string; provider: string }> {
  const unknown = { model: '', provider: '' }
  if (!requested || requested !== resumed || !readDetail) { return unknown }

  let detail: unknown
  try {
    detail = await readDetail()
  } catch {
    // Preserve signed history on older hosts without this metadata, but not
    // after the Workspace account or authorization has changed.
    await recheckScope()
    return unknown
  }

  if (!detail || typeof detail !== 'object') { return unknown }
  const value = detail as Record<string, unknown>
  if (value.id !== requested || value.session_id !== requested || value.modelConfirmed !== true ||
      typeof value.model !== 'string' || !value.model.trim() ||
      typeof value.modelProvider !== 'string' || !value.modelProvider.trim()) { return unknown }
  return { model: value.model, provider: value.modelProvider }
}
