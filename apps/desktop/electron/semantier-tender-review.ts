import { createHash, randomUUID } from 'node:crypto'
import { isDeepStrictEqual } from 'node:util'

import {
  tenderWorkspaceOperation as runTenderWorkspaceOperation,
  type TenderOperationPlatform,
  type TenderOperations
} from '../../shared/src/tender-workspace-operation'

export { tenderPluginPath } from '../../shared/src/tender-workspace-operation'

const electronPlatform: TenderOperationPlatform = {
  equal: isDeepStrictEqual,
  newRequestId: randomUUID,
  async readExport(response) {
    const bytes = Buffer.from(await response.arrayBuffer())

    return {
      content_hash: 'sha256:' + createHash('sha256').update(bytes).digest('hex'),
      content_base64: bytes.toString('base64')
    }
  }
}

export function tenderWorkspaceOperation(address: string, method: string, body: unknown, owners: TenderOperations) {
  return runTenderWorkspaceOperation(address, method, body, owners, electronPlatform)
}
