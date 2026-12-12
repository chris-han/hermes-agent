"""HTTPS transport for an admitted worker's native SessionDB receipts."""

from urllib.parse import quote, urlsplit

from agent.runtime_session_store import WorkerPersistenceError


class CloudSessionWorkerRPC:
    def __init__(self, client, origin, claim):
        target = urlsplit(origin)
        if (target.scheme != 'https' or not target.hostname or target.username is not None
                or target.password is not None or target.path not in ('', '/')
                or target.query or target.fragment):
            raise ValueError('Cloud SessionDB requires an HTTPS origin')
        if not isinstance(claim, str) or not 16 <= len(claim) <= 1024:
            raise ValueError('Cloud SessionDB requires an admitted worker claim')
        self.client = client
        self.origin = origin.rstrip('/')
        self.claim = claim

    def admit(self, session_id, execution_ref):
        """Open or recover one assignment using the same execution reference and claim."""
        receipt = self._post(
            session_id, 'worker-assignment', {},
            headers={'X-Semantier-Worker-Execution': execution_ref},
        )
        if (receipt.get('execution_id') != 'cloud:' + execution_ref
                or not isinstance(receipt.get('session_id'), str)
                or type(receipt.get('owner_epoch')) is not int
                or type(receipt.get('generation')) is not int):
            raise WorkerPersistenceError('invalid_cloud_worker_assignment')
        return {
            'session_id': receipt['session_id'], 'execution_id': receipt['execution_id'],
            'epoch': receipt['owner_epoch'], 'generation': receipt['generation'],
        }

    def __call__(self, method, *, session_id, epoch, execution_id, generation, sequence,
                 operation, payload):
        if method != 'worker.persist':
            raise WorkerPersistenceError('unsupported_operation')
        return self._post(session_id, 'worker-receipts', {
            'epoch': epoch, 'execution_id': execution_id, 'generation': generation,
            'sequence': sequence, 'operation': operation, 'payload': payload,
        })

    def _post(self, session_id, action, payload, *, headers=None):
        path = '/api/sessions/' + quote(session_id, safe='') + '/' + action
        response = self.client.post(
            self.origin + path,
            headers={
                'Origin': self.origin,
                'X-Semantier-Csrf': '1',
                'X-Semantier-Worker-Claim': self.claim,
                **(headers or {}),
            },
            json=payload,
            follow_redirects=False,
        )
        if response.status_code != 200:
            raise WorkerPersistenceError(f'cloud_worker_receipt_http_{response.status_code}')
        try:
            receipt = response.json()
        except ValueError:
            raise WorkerPersistenceError('invalid_cloud_worker_receipt') from None
        if not isinstance(receipt, dict):
            raise WorkerPersistenceError('invalid_cloud_worker_receipt')
        return receipt
