"""Explicit optional composition, migration and bounded maintenance task."""
import argparse
import asyncio
import hashlib
import json
import logging
import os
import time
from uuid import uuid4
from pathlib import Path
from client_operations.store import Store
from client_operations.publication import Publisher
from client_operations.artifact_io import OperationError
from .feedback import Feedback
from client_operations.targets import DeliveryTargets
from client_operations.publications import Publications


class ClientOperations:
    def __init__(self,env):
        self.channel=env['SEMANTIER_CLIENT_CHANNEL']
        self.environment=env['SEMANTIER_CLIENT_ENVIRONMENT']
        from storage.hosted_postgres import database_url

        dsn = database_url() if env is os.environ else env['SEMANTIER_DATABASE_URL']
        self.store = Store(dsn, env.get('SEMANTIER_CLIENT_SCHEMA', 'semantier_client_operations'))
        key=env.get('SEMANTIER_CLIENT_RECEIPT_KEY','').encode()
        identity=json.loads(env['SEMANTIER_CLIENT_IDENTITY_JSON'])
        target=env.get('SEMANTIER_CLIENT_PUBLICATION_TARGET','filesystem')
        if target not in {'filesystem','r2'}:raise ValueError('unknown client publication target')
        primary_id = env.get('SEMANTIER_CLIENT_DELIVERY_TARGET_ID', 'channel2' if target=='r2' else 'channel1')
        self.primary_target_id = primary_id
        specs = {primary_id: {'kind': target, 'public_root': env['SEMANTIER_CLIENT_PUBLIC_ROOT'],
                             'incoming_root': env['SEMANTIER_CLIENT_INCOMING_ROOT'],
                             'public_base': env['SEMANTIER_CLIENT_PUBLIC_BASE']}}
        specs.update(json.loads(env.get('SEMANTIER_CLIENT_DELIVERY_TARGETS_JSON', '{}')))
        roots = [Path(spec['public_root']).resolve() for spec in specs.values()]
        if len(set(roots)) != len(roots):
            raise ValueError('delivery targets require independent public roots')
        publishers, errors = {}, {}
        for target_id, spec in specs.items():
            if target_id not in {'channel1', 'channel2', 'channel3'}:
                raise ValueError('unsupported delivery target')
            kind = spec['kind']
            if kind not in {'filesystem', 'r2','ecs'} or (kind=='r2') != (target_id=='channel2') or (kind=='ecs' and target_id!='channel1'):
                raise ValueError('delivery target owner mismatch')
            if kind=='r2' and spec['public_base'] not in {'https://update2.semantier.com', 'https://s3.semantier.com'}:
                raise ValueError('R2 qualified publication base required')
            remote = None
            if kind=='ecs':
                from client_operations.ecs_target import ECSTarget
                try:remote=ECSTarget.configured(spec,self.store)
                except (OperationError,ValueError,KeyError,OSError):
                    errors[target_id]='ecs_storage_qualification_unavailable'
                    continue
            if kind=='r2':
                from client_operations.r2_target import R2Target
                try:
                    remote = R2Target.configured(public_delivery=True)
                except (OperationError, ValueError, RuntimeError, SystemExit):
                    # A missing provider capability is not another filesystem
                    # publisher and cannot disable independent configured owners.
                    errors[target_id] = 'delivery_target_credentials_unavailable'
                    continue
            publishers[target_id] = Publisher(self.store, spec['public_root'], spec['incoming_root'],
                spec['public_base'], key, identity, self.channel, remote_target=remote, target_id=target_id)
        self.targets = DeliveryTargets(self.store, self.environment, publishers, self.channel,
            errors=errors, legacy_target_id=primary_id, origins={key: spec['public_base'] for key,spec in specs.items()})
        self.publications = Publications(self.targets)
        self._retention_next_check = 0.0
        self.feedback=Feedback(self.store,self.channel)
        self.oss_staging = None
        if env.get('SEMANTIER_OSS_STAGING_ENABLED') == '1':
            if self.environment != 'DEVELOPMENT':
                raise ValueError('OSS staging requires DEVELOPMENT environment')
            from .oss_release import StagingDownloads
            self.oss_staging = StagingDownloads(self.store, self.channel)
        self.logs=Path(env['SEMANTIER_CLIENT_LOG_ROOT'])
        from .authorization import FeedbackAuthorizations
        self.authorization=FeedbackAuthorizations(self.store,self.channel,bytes.fromhex(env['SEMANTIER_CLIENT_AUTH_KEY']),env['SEMANTIER_CLIENT_PORTAL_ORIGIN'])

    @property
    def publisher(self):
        return self.targets.owner(self.primary_target_id)

    def check(self):
        with self.store.connection() as c:
            if c.execute('SELECT max(version) AS v FROM schema_version').fetchone()['v']!=4:
                raise ValueError('client operations explicit migration required')
            c.execute('SELECT 1 FROM grants LIMIT 0')

    def stage_manual_064(self,actor):
        """Existing operation journal owns manual ZIP staging before R2 lock."""
        from client_operations.r2_target import MANUAL_064
        from client_operations.contracts import digest
        target=self.targets.owner('channel2');remote=target.remote_target
        if not remote or not remote.control_target or target.base!='https://update2.semantier.com':
            raise OperationError(503,'manual_target_unavailable')
        authorize=lambda:self.publications.authorize(actor,['channel2'])
        authorize()
        with self.store.connection() as claim:
            acquired=claim.execute('SELECT pg_try_advisory_xact_lock(hashtext(%s)) AS acquired',
                                   (self.store.schema+':manual:channel2',)).fetchone()['acquired']
            if not acquired:raise OperationError(409,'manual_publication_busy')
            with self.store.connection() as c:
                pending=c.execute("SELECT operation_id,body FROM operations WHERE channel=%s AND status='manual_pending' ORDER BY created_at LIMIT 2",(self.channel,)).fetchall()
            if len(pending)>1:raise OperationError(503,'manual_journal_requires_recovery')
            binding=[remote.base,remote.bucket,remote.control_target.bucket]
            for row in pending:
                previous=row['body']
                if previous.get('remote')!=binding or previous.get('release_id')!=MANUAL_064['build']:
                    raise OperationError(503,'manual_target_binding_changed')
                remote.recover_owned_lock(previous['remote_lock'],previous['owner_instance'],current_instance=self.publications.instance)
                with self.store.connection() as c:
                    c.execute("UPDATE operations SET status='manual_recovered',updated_at=now() WHERE operation_id=%s",(row['operation_id'],))
            operation_id=uuid4().hex
            identity={**self.publications.instance,'kind':'manual_download','release_id':MANUAL_064['build'],
                      'operation_id':operation_id,'actor':str(actor)}
            reservation={'owner':identity,'id':uuid4().hex}
            record={'release_id':MANUAL_064['build'],'remote':binding,'owner_instance':identity,'remote_lock':reservation}
            with self.store.connection() as c:
                c.execute("INSERT INTO operations(operation_id,user_id,channel,idempotency_key,request_hash,body,status) VALUES(%s,%s,%s,%s,%s,%s::jsonb,'manual_pending')",
                          (operation_id,actor,self.channel,operation_id,digest(record),json.dumps(record)))
                self.store.audit(c,actor,'manual_zip_requested',MANUAL_064['build'],{'operation_id':operation_id})
            result=remote.stage_manual_064(target.incoming,identity,reservation,authorize)
            with self.store.connection() as c:
                c.execute("UPDATE operations SET status='manual_staged',body=body || %s::jsonb,updated_at=now() WHERE operation_id=%s",(json.dumps({'result':result}),operation_id))
                self.store.audit(c,actor,'manual_zip_staged',MANUAL_064['build'],result)
            return {**result,'operation_id':operation_id}

    def stage_manual_077(self, actor, request_id):
        """Journal the pinned 0.0.77 publication and reconcile exact retries."""
        from client_operations.r2_target import MANUAL_077
        from client_operations.contracts import digest
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise OperationError(422, 'manual_request_invalid')
        target = self.targets.owner('channel2'); remote = target.remote_target
        if not remote or not remote.control_target or target.base != 'https://update2.semantier.com':
            raise OperationError(503, 'manual_target_unavailable')
        authorize = lambda: self.publications.authorize(actor, ['channel2'])
        authorize()
        intent = {'kind': 'manual_download', 'target_id': 'channel2', 'release_id': MANUAL_077['build']}
        request_hash = digest(intent)
        binding = [remote.base, remote.bucket, remote.control_target.bucket]
        with self.store.connection() as claim:
            acquired = claim.execute('SELECT pg_try_advisory_xact_lock(hashtext(%s)) AS acquired',
                                     (self.store.schema+':manual:channel2',)).fetchone()['acquired']
            if not acquired: raise OperationError(409, 'manual_publication_busy')
            with self.store.connection() as c:
                row = c.execute('SELECT operation_id,request_hash,status,body FROM operations WHERE user_id=%s AND idempotency_key=%s',
                                (actor,request_id)).fetchone()
                pending = c.execute("SELECT operation_id FROM operations WHERE channel=%s AND status IN ('manual_pending','retirement_pending') ORDER BY created_at LIMIT 2",
                                    (self.channel,)).fetchall()
            if row:
                if row['request_hash'] != request_hash or row['body'].get('remote') != binding:
                    raise OperationError(409, 'manual_intent_changed')
                if row['status'] == 'manual_staged':
                    return {**row['body']['result'], 'operation_id': row['operation_id']}
                if row['status'] != 'manual_pending': raise OperationError(409, 'manual_state_invalid')
                operation_id, body = row['operation_id'], row['body']
                if any(p['operation_id'] != operation_id for p in pending):
                    raise OperationError(503, 'manual_journal_requires_recovery')
                remote.recover_owned_lock(body['remote_lock'],body['owner_instance'],current_instance=self.publications.instance)
            else:
                if pending: raise OperationError(503, 'manual_journal_requires_recovery')
                operation_id=uuid4().hex
                identity={**self.publications.instance,'kind':'manual_download','release_id':MANUAL_077['build'],
                          'operation_id':operation_id,'actor':str(actor)}
                reservation={'owner':identity,'id':uuid4().hex}
                body={'intent':intent,'remote':binding,'owner_instance':identity,'remote_lock':reservation}
                with self.store.connection() as c:
                    c.execute("INSERT INTO operations(operation_id,user_id,channel,idempotency_key,request_hash,body,status) VALUES(%s,%s,%s,%s,%s,%s::jsonb,'manual_pending')",
                              (operation_id,actor,self.channel,request_id,request_hash,json.dumps(body)))
                    self.store.audit(c,actor,'manual_zip_requested',MANUAL_077['build'],{'operation_id':operation_id})
            result=remote.stage_manual_077(target.incoming,body['owner_instance'],body['remote_lock'],authorize)
            with self.store.connection() as c:
                c.execute("UPDATE operations SET status='manual_staged',body=body || %s::jsonb,updated_at=now() WHERE operation_id=%s",
                          (json.dumps({'result':result}),operation_id))
                self.store.audit(c,actor,'manual_zip_staged',MANUAL_077['build'],result)
            return {**result,'operation_id':operation_id}

    def retire_approved_legacy(self, actor, request_id):
        """Journal and reconcile the operator-approved one-time R2 retirement."""
        from client_operations.contracts import digest
        if not isinstance(request_id, str) or not 1 <= len(request_id) <= 128:
            raise OperationError(422, 'retirement_request_invalid')
        target = self.targets.owner('channel2')
        remote = target.remote_target
        if not remote or not remote.control_target or target.base != 'https://update2.semantier.com':
            raise OperationError(503, 'manual_target_unavailable')
        authorize = lambda: self.publications.authorize(actor, ['channel2'])
        authorize()
        intent = {'kind': 'approved-legacy-retirement', 'target_id': 'channel2'}
        request_hash = digest(intent)
        binding = [remote.base, remote.bucket, remote.control_target.bucket]
        with self.store.connection() as claim:
            acquired = claim.execute('SELECT pg_try_advisory_xact_lock(hashtext(%s)) AS acquired',
                                     (self.store.schema+':manual:channel2',)).fetchone()['acquired']
            if not acquired:
                raise OperationError(409, 'manual_publication_busy')
            with self.store.connection() as c:
                row = c.execute('SELECT operation_id,request_hash,status,body FROM operations WHERE user_id=%s AND idempotency_key=%s',
                                (actor, request_id)).fetchone()
            if row:
                if row['request_hash'] != request_hash or row['body'].get('remote') != binding:
                    raise OperationError(409, 'retirement_intent_changed')
                if row['status'] == 'retirement_succeeded':
                    return {**row['body']['result'], 'operation_id': row['operation_id']}
                if row['status'] != 'retirement_pending':
                    raise OperationError(409, 'retirement_state_invalid')
                operation_id, body = row['operation_id'], row['body']
                remote.recover_owned_lock(body['remote_lock'], body['owner_instance'],
                                          current_instance=self.publications.instance)
            else:
                snapshot = remote.snapshot_approved_retirement()
                operation_id = uuid4().hex
                identity = {**self.publications.instance, 'kind': intent['kind'],
                            'operation_id': operation_id, 'actor': str(actor)}
                reservation = {'owner': identity, 'id': uuid4().hex}
                body = {'intent': intent, 'remote': binding, 'snapshot': snapshot,
                        'owner_instance': identity, 'remote_lock': reservation}
                with self.store.connection() as c:
                    c.execute("INSERT INTO operations(operation_id,user_id,channel,idempotency_key,request_hash,body,status) VALUES(%s,%s,%s,%s,%s,%s::jsonb,'retirement_pending')",
                              (operation_id, actor, self.channel, request_id, request_hash, json.dumps(body)))
                    self.store.audit(c, actor, 'legacy_retirement_requested', operation_id, {'target_id': 'channel2'})
            result = remote.retire_approved_objects(body['owner_instance'], body['remote_lock'], body['snapshot'], authorize)
            result = {**result, 'verified_absent': sorted(body['snapshot'])}
            with self.store.connection() as c:
                c.execute("UPDATE operations SET status='retirement_succeeded',body=body || %s::jsonb,updated_at=now() WHERE operation_id=%s",
                          (json.dumps({'result': result}), operation_id))
                self.store.audit(c, actor, 'legacy_retirement_succeeded', operation_id, result)
            return {**result, 'operation_id': operation_id}

    def maintain(self):
        self.maintain_retention()
        from .distribution import ingest_logs
        from client_operations.ci import reconcile_candidates
        try:
            reconcile_candidates(self)
        except OperationError as error:
            if error.status!=503:
                raise
            logging.getLogger(__name__).warning('Primary candidate ingest unavailable: %s',error.code)
        self.publications.maintain()
        with self.store.connection() as c:
            preparing = c.execute("SELECT operation_id FROM operations WHERE channel=%s AND status='preparing' ORDER BY created_at LIMIT 10", (self.channel,)).fetchall()
        for row in preparing:
            try:
                self.publisher.reconcile(row['operation_id'])
            except OperationError as error:
                if error.status!=503:
                    raise
        ingest_logs(self.store,self.logs)
        self.feedback.retain()

    def maintain_retention(self):
        now = time.monotonic()
        if now < self._retention_next_check:
            return
        self._retention_next_check = now + 900
        for target_id, publisher in self.targets.publishers.items():
            if publisher.remote_target:
                if getattr(publisher.remote_target,'provider',None)=='ecs':continue
                try:
                    self._maintain_r2_target(target_id, publisher.remote_target)
                except (OperationError, OSError):
                    logging.getLogger(__name__).exception('R2 retention backstop held; independent owners remain available')

    def _maintain_r2_target(self, target_id, remote):
        """Existing operation journal owns intent before any remote lock write."""
        if remote.control_target is None:
            raise OperationError(503, 'delivery_private_control_credentials_unavailable')
        actor = 'system:release-retention'
        with self.store.connection() as claim:
            acquired = claim.execute('SELECT pg_try_advisory_xact_lock(hashtext(%s)) AS acquired',
                                     (self.store.schema+':retention:'+target_id,)).fetchone()['acquired']
            if not acquired:
                return
            with self.store.connection() as c:
                pending = c.execute("SELECT operation_id,body FROM operations WHERE user_id=%s AND channel=%s "
                                    "AND status='retention_pending' AND body->>'target_id'=%s ORDER BY created_at LIMIT 2",
                                    (actor, self.channel, target_id)).fetchall()
            if len(pending) > 1:
                raise OperationError(503, 'retention_journal_requires_recovery')
            for row in pending:
                body = row['body']
                if body.get('remote') != [remote.base, remote.bucket, remote.control_target.bucket]:
                    raise OperationError(503, 'retention_target_binding_changed')
                remote.recover_owned_lock(body['remote_lock'], body['owner_instance'],
                                          current_instance=self.publications.instance)
                with self.store.connection() as c:
                    c.execute("UPDATE operations SET status='retention_recovered',updated_at=now() WHERE operation_id=%s",
                              (row['operation_id'],))
            operation_id = uuid4().hex
            identity = {**self.publications.instance, 'kind': 'retention-maintenance', 'operation_id': operation_id}
            reservation = {'owner': identity, 'id': uuid4().hex}
            body = {'target_id': target_id, 'remote': [remote.base, remote.bucket, remote.control_target.bucket],
                    'owner_instance': identity, 'remote_lock': reservation}
            from client_operations.contracts import digest
            with self.store.connection() as c:
                c.execute("INSERT INTO operations(operation_id,user_id,channel,idempotency_key,request_hash,body,status) "
                          "VALUES(%s,%s,%s,%s,%s,%s::jsonb,'retention_pending')",
                          (operation_id, actor, self.channel, operation_id, digest(body), json.dumps(body)))
            try:
                result = remote.maintain_retention(identity, reservation=reservation)
            except (OperationError, OSError) as error:
                with self.store.connection() as c:
                    c.execute("UPDATE operations SET body=body || %s::jsonb,updated_at=now() WHERE operation_id=%s",
                              (json.dumps({'error_code': error.code if isinstance(error, OperationError) else 'retention_transport_uncertain'}), operation_id))
                raise
            with self.store.connection() as c:
                c.execute("UPDATE operations SET status='retention_succeeded',body=body || %s::jsonb,updated_at=now() "
                          "WHERE operation_id=%s", (json.dumps({'result': result}), operation_id))


async def start(app,env=None):
    env=os.environ if env is None else env
    app.state.client_operations=None;app.state.client_operations_task=None
    if env.get('SEMANTIER_CLIENT_OPERATIONS_ENABLED')!='1':return
    service=ClientOperations(env);await asyncio.to_thread(service.check)
    filex=getattr(app.state,'filex',None)
    if filex is None:raise ValueError('Client operations diagnostics require FileX')
    service.feedback.documents=filex.diagnostic_documents()
    for target_id,publisher in service.targets.publishers.items():
        remote=publisher.remote_target
        failures=(OperationError,OSError)+( (remote.transport.R2RequestError,) if remote and getattr(remote,'provider',None)!='ecs' else () )
        try:
            await asyncio.to_thread(publisher.initialize_channel)
        except failures as error:
            service.targets.errors[target_id]=error.code if isinstance(error,OperationError) else 'delivery_target_unavailable'
    app.state.client_operations=service
    async def tick():
        while True:
            try:await asyncio.to_thread(service.maintain)
            except Exception:logging.getLogger(__name__).exception('client operations maintenance unavailable')
            await asyncio.sleep(30)
    app.state.client_operations_task=asyncio.create_task(tick())


async def stop(app):
    task=getattr(app.state,'client_operations_task',None)
    if task:
        task.cancel()
        try:await task
        except asyncio.CancelledError:pass


def main():
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['migrate','grant','grant-configured-admin','grant-targets','qualify-channel1','reconcile-channel1-probe','publish-channel1-manual','stage-channel1-manual','bind-channel1-first-oss-head']);parser.add_argument('--app-role',default='semantier_app');parser.add_argument('--user-id');parser.add_argument('--capability',action='append',default=[]);parser.add_argument('--legacy-target-id', choices=['channel1','channel2','channel3']);parser.add_argument('--delivery-target',action='append',default=[]);parser.add_argument('--action',action='append',default=[]);parser.add_argument('--spec',type=Path);parser.add_argument('--operation-id')
    parser.add_argument('--empty-head-sha256')
    parser.add_argument('--published-head-sha256')
    parser.add_argument('--incumbent-head-sha256')
    parser.add_argument('--native-setup-proof', type=Path)
    parser.add_argument('--native-setup-proof-sha256')
    args=parser.parse_args()
    if args.command=='bind-channel1-first-oss-head' and not (
        args.empty_head_sha256 and args.published_head_sha256 and os.environ.get('SEMANTIER_MIGRATION_DATABASE_URL')
    ):
        parser.error('first-head binding requires both exact hashes and the private migration-owner database credential')
    proof_args = (args.incumbent_head_sha256, args.native_setup_proof, args.native_setup_proof_sha256)
    setup_proof = None
    if any(proof_args):
        if args.command != 'bind-channel1-first-oss-head' or not all(proof_args):
            parser.error('Setup evidence requires the first-head command, incumbent hash, receipt and receipt hash')
        try:
            with os.fdopen(os.open(args.native_setup_proof, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as stream:
                raw = stream.read(16 * 1024 + 1)
            if len(raw) > 16 * 1024 or hashlib.sha256(raw).hexdigest() != args.native_setup_proof_sha256:
                raise ValueError('Setup receipt hash differs')
            setup_proof = json.loads(raw)
        except (OSError, ValueError):
            parser.error('bounded Setup receipt with the exact SHA-256 is required')
    store=Store(os.environ.get('SEMANTIER_MIGRATION_DATABASE_URL') or os.environ['SEMANTIER_DATABASE_URL'],os.environ.get('SEMANTIER_CLIENT_SCHEMA','semantier_client_operations'))
    if args.command == 'grant-configured-admin':
        from agents.gateway_identity import get_user_record
        from agents.model_platform_admin import (
            PLATFORM_ADMIN_BOOTSTRAP, PLATFORM_ADMIN_USER_ID, is_platform_admin,
        )
        from client_operations.contracts import GRANTS

        if not os.environ.get('SEMANTIER_MIGRATION_DATABASE_URL'):
            parser.error('Platform grants require the private migration-owner database credential')
        login = (os.environ.get('SEMANTIER_ADMIN_USERNAME') or '').strip().lower()
        user = get_user_record(PLATFORM_ADMIN_USER_ID)
        if (not login or not user or not is_platform_admin(user)
                or user.get('platform_admin_bootstrap') != PLATFORM_ADMIN_BOOTSTRAP
                or user.get('password_login_name') != login):
            parser.error('The configured platform administrator must be bootstrapped first')
        channel = os.environ['SEMANTIER_CLIENT_CHANNEL']
        missing = GRANTS - store.permissions(PLATFORM_ADMIN_USER_ID, channel)
        if missing:
            store.grant(PLATFORM_ADMIN_USER_ID, missing, channel, additive=True)
        print('Client Operations platform administrator grants verified')
        return
    if args.command=='migrate':print(json.dumps(store.migrate(args.app_role,legacy_target_id=args.legacy_target_id)))
    else:
        if not args.user_id:parser.error('--user-id required')
        from agents.gateway_identity import get_user_record
        if not get_user_record(args.user_id):parser.error('existing governed user required')
        if args.command=='bind-channel1-first-oss-head':
            owner = ClientOperations({**os.environ, 'SEMANTIER_DATABASE_URL': store.dsn})
            owner.check()
            print(json.dumps(owner.publisher.bind_first_oss_head(
                args.user_id, empty_sha256=args.empty_head_sha256, published_sha256=args.published_head_sha256,
                setup_proof=setup_proof, incumbent_sha256=args.incumbent_head_sha256,
            )))
            return
        if args.command in {'qualify-channel1','reconcile-channel1-probe','publish-channel1-manual','stage-channel1-manual'}:
            if not args.spec:parser.error('--spec required')
            from client_operations.ecs_target import ECSTarget
            from client_operations.ecs_qualification import qualify, reconcile_aborted_probe
            spec=json.loads(args.spec.read_text())
            if args.command in {'publish-channel1-manual','stage-channel1-manual'}:
                from client_operations.ecs_manual_admission import publish_channel1_073
                target=ECSTarget.configured(spec,store)
                if args.command=='stage-channel1-manual':
                    result=publish_channel1_073(store,target,args.user_id,os.environ['SEMANTIER_CLIENT_CHANNEL'],spec['incoming_root'],stage_only=True)
                else:
                    result=publish_channel1_073(store,target,args.user_id,os.environ['SEMANTIER_CLIENT_CHANNEL'],spec['incoming_root'])
            elif args.command=='reconcile-channel1-probe':
                if not args.operation_id:parser.error('--operation-id required')
                result=reconcile_aborted_probe(store,ECSTarget.from_spec(spec),args.user_id,os.environ['SEMANTIER_CLIENT_CHANNEL'],args.operation_id)
            else:
                result=qualify(store,ECSTarget.from_spec(spec),args.user_id,os.environ['SEMANTIER_CLIENT_CHANNEL'],spec['incoming_root'])
            print(json.dumps(result))
            return
        if args.command=='grant-targets':
            store.grant_targets(args.user_id,args.delivery_target,args.action,os.environ['SEMANTIER_CLIENT_CHANNEL'])
        else:
            store.grant(args.user_id,args.capability,os.environ['SEMANTIER_CLIENT_CHANNEL'])
        print('Explicit platform grants recorded')


if __name__=='__main__':main()
