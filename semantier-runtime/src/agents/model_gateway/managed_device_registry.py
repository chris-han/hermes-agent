"""Personal-account managed Windows registry over the existing gateway store.

Hardware attestation is a separate trusted verifier dependency, absent by default.
Inference tokens and caller-provided assurance strings cannot enroll a device.
"""
from dataclasses import dataclass
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
import json
import secrets
import re

from fastapi import HTTPException
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from agents.model_gateway.device_connections import DeviceConnections
from agents.model_gateway.managed_device_proof import verify_enrollment


@dataclass(frozen=True)
class ManagedDevicePolicy:
    mode: str = 'hardware_attested'
    environment: str = 'production'

    def __post_init__(self):
        if self.mode not in {'hardware_attested','development_key_proof','development_account_first'}:
            raise ValueError('unknown server managed device policy')
        if self.mode!='hardware_attested' and self.environment!='development':
            raise ValueError('key-possession enrollment requires server DEVELOPMENT configuration')

    @classmethod
    def from_environment(cls,env):
        return cls(env.get('SEMANTIER_MANAGED_DEVICE_POLICY','hardware_attested'),
                   env.get('SEMANTIER_ENVIRONMENT','production').strip().lower())

    @property
    def account_first(self):
        return self.mode=='development_account_first'

    @property
    def key_proof_only(self):
        return self.mode=='development_key_proof'


@dataclass(frozen=True)
class ManagedWindowsCapacity:
    """Trusted server composition input; never parsed from device request data.

    Higher capacity requires an exact qualification reference owned by deployment.
    Constructing this value does not itself qualify Windows hardware or throughput.
    """
    limit: int = 2
    revision: str = 'included-two.v1'
    qualification_ref: str | None = None
    qualification_hash: str | None = None

    def __post_init__(self):
        if (type(self.limit) is not int or not 2 <= self.limit <= 2147483647
                or not isinstance(self.revision,str) or not 1 <= len(self.revision) <= 128
                or (self.limit > 2 and (not isinstance(self.qualification_ref,str)
                                      or not 1 <= len(self.qualification_ref) <= 256
                                      or not isinstance(self.qualification_hash,str)
                                      or not re.fullmatch(r'sha256:[a-f0-9]{64}',self.qualification_hash)))):
            raise ValueError('versioned qualified Windows capacity required')


class ManagedDeviceRegistry:
    def __init__(self, store, *, billing_schema, attestation_verifier=None, capacity=None, policy=None):
        self.store = store
        self.access = DeviceConnections(store, None, billing_schema=billing_schema)
        self.attestation_verifier = attestation_verifier
        if policy is not None and not isinstance(policy,ManagedDevicePolicy):
            raise ValueError('server-owned managed device policy required')
        self.policy=policy or ManagedDevicePolicy()
        if capacity is not None and not isinstance(capacity,ManagedWindowsCapacity):
            raise ValueError('server-owned Windows capacity required')
        self.capacity = capacity or ManagedWindowsCapacity()

    async def _access(self, c, actor, account_id, currency):
        await self.access.require_access(c, actor.user_id, actor.organization_id,
                                        actor.workspace_id, account_id, currency)

    @staticmethod
    def _scope(row, actor):
        if (row['user_id'], row['organization_id'], row['workspace_id']) != (
                actor.user_id, actor.organization_id, actor.workspace_id):
            raise HTTPException(403, 'device_actor_mismatch')

    async def _lock(self, c, actor):
        # One personal user, regardless of plugin, workspace or billing context.
        from billing.personal_entitlements import lock_personal_capabilities
        await lock_personal_capabilities(c,actor.user_id)

    async def challenge(self, actor, *, account_id, currency, public_key,
                        intent='register', replaces_device_id=None):
        try:
            if not isinstance(public_key, str) or len(public_key) > 2048:
                raise ValueError
            key = serialization.load_pem_public_key(public_key.encode('ascii'))
            if not isinstance(key, ec.EllipticCurvePublicKey) or not isinstance(key.curve, ec.SECP256R1):
                raise ValueError
        except (ValueError, TypeError, UnicodeError):
            raise HTTPException(422, 'p256_device_key_required') from None
        from agents.model_gateway.managed_device_proof import enrollment_message
        now = datetime.now(timezone.utc)
        context = dict(challenge_id='mdc_'+secrets.token_urlsafe(24), nonce=secrets.token_urlsafe(32),
                       user_id=actor.user_id, organization_id=actor.organization_id,
                       workspace_id=actor.workspace_id, account_id=account_id, currency=currency,
                       intent=intent, replaces_device_id=replaces_device_id,
                       expires_at=(now+timedelta(minutes=5)).isoformat())
        try:
            enrollment_message(context)
        except ValueError:
            raise HTTPException(422, 'invalid_device_intent') from None
        async with await self.store._connection() as c:
            await self._access(c, actor, account_id, currency)
            await c.execute('''INSERT INTO semantier_gateway.managed_device_challenges
                (challenge_id,user_id,context,public_key,expires_at) VALUES(%s,%s,%s::jsonb,%s,%s)''',
                (context['challenge_id'],actor.user_id,json.dumps(context),public_key,context['expires_at']))
        return {'context':context, 'assurance_required':'NOT_VERIFIED' if self.policy.key_proof_only else 'TPM_ATTESTED'}

    async def enroll(self, actor, challenge_id, signature, *, attestation):
        async with await self.store._connection() as c:
            await self._lock(c, actor)
            challenge = await (await c.execute('''SELECT * FROM semantier_gateway.managed_device_challenges
                WHERE challenge_id=%s FOR UPDATE''',(challenge_id,))).fetchone()
            if challenge is None or challenge['user_id'] != actor.user_id:
                raise HTTPException(404, 'device_challenge_unavailable')
            context = challenge['context']
            self._scope(context, actor)
            await self._access(c, actor, context['account_id'], context['currency'])
            try:
                fingerprint = verify_enrollment(challenge['public_key'],signature,context,now=datetime.now(timezone.utc))
            except ValueError:
                raise HTTPException(401, 'invalid_device_proof') from None
            if challenge['consumed_at']:
                raise HTTPException(409, 'device_challenge_consumed')
            if self.policy.key_proof_only:
                verified={'assurance':'NOT_VERIFIED','evidence_ref':None}
            else:
                if self.attestation_verifier is None:
                    raise HTTPException(503, 'hardware_attestation_unavailable')
                # Verifier must establish trusted chain + nonce + exact subject key.
                verified = await self.attestation_verifier(challenge, attestation)
                if (not isinstance(verified, dict) or verified.get('key_fingerprint') != fingerprint
                        or verified.get('challenge_id') != challenge_id
                        or verified.get('assurance') != 'TPM_ATTESTED'
                        or not isinstance(verified.get('evidence_ref'), str) or not verified['evidence_ref']):
                    raise HTTPException(403, 'hardware_attestation_rejected')
            old = await (await c.execute('''SELECT * FROM semantier_gateway.managed_devices
                WHERE user_id=%s AND key_fingerprint=%s FOR UPDATE''',(actor.user_id,fingerprint))).fetchone()
            if old:
                self._scope(old,actor)
                if (old['account_id'],old['currency']) != (context['account_id'],context['currency']):
                    raise HTTPException(403,'device_account_mismatch')
                if old['status'] != 'active':
                    raise HTTPException(403,'device_revoked')
                if not self.policy.key_proof_only and old['assurance']!='TPM_ATTESTED':
                    raise HTTPException(403,'hardware_attestation_required')
                if context['intent'] == 'replace':
                    raise HTTPException(409,'replacement_requires_new_key')
                device_id = old['device_id']
                await c.execute('UPDATE semantier_gateway.managed_devices SET last_seen_at=now() WHERE device_id=%s',(device_id,))
            else:
                if context['intent'] == 'reconnect':
                    raise HTTPException(404,'device_unavailable')
                replacing = context['replaces_device_id']
                if replacing:
                    prior = await (await c.execute('SELECT * FROM semantier_gateway.managed_devices WHERE device_id=%s FOR UPDATE',(replacing,))).fetchone()
                    if prior is None:
                        raise HTTPException(404,'device_unavailable')
                    self._scope(prior,actor)
                    if prior['status'] != 'active' or (prior['account_id'],prior['currency']) != (context['account_id'],context['currency']):
                        raise HTTPException(409,'replacement_unavailable')
                    await c.execute("UPDATE semantier_gateway.managed_devices SET status='revoked',revoked_at=now() WHERE device_id=%s",(replacing,))
                count = await (await c.execute("SELECT count(*) AS n FROM semantier_gateway.managed_devices WHERE user_id=%s AND status='active'",(actor.user_id,))).fetchone()
                from billing.personal_entitlements import effective_entitlements
                rights = await effective_entitlements(c, billing_schema=self.access.billing_schema,
                    organization_id=actor.organization_id, account_id=context['account_id'], currency=context['currency'], user_id=actor.user_id)
                if count['n'] >= 2 + rights['additional_windows_seats']:
                    raise HTTPException(409,'DEVICE_SEAT_LIMIT')
                if not replacing and count['n'] >= self.capacity.limit:
                    raise HTTPException(409,'TECHNICAL_DEVICE_LIMIT')
                device_id = 'md_'+secrets.token_urlsafe(24)
                await c.execute('''INSERT INTO semantier_gateway.managed_devices
                    (device_id,user_id,organization_id,workspace_id,account_id,currency,public_key,key_fingerprint,platform,assurance,attestation_ref,status)
                    VALUES(%s,%s,%s,%s,%s,%s,%s,%s,'windows',%s,%s,'active')''',
                    (device_id,actor.user_id,actor.organization_id,actor.workspace_id,context['account_id'],context['currency'],challenge['public_key'],fingerprint,verified['assurance'],verified['evidence_ref']))
            await c.execute('UPDATE semantier_gateway.managed_device_challenges SET consumed_at=now(),device_id=%s WHERE challenge_id=%s',(device_id,challenge_id))
            await c.execute('INSERT INTO semantier_gateway.audit VALUES(%s,now(),%s,%s,%s,%s,%s)',
                            (secrets.token_hex(16),actor.organization_id,actor.user_id,'managed_device.'+context['intent'],device_id,'v1'))
        return {'device_id':device_id,**self._hardware_fields(old['assurance'] if old else verified['assurance']),'status':'active',
                'capacity_revision':self.capacity.revision}

    def _hardware_fields(self,assurance):
        level='NOT_VERIFIED' if self.policy.key_proof_only else assurance
        return {'assurance':level,'hardware_attestation':level,'hardware_verified':level=='TPM_ATTESTED'}

    async def _device_rows(self,c,actor,account_id,currency):
        rows=await (await c.execute("""SELECT device_id,status,assurance,created_at,last_seen_at,revoked_at
            FROM semantier_gateway.managed_devices WHERE user_id=%s AND organization_id=%s AND workspace_id=%s
            AND account_id=%s AND currency=%s ORDER BY (status='active') DESC,created_at,device_id LIMIT 101""",
            (actor.user_id,actor.organization_id,actor.workspace_id,account_id,currency))).fetchall()
        return [{**row,**self._hardware_fields(row['assurance'])} for row in rows]

    async def devices(self, actor, *, account_id, currency):
        async with await self.store._connection() as c:
            await self._access(c,actor,account_id,currency)
            return (await self._device_rows(c,actor,account_id,currency))[:100]

    async def inventory(self,actor,*,account_id,currency):
        """Current authoritative counts; DEVELOPMENT grants are never purchases."""
        from billing.personal_entitlements import effective_entitlements
        async with await self.store._connection() as c:
            await self._lock(c,actor)
            await self._access(c,actor,account_id,currency)
            rows=await self._device_rows(c,actor,account_id,currency)
            rights=await effective_entitlements(c,billing_schema=self.access.billing_schema,
                organization_id=actor.organization_id,account_id=account_id,currency=currency,user_id=actor.user_id)
            active=(await (await c.execute("SELECT count(*) AS n FROM semantier_gateway.managed_devices WHERE user_id=%s AND status='active'",(actor.user_id,))).fetchone())['n']
            development=rights['development_additional_windows_seats']
            licensed=2+rights['additional_windows_seats']
            return {'included_windows_seats':2,'devices':rows[:100],'devices_has_more':len(rows)>100,
                'additional_seat_checkout':'unavailable','enrollment_policy':self.policy.mode,
                'enrollment_available':self.policy.key_proof_only or self.attestation_verifier is not None,'seat_summary':{
                    'included_windows_seats':2,'purchased_windows_seats':rights['additional_windows_seats']-development,
                    'development_windows_seats':development,'licensed_windows_seats':licensed,
                    'active_windows_devices':active,'new_enrollment_limit':min(licensed,self.capacity.limit),
                    'retained_above_capacity':max(0,active-self.capacity.limit),'capacity_revision':self.capacity.revision}}

    async def revoke(self, actor, device_id, *, account_id, currency):
        async with await self.store._connection() as c:
            await self._lock(c,actor)
            await self._access(c,actor,account_id,currency)
            row = await (await c.execute('SELECT * FROM semantier_gateway.managed_devices WHERE device_id=%s FOR UPDATE',(device_id,))).fetchone()
            if row is None:
                raise HTTPException(404,'device_unavailable')
            self._scope(row,actor)
            if (row['account_id'],row['currency']) != (account_id,currency):
                raise HTTPException(403,'device_account_mismatch')
            await c.execute("UPDATE semantier_gateway.managed_devices SET status='revoked',revoked_at=coalesce(revoked_at,now()) WHERE device_id=%s",(device_id,))
            await c.execute('INSERT INTO semantier_gateway.audit VALUES(%s,now(),%s,%s,%s,%s,%s)',
                            (secrets.token_hex(16),actor.organization_id,actor.user_id,'managed_device.revoke',device_id,'v1'))
        return {'device_id':device_id,'status':'revoked'}

    async def set_permissions(self, actor, device_id, *, account_id, currency, permissions):
        from agents.model_gateway.managed_device_proof import MANAGED_PERMISSIONS
        if (actor.token_id is not None or not isinstance(permissions,list)
                or any(not isinstance(p,str) or p not in MANAGED_PERMISSIONS for p in permissions)):
            raise HTTPException(403,'explicit_browser_device_consent_required')
        async with await self.store._connection() as c:
            await self._lock(c,actor)
            await self._active(c,actor,device_id,account_id,currency)
            await c.execute('UPDATE semantier_gateway.managed_devices SET managed_permissions=%s::jsonb WHERE device_id=%s',
                            (json.dumps(sorted(set(permissions))),device_id))
            await c.execute('INSERT INTO semantier_gateway.audit VALUES(%s,now(),%s,%s,%s,%s,%s)',
                            (secrets.token_hex(16),actor.organization_id,actor.user_id,'managed_device.consent',device_id,json.dumps(sorted(set(permissions)))))
        return {'device_id':device_id,'permissions':sorted(set(permissions))}

    async def _active(self, c, actor, device_id, account_id, currency):
        await self._access(c,actor,account_id,currency)
        row=await (await c.execute('SELECT * FROM semantier_gateway.managed_devices WHERE device_id=%s FOR UPDATE',(device_id,))).fetchone()
        if row is None:
            raise HTTPException(404,'device_unavailable')
        self._scope(row,actor)
        if (row['account_id'],row['currency']) != (account_id,currency):
            raise HTTPException(403,'device_account_mismatch')
        if row['status'] != 'active':
            raise HTTPException(403,'device_revoked')
        if row['assurance']!='TPM_ATTESTED' and not (self.policy.key_proof_only and row['assurance']=='NOT_VERIFIED'):
            raise HTTPException(403,'hardware_attestation_required')
        from billing.personal_entitlements import effective_entitlements
        rights=await effective_entitlements(c,billing_schema=self.access.billing_schema,
            organization_id=actor.organization_id,account_id=account_id,currency=currency,user_id=actor.user_id)
        covered=await (await c.execute("""SELECT device_id FROM semantier_gateway.managed_devices
            WHERE user_id=%s AND status='active' ORDER BY created_at,device_id LIMIT %s""",
            (actor.user_id,2+rights['additional_windows_seats']))).fetchall()
        if device_id not in {device['device_id'] for device in covered}:
            raise HTTPException(403,'additional_device_seat_entitlement_required')
        return row

    async def operation_challenge(self, actor, device_id, *, account_id, currency, permission,
                                  method, path, payload_hash):
        from agents.model_gateway.managed_device_proof import operation_message
        context=dict(request_ref='mdr_'+secrets.token_urlsafe(24),nonce=secrets.token_urlsafe(32),
                     device_id=device_id,user_id=actor.user_id,organization_id=actor.organization_id,
                     workspace_id=actor.workspace_id,account_id=account_id,currency=currency,
                     permission=permission,method=method,path=path,payload_hash=payload_hash,
                     expires_at=(datetime.now(timezone.utc)+timedelta(seconds=90)).isoformat())
        try:
            operation_message(context)
        except ValueError:
            raise HTTPException(422,'invalid_managed_operation') from None
        async with await self.store._connection() as c:
            await self._lock(c,actor)
            device=await self._active(c,actor,device_id,account_id,currency)
            if permission not in device['managed_permissions']:
                raise HTTPException(403,'dedicated_managed_permission_required')
            await c.execute('''INSERT INTO semantier_gateway.managed_device_requests
                (request_ref,device_id,context,expires_at) VALUES(%s,%s,%s::jsonb,%s)''',
                (context['request_ref'],device_id,json.dumps(context),context['expires_at']))
        return context

    # The scoped effect must use this transaction for durable ACK/data writes.
    # No bearer session is minted from a one-time request proof.
    @asynccontextmanager
    async def operation(self, actor, request_ref, signature, *, permission, method, path, payload_hash, plugin_requirement=None):
        from agents.model_gateway.managed_device_proof import verify_operation
        async with await self.store._connection() as c:
            await self._lock(c,actor)
            row=await (await c.execute('SELECT * FROM semantier_gateway.managed_device_requests WHERE request_ref=%s FOR UPDATE',(request_ref,))).fetchone()
            if row is None:
                raise HTTPException(404,'managed_request_unavailable')
            context=row['context']
            self._scope(context,actor)
            if (permission,method,path,payload_hash) != tuple(context[k] for k in ('permission','method','path','payload_hash')):
                raise HTTPException(403,'managed_request_mismatch')
            device=await self._active(c,actor,row['device_id'],context['account_id'],context['currency'])
            if permission not in device['managed_permissions']:
                raise HTTPException(403,'dedicated_managed_permission_required')
            if row['consumed_at'] is not None:
                raise HTTPException(409,'managed_request_consumed')
            if row['expires_at'] <= datetime.now(timezone.utc):
                raise HTTPException(401,'managed_request_expired')
            try:
                fingerprint=verify_operation(device['public_key'],signature,context,now=datetime.now(timezone.utc))
            except ValueError:
                raise HTTPException(401,'invalid_device_proof') from None
            if fingerprint != device['key_fingerprint']:
                raise HTTPException(401,'invalid_device_proof')
            if permission=='plugin:execute':
                from billing.personal_entitlements import effective_entitlements,PluginEntitlementRequirement,require_plugin_entitlement
                if not isinstance(plugin_requirement,PluginEntitlementRequirement):
                    raise HTTPException(403,'plugin_entitlement_binding_required')
                rights=await effective_entitlements(c,billing_schema=self.access.billing_schema,
                    organization_id=actor.organization_id,account_id=context['account_id'],currency=context['currency'],user_id=actor.user_id)
                try:
                    require_plugin_entitlement(rights,plugin_requirement)
                except PermissionError:
                    raise HTTPException(403,'plugin_subscription_required') from None
            elif plugin_requirement is not None:
                raise HTTPException(403,'plugin_execution_permission_required')
            await c.execute('UPDATE semantier_gateway.managed_device_requests SET consumed_at=now() WHERE request_ref=%s',(request_ref,))
            await c.execute('UPDATE semantier_gateway.managed_devices SET last_seen_at=now() WHERE device_id=%s',(row['device_id'],))
            yield c,context
