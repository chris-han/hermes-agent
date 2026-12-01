"""Read-only personal rights projection owned by Billing Commerce.

Only fulfilled effective subscription rows are inputs. Installation, quote,
client claims, trial credit and arbitrary ledger balances are not entitlements.
This module publishes no offer, price, grant or payment event.
"""
from dataclasses import dataclass
from datetime import datetime
import re

from psycopg import sql

_HASH = re.compile(r'^sha256:[a-f0-9]{64}$')
_ID = re.compile(r'^[A-Za-z0-9_.:-]{1,128}$')


def _validate_plugin_entry(entry):
    if (set(entry) != {'kind','capability_id','package_ref','package_hash','use_mode'}
            or entry.get('kind')!='plugin_capability'
            or any(not isinstance(entry[k],str) or not _ID.fullmatch(entry[k])
                   for k in ('capability_id','package_ref'))
            or not isinstance(entry['package_hash'],str) or not _HASH.fullmatch(entry['package_hash'])
            or not isinstance(entry['use_mode'],str) or entry['use_mode'] not in {'advisory','executable'}):
        raise ValueError('invalid plugin entitlement')


@dataclass(frozen=True)
class PluginEntitlementRequirement:
    """Exact server-owned package/use requirement, never installation authority."""
    capability_id: str
    package_ref: str
    package_hash: str
    use_mode: str

    def __post_init__(self):
        _validate_plugin_entry(self.entry())

    def entry(self):
        return dict(kind='plugin_capability',capability_id=self.capability_id,package_ref=self.package_ref,
                    package_hash=self.package_hash,use_mode=self.use_mode)


def require_plugin_entitlement(rights,requirement):
    if not isinstance(requirement,PluginEntitlementRequirement):
        raise ValueError('exact server plugin entitlement requirement required')
    if requirement.entry() not in rights['plugin_capabilities']:
        raise PermissionError('plugin_subscription_required')


def _utc(at):
    if not isinstance(at,datetime) or at.tzinfo is None or at.utcoffset().total_seconds() != 0:
        raise ValueError('UTC entitlement time required')


def project_entitlements(subscriptions, *, now):
    _utc(now)
    seats, plugins, refs = 0, [], []
    for row in subscriptions:
        _utc(row['starts_at'])
        _utc(row['ends_at'])
        if not row['starts_at'] <= now < row['ends_at']:
            continue
        entries = row['product'].get('personal_entitlements', [])
        if not isinstance(entries,list) or len(entries)>64:
            raise ValueError('invalid personal entitlements')
        for entry in entries:
            if not isinstance(entry,dict):
                raise ValueError('invalid personal entitlement')
            if entry.get('kind') == 'windows_device_seat':
                if (set(entry) != {'kind','quantity'} or type(entry['quantity']) is not int
                        or not 1 <= entry['quantity'] <= 2147483647):
                    raise ValueError('invalid Windows seat quantity')
                seats += entry['quantity']
            elif entry.get('kind') == 'plugin_capability':
                _validate_plugin_entry(entry)
                if entry not in plugins:
                    plugins.append(dict(entry))
            else:
                raise ValueError('unknown personal entitlement')
        if entries:
            refs.append(row['order_id'])
    return {'additional_windows_seats':seats,'plugin_capabilities':plugins,'order_refs':sorted(set(refs))}


def personal_subscription_rows(rows,*,development):
    """Only the existing simulated Commerce venues are currently qualified.

    A future live personal offer requires its actual published/financial owner;
    neither unknown snapshot provenance nor a test venue is production authority.
    """
    result=[]
    for row in rows:
        product=row['product']
        if not isinstance(product,dict):
            raise ValueError('personal subscription provenance unavailable')
        if product.get('personal_entitlements',[])==[]:
            continue
        environment=product.get('environment')
        if not isinstance(environment,str) or environment not in {'DEVELOPMENT','ALIPAY_SANDBOX'}:
            raise ValueError('personal subscription provenance unqualified')
        if development:
            result.append(row)
    return result


async def effective_entitlements(connection, *, billing_schema, organization_id, account_id, currency, user_id):
    """Same database/transaction as quota; caller resolves canonical account access."""
    from agents.model_gateway.account_sync_store import _schema
    schema=sql.Identifier(_schema(billing_schema))
    rows=await (await connection.execute(sql.SQL('''SELECT s.order_id,s.product,s.starts_at,s.ends_at
        FROM {ns}.commerce_subscriptions s
        JOIN {ns}.commerce_orders o USING(order_id,organization_id,account_id)
        JOIN {ns}.commerce_fulfillment f USING(order_id)
        WHERE s.organization_id=%s AND s.account_id=%s AND s.product->>'currency'=%s
          AND o.status='ACTIVE' AND f.fulfilled_at IS NOT NULL AND f.reconciliation_reason IS NULL
          AND s.product=o.product AND s.starts_at<=now() AND s.ends_at>now()
        ORDER BY s.order_id FOR SHARE OF o,f''').format(ns=schema),
        (organization_id,account_id,currency))).fetchall()
    now=await (await connection.execute('SELECT now() AS at')).fetchone()
    from billing.commerce import configured
    development=configured(None,channels={}).development
    rows=personal_subscription_rows(rows,development=development)
    result=project_entitlements(rows,now=now['at'])
    result['development_additional_windows_seats']=project_entitlements(
        [row for row in rows if row['product'].get('environment') in {'DEVELOPMENT','ALIPAY_SANDBOX'}],
        now=now['at'])['additional_windows_seats']
    if development:
        grants=await (await connection.execute(sql.SQL("""SELECT e.event_id,e.payload
            FROM {ns}.financial_policy_events e
            WHERE e.organization_id=%s AND e.target=%s AND e.operation='personal_entitlement.test_issue'
              AND e.payload->>'account_id'=%s AND e.payload->>'currency'=%s AND e.payload->>'user_id'=%s
              AND NOT EXISTS(SELECT 1 FROM {ns}.financial_policy_events r
                WHERE r.organization_id=e.organization_id AND r.target=e.event_id
                  AND r.operation='personal_entitlement.test_revoke') ORDER BY e.event_id""").format(ns=schema),
            (organization_id,account_id,account_id,currency,user_id))).fetchall()
        test_rows=[]
        for grant in grants:
            payload=grant['payload']
            if payload.get('source')!='DEVELOPMENT_TEST_ISSUER' or payload.get('schema_version')!='personal_test_entitlement.v1' or payload.get('payment_received') is not False:
                raise ValueError('invalid DEVELOPMENT entitlement provenance')
            test_rows.append(dict(order_id=grant['event_id'],product=payload,
                starts_at=datetime.fromisoformat(payload['starts_at']),ends_at=datetime.fromisoformat(payload['ends_at'])))
        extra=project_entitlements(test_rows,now=now['at'])
        result['additional_windows_seats']+=extra['additional_windows_seats']
        result['development_additional_windows_seats']+=extra['additional_windows_seats']
        for plugin in extra['plugin_capabilities']:
            if plugin not in result['plugin_capabilities']:
                result['plugin_capabilities'].append(plugin)
        result['development_grant_refs']=extra['order_refs']
    return result


async def lock_personal_capabilities(connection,user_id):
    """Serialize personal seat operations and append-only test-right changes."""
    await connection.execute('SELECT pg_advisory_xact_lock(hashtextextended(%s,0))',('managed-windows:'+user_id,))
