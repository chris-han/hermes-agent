"""Version-aware normalization restoration through existing Billing/Gateway owners.

Caller must quiesce admitting processes before restore; retain this capable binary
until restoration and unresolved-admission checks complete. No inference is sent.
"""
import os,json,asyncio,sys
from agents.model_gateway.store import GatewayStore
from agents.model_gateway.embedded import EmbeddedClient,EmbeddedAccountAccess
from agents.model_gateway.platform_bootstrap import PlatformModelBootstrap,CONFIG_ENV,MODEL_IDS
from agents.model_gateway.default_activation import reconcile_platform_offer_price
from billing.store import BillingStore
async def require_drained(billing, *, normalizer_version=None):
 """Read-only refusal; callers quiesce admissions before checking this snapshot."""
 async with billing.connection() as connection:
  if normalizer_version is None:
   row=await (await connection.execute(
    "SELECT count(*) count FROM invocations WHERE hold_active OR settlement_state NOT IN ('SETTLED','NOT_APPLICABLE')"
   )).fetchone()
  else:
   row=await (await connection.execute(
    "SELECT count(*) count FROM invocations WHERE (attribution->>'normalizer_version'=%s OR attribution->>'usage_normalization_policy'='dashscope-reporting-totals.v4') AND (hold_active OR settlement_state NOT IN ('SETTLED','NOT_APPLICABLE'))",
    (normalizer_version,)
   )).fetchone()
 if row['count']:
  raise ValueError('unresolved admissions require capable reconciliation; do not replace the owner')


async def run(command, env=None):
 if command.get('action') not in {'preview','apply','restore'}:
  raise ValueError('unsupported normalization operation')
 env=dict(os.environ if env is None else env)
 if command['action']=='restore':
  if not isinstance(command.get('baseline_policy'),dict):
   raise ValueError('retained baseline policy required')
  env[CONFIG_ENV]=json.dumps(command['baseline_policy'])
 dsn=env['SEMANTIER_DATABASE_URL'];schema=env.get('SEMANTIER_MODEL_GATEWAY_BILLING_SCHEMA','semantier_billing')
 b=BillingStore(dsn,schema)
 if command['action']=='restore':
  # The operator must stop the admitting application before this one-off owner.
  # Immutable v4 admissions still need the retained v4 binary, even after routes revert.
  async with b.connection() as c:
   row=await (await c.execute("SELECT count(*) count FROM invocations WHERE (attribution->>'normalizer_version'='native-usage.v4' OR attribution->>'usage_normalization_policy'='dashscope-reporting-totals.v4') AND (hold_active OR settlement_state NOT IN ('SETTLED','NOT_APPLICABLE'))")).fetchone()
  if row['count'] != 0:
   raise ValueError('unresolved v4 admissions require v4-capable reconciliation; do not start an older image')
 g=GatewayStore(dsn);proxy=EmbeddedClient(g,b,json.loads(env['SEMANTIER_MODEL_EGRESS_ORIGINS']),env=env);access=EmbeddedAccountAccess(dsn,billing_schema=schema);owner=PlatformModelBootstrap(g,b,proxy,access,env)
 if command['action']=='preview':
  print(json.dumps({'result':'NORMALIZATION_POLICY_PREVIEW','pins':{m:[owner.policy['models'][m].get('normalizer_version'),owner.policy['models'][m].get('inclusion_rules_version')] for m in MODEL_IDS},'writes':0}));return
 if command['action']=='apply':
  result=await owner.reconcile_once();print(json.dumps({'result':'NORMALIZATION_BOUND','owner_result':result,'inference_requests':0}));return
 advanced=0
 for account in await owner.accounts():
  profiles=await owner.models(account['organization_id'],preview=True,model_ids=MODEL_IDS)
  for model,blueprint in profiles.items():
   advanced+=bool(await reconcile_platform_offer_price(access,account,model_id=model,blueprint=blueprint,restore_normalization=True))
 async with await g._connection() as c:
  left=await (await c.execute("SELECT count(*) count FROM semantier_gateway.deployments WHERE body->>'normalizer_version'='native-usage.v4'")).fetchone()
 if left['count'] != 0:
  raise ValueError('manual/ineligible v4 routes retained; do not start a v4-incompatible rollback image')
 print(json.dumps({'result':'BASELINE_NORMALIZATION_RESTORED_IN_NEW_VERSIONS','routes_advanced':advanced,'remaining_v4':0,'financial_history_unchanged':True,'inference_requests':0}))
def main():
 command=json.loads(sys.stdin.read())
 asyncio.run(run(command))

if __name__ == '__main__':
 main()
