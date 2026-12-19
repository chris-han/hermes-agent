"""Conservative finalization of the complete retained physical-attempt evidence."""


def final_native_observation(receipts,expected_provider=None):
    if not receipts:
        return None
    if any(r['physical_send_count']!=1 for r in receipts):
        return None
    if receipts[-1]['completion_state']!='FINAL':
        return None
    finals=[r for r in receipts if r['completion_state']=='FINAL']
    if not finals:
        return None
    last=finals[-1]
    if expected_provider and last['provider']!=expected_provider:
        return None
    if any(r['provider']!=last['provider'] or r['raw_usage']!=last['raw_usage'] for r in finals):
        return None
    return last



def supplier_rating_interval(receipts, expected_provider, raw_usage, send_claimed_at):
    """Bound provider execution by the durable physical claim and first final capture."""
    final = final_native_observation(receipts, expected_provider)
    if not send_claimed_at or final is None or final['raw_usage'] != raw_usage:
        raise ValueError('BILLING_TIME_UNAVAILABLE')
    first = next(row for row in receipts if row['completion_state'] == 'FINAL')
    if not first.get('observed_at'):
        raise ValueError('BILLING_TIME_UNAVAILABLE')
    return {'at': send_claimed_at, 'until': first['observed_at']}
