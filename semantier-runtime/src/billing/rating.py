"""Pure native-schema normalization and artifact-pinned Decimal rating.

These versioned schema families are authored protocol contracts, not a live
provider qualification or an assertion that every native usage field is supported.
"""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from decimal import Decimal, localcontext, ROUND_HALF_EVEN
from types import MappingProxyType
from typing import Mapping

from contracts.billing import NormalizedUsage, currency_code, decimal_amount

MILLION = Decimal(1000000)


def _counter(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError('counter must be a non-negative integer')
    return value


def _normalize_usage_v1(provider: str, raw: dict) -> NormalizedUsage:
    provider = {'azure_openai': 'azure', 'aws_bedrock': 'bedrock', 'volcano': 'ark', 'alibaba': 'dashscope'}.get(provider, provider)
    if provider == 'bedrock':
        names = {'inputTokens', 'outputTokens', 'totalTokens', 'cacheReadInputTokens', 'cacheWriteInputTokens'}
        ordinary, output = _counter(raw.get('inputTokens')), _counter(raw.get('outputTokens'))
        read, write, reasoning = _counter(raw.get('cacheReadInputTokens', 0)), _counter(raw.get('cacheWriteInputTokens', 0)), None
        total = None if ordinary is None else ordinary + read + write
    elif provider in ('azure', 'ark', 'dashscope'):
        dash = provider == 'dashscope' and 'input_tokens' in raw
        ik, ok = ('input_tokens', 'output_tokens') if dash else ('prompt_tokens', 'completion_tokens')
        names = {ik, ok, 'total_tokens', 'prompt_tokens_details', 'completion_tokens_details', 'cached_tokens', 'input_tokens_details', 'output_tokens_details'}
        total, output = _counter(raw.get(ik)), _counter(raw.get(ok))
        details = raw.get('prompt_tokens_details') or raw.get('input_tokens_details') or {}
        out_details = raw.get('completion_tokens_details') or raw.get('output_tokens_details') or {}
        read = _counter(details.get('cached_tokens', raw.get('cached_tokens', 0)))
        write = _counter(details.get('cache_creation_tokens', 0))
        reasoning = _counter(out_details.get('reasoning_tokens'))
        ordinary = None if total is None else total - read - write
        if ordinary is not None and ordinary < 0:
            raise ValueError('cache subsets exceed input')
        if reasoning is not None and output is not None and reasoning > output:
            raise ValueError('reasoning subset exceeds output')
        nested_unknown = set(details) - {'cached_tokens', 'cache_creation_tokens'}
        nested_unknown |= set(out_details) - {'reasoning_tokens'}
    else:
        raise ValueError('unsupported native schema')
    unknown = set(raw) - names
    if provider != 'bedrock':
        unknown |= nested_unknown
    total_key = 'totalTokens' if provider == 'bedrock' else 'total_tokens'
    if total_key in raw and total is not None and output is not None and _counter(raw[total_key]) != total+output:
        unknown.add('total_tokens_mismatch')
    missing = tuple(k for k, v in [('input_total', total), ('output_total', output)] if v is None)
    complete = 'MISSING' if len(missing) == 2 else 'PARTIAL' if missing or unknown else 'PROVIDER_REPORTED'
    return NormalizedUsage(provider,total,output,ordinary,read,write,reasoning,complete,missing,tuple(sorted(unknown)))


def _normalize_reporting_totals_v4(provider: str, raw: dict) -> NormalizedUsage:
    """Qualified DashScope text details are independent reporting subsets; totals own billing."""
    if provider not in ('dashscope', 'alibaba') or not isinstance(raw, dict):
        raise ValueError('v4 requires qualified DashScope OpenAI-compatible text usage')
    if any(key in raw for key in ('input_tokens', 'output_tokens', 'input_tokens_details',
                                  'output_tokens_details', 'cached_tokens')):
        raise ValueError('unsupported mixed native usage schema')
    clean = dict(raw)
    for key, total_key in (('prompt_tokens_details', 'prompt_tokens'),
                           ('completion_tokens_details', 'completion_tokens')):
        detail = raw.get(key)
        if detail is not None and not isinstance(detail, dict):
            raise ValueError('native token details must be objects or null')
        detail = dict(detail or {})
        total = _counter(raw.get(total_key))
        if 'text_tokens' in detail:
            text = _counter(detail.pop('text_tokens'))
            if text is None or (total is not None and text > total):
                raise ValueError('reporting text subset exceeds total or is missing')
        if 'image_tokens' in detail:
            image = _counter(detail['image_tokens'])
            if image == 0:
                detail.pop('image_tokens')
        clean[key] = detail
    usage = _normalize_usage_v1(provider, clean)
    missing = list(usage.missing_fields)
    if raw.get('total_tokens') is None:
        missing.append('total_tokens')
    completeness = usage.completeness
    if completeness == 'PROVIDER_REPORTED' and missing:
        completeness = 'PARTIAL'
    return replace(usage, completeness=completeness, missing_fields=tuple(missing),
                   normalizer_version='native-usage.v4',
                   inclusion_rules_version='provider-inclusion.v4')


def _normalize_openai_responses(raw):
    """Normalize the native text-only Responses counters as disjoint quantities."""
    if not isinstance(raw, dict):
        raise ValueError('native Responses usage must be an object')
    detail_fields = {
        'input_tokens_details': {'cached_tokens', 'cache_write_tokens'},
        'output_tokens_details': {'reasoning_tokens'},
    }
    unsupported = set(raw) - {'input_tokens', 'output_tokens', 'total_tokens', *detail_fields}
    details = {}
    for key, known in detail_fields.items():
        value = raw.get(key)
        if value is not None and not isinstance(value, dict):
            raise ValueError('native token details must be objects or null')
        value = {} if value is None else value
        unsupported.update(f'{key}.{field}' for field in set(value) - known)
        details[key] = {field: _counter(value[field]) for field in known if field in value}
    input_details = details['input_tokens_details']
    output_details = details['output_tokens_details']
    if 'cache_write_tokens' in input_details and input_details['cache_write_tokens'] is None:
        raise ValueError('reported cache_write_tokens requires an integer')
    cache_read = input_details.get('cached_tokens')
    cache_write = input_details.get('cache_write_tokens', 0)
    usage = _normalize_usage_v1('azure', {
        'prompt_tokens': raw.get('input_tokens'),
        'completion_tokens': raw.get('output_tokens'),
        **({'total_tokens': raw['total_tokens']} if raw.get('total_tokens') is not None else {}),
        'prompt_tokens_details': {'cached_tokens': cache_read or 0, 'cache_creation_tokens': cache_write},
        'completion_tokens_details': output_details,
    })
    missing = list(usage.missing_fields)
    if raw.get('total_tokens') is None:
        missing.append('total_tokens')
    if cache_read is None:
        missing.append('input_tokens_details.cached_tokens')
    unsupported.update(usage.unsupported_fields)
    return replace(usage, provider='openai',
                   completeness='PARTIAL' if (missing or unsupported) and usage.completeness != 'MISSING'
                   else usage.completeness,
                   missing_fields=tuple(missing), unsupported_fields=tuple(sorted(unsupported)),
                   normalizer_version='native-usage.v6', inclusion_rules_version='provider-inclusion.v6')


def _normalize_astra_responses(raw):
    """Astra Responses v7; 30-minute cache writes only, preserve v6 replay."""
    if not isinstance(raw, dict):
        raise ValueError('native Astra Responses usage must be an object')
    clean = dict(raw)
    original = raw.get('input_tokens_details')
    missing, unsupported = [], []
    if isinstance(original, dict):
        details = dict(original)
        lifetime = details.pop('cache_write_tokens_details', None)
        clean['input_tokens_details'] = details
        total_write = _counter(details.get('cache_write_tokens'))
        if total_write is None:
            missing.append('input_tokens_details.cache_write_tokens')
        if not isinstance(lifetime, dict) or not {'ttl_30m_tokens','ttl_12h_tokens'} <= set(lifetime):
            missing.append('input_tokens_details.cache_write_tokens_details')
        else:
            short = _counter(lifetime['ttl_30m_tokens'])
            long = _counter(lifetime['ttl_12h_tokens'])
            if short is None or long is None:
                raise ValueError('Astra cache lifetimes must be integer counters')
            if total_write is not None and short + long != total_write:
                raise ValueError('Astra cache write lifetime counters do not sum')
            if long:
                unsupported.append('input_tokens_details.cache_write_tokens_details.ttl_12h_tokens')
            unsupported.extend('input_tokens_details.cache_write_tokens_details.' + name
                               for name in set(lifetime) - {'ttl_30m_tokens','ttl_12h_tokens'})
    else:
        missing.append('input_tokens_details.cache_write_tokens_details')
    value = _normalize_openai_responses(clean)
    missing = tuple(sorted(set(value.missing_fields) | set(missing)))
    unsupported = tuple(sorted(set(value.unsupported_fields) | set(unsupported)))
    return replace(value, normalizer_version='native-usage.v7', inclusion_rules_version='provider-inclusion.v7',
        completeness='PARTIAL' if (missing or unsupported) and value.completeness != 'MISSING' else value.completeness,
        missing_fields=missing, unsupported_fields=unsupported)


def normalize_usage(provider: str, raw: dict, *, normalizer_version='native-usage.v1',
                    inclusion_rules_version='provider-inclusion.v1') -> NormalizedUsage:
    """Fixed replay dispatch; the v1 interpretation and defaults remain frozen."""
    versions = (normalizer_version, inclusion_rules_version)
    if versions == ('native-usage.v1', 'provider-inclusion.v1'):
        return _normalize_usage_v1(provider, raw)
    if versions == ('native-usage.v4', 'provider-inclusion.v4'):
        return _normalize_reporting_totals_v4(provider, raw)
    if versions == ('native-usage.v7', 'provider-inclusion.v7'):
        if provider != 'openai':
            raise ValueError('v7 requires exact Astra Responses usage')
        return _normalize_astra_responses(raw)
    if versions == ('native-usage.v6', 'provider-inclusion.v6'):
        if provider != 'openai':
            raise ValueError('v6 requires OpenAI Responses usage')
        return _normalize_openai_responses(raw)
    openai_cache_writes = versions == ('native-usage.v5', 'provider-inclusion.v5')
    if versions == ('native-usage.v3', 'provider-inclusion.v3') or openai_cache_writes:
        if provider!='openai' or not isinstance(raw,dict):
            raise ValueError('v3 requires OpenAI chat completion usage')
        clean=dict(raw)
        unsupported=set()
        for key, reporting_only in (
                ('prompt_tokens_details',{'audio_tokens'}),
                ('completion_tokens_details',{'audio_tokens','accepted_prediction_tokens','rejected_prediction_tokens'})):
            details=raw.get(key)
            if details is not None and not isinstance(details,dict):
                raise ValueError('native token details must be objects or null')
            details=dict(details or {})
            known=reporting_only | ({'cached_tokens'} if key=='prompt_tokens_details' else {'reasoning_tokens'})
            if openai_cache_writes and key == 'prompt_tokens_details':
                known |= {'cache_write_tokens'}
            unsupported.update(key+'.'+field for field in set(details)-known)
            if openai_cache_writes and key == 'prompt_tokens_details' and 'cache_write_tokens' in details:
                if 'cache_creation_tokens' in details:
                    raise ValueError('conflicting cache write counters')
                write = _counter(details.pop('cache_write_tokens'))
                if write is None:
                    raise ValueError('reported cache_write_tokens requires an integer')
                details['cache_creation_tokens'] = write
            # Unsupported non-text dimensions remain visible and unrated.
            # Only explicit integer zero ancillary counters can be ignored.
            for field in reporting_only:
                if field in details and type(details[field]) is int and details[field]==0:
                    details.pop(field)
            clean[key]=details
        usage=_normalize_usage_v1('azure',clean)
        unsupported.update(usage.unsupported_fields)
        missing=list(usage.missing_fields)
        if raw.get('total_tokens') is None:missing.append('total_tokens')
        return replace(usage,provider=provider,
            completeness='PARTIAL' if (missing or unsupported) and usage.completeness=='PROVIDER_REPORTED' else usage.completeness,
            missing_fields=tuple(missing),unsupported_fields=tuple(sorted(unsupported)),normalizer_version=normalizer_version,
            inclusion_rules_version=inclusion_rules_version)
    if versions != ('native-usage.v2', 'provider-inclusion.v2'):
        raise ValueError('unsupported pinned normalizer version')
    if provider not in ('dashscope', 'alibaba'):
        raise ValueError('v2 requires Dashscope OpenAI-compatible text usage')
    if not isinstance(raw, dict):
        raise ValueError('native usage must be an object')
    # Do not merge the separate Dashscope-native aliases into this schema.
    if any(key in raw for key in ('input_tokens', 'output_tokens', 'input_tokens_details',
                                  'output_tokens_details', 'cached_tokens')):
        raise ValueError('unsupported mixed native usage schema')
    clean = dict(raw)
    for key in ('prompt_tokens_details', 'completion_tokens_details'):
        detail = raw.get(key)
        if detail is not None and not isinstance(detail, dict):
            raise ValueError('native token details must be objects or null')
    details = dict(raw.get('completion_tokens_details') or {})
    text = None
    if 'text_tokens' in details:
        text = _counter(details.pop('text_tokens'))
        if text is None:
            raise ValueError('reported text_tokens requires an integer')
    clean['completion_tokens_details'] = details
    usage = _normalize_usage_v1(provider, clean)
    unsupported = set(usage.unsupported_fields)
    missing = list(usage.missing_fields)
    # Text is reporting detail including reasoning, not an additional charge.
    if text is not None:
        if usage.reasoning_subset is not None and usage.reasoning_subset > text:
            raise ValueError('reasoning subset exceeds text')
        if usage.output_total is not None and text != usage.output_total:
            unsupported.add('text_tokens_total_mismatch')
    if raw.get('total_tokens') is None:
        missing.append('total_tokens')
    completeness = usage.completeness
    if completeness == 'PROVIDER_REPORTED' and (missing or unsupported):
        completeness = 'PARTIAL'
    return replace(usage, completeness=completeness, missing_fields=tuple(missing),
                   unsupported_fields=tuple(sorted(unsupported)),
                   normalizer_version=normalizer_version,
                   inclusion_rules_version=inclusion_rules_version)


@dataclass(frozen=True)
class PriceVersion:
    version_id: str
    currency: str
    rates: Mapping[str, str]
    min_input: int = 0
    max_input: int | None = None
    unit: int = 1000000
    fixed_fee: str = '0'
    provider: str = ''
    model: str = ''
    region: str = ''
    tier: str = ''
    effective_from: str = '1970-01-01T00:00:00Z'
    effective_to: str | None = None
    provenance: str = 'authored-fixture'
    supplier_time_band: Mapping | None = None

    def __post_init__(self):
        if not self.version_id or not self.provenance or self.unit <= 0 or self.min_input < 0 or (self.max_input is not None and self.max_input < self.min_input):
            raise ValueError('invalid price version')
        currency_code(self.currency)
        for value in self.rates.values():
            decimal_amount(value)
        decimal_amount(self.fixed_fee)
        for stamp in (self.effective_from, self.effective_to):
            if stamp and datetime.fromisoformat(stamp.replace('Z', '+00:00')).utcoffset() is None:
                raise ValueError('price timestamps require timezone')
        for key in ('effective_from','effective_to'):
            stamp=getattr(self,key)
            if stamp:
                object.__setattr__(self,key,datetime.fromisoformat(stamp.replace('Z','+00:00')).astimezone(timezone.utc).isoformat().replace('+00:00','Z'))
        if self.effective_to and self.effective_to<=self.effective_from: raise ValueError('empty price interval')
        object.__setattr__(self,'rates',MappingProxyType(dict(self.rates)))
        if self.supplier_time_band is not None:
            import re

            band = self.supplier_time_band
            dimensions = {'uncached_input', 'cache_read_input', 'output_total'}
            if ((self.provider, self.model, self.region, self.currency) !=
                    ('dashscope', 'deepseek-v4.1-flash-1017', 'cn-beijing', 'CNY')
                    or self.unit != 1000000 or decimal_amount(self.fixed_fee) != 0
                    or not isinstance(band, Mapping)
                    or set(band) != {'window', 'offpeak_rates', 'source_version'}
                    or not isinstance(band['window'], Mapping)
                    or not isinstance(band['offpeak_rates'], Mapping)
                    or not re.fullmatch(r'sha256:[a-f0-9]{64}', str(band['source_version']))
                    or band['window'] != {
                        'timezone': 'Asia/Shanghai', 'offpeak_start': '22:00', 'offpeak_end': '08:00',
                        'source_ref': 'https://help.aliyun.com/zh/model-studio/model-pricing#deepseek',
                        'parser_version': 'alibaba-official-tables.v2'}
                    or set(self.rates) != dimensions or set(band['offpeak_rates']) != dimensions
                    or any(decimal_amount(band['offpeak_rates'][k]) > decimal_amount(self.rates[k]) for k in dimensions)):
                raise ValueError('unqualified Beijing supplier time-band price')
            object.__setattr__(self, 'supplier_time_band', MappingProxyType({
                **band, 'window': MappingProxyType(dict(band['window'])),
                'offpeak_rates': MappingProxyType(dict(band['offpeak_rates'])),
            }))

    def to_dict(self):
        value = {key: (dict(item) if key == 'rates' else item) for key,item in self.__dict__.items()
                 if key != 'supplier_time_band'}
        if self.supplier_time_band is not None:
            value['supplier_time_band'] = {k:dict(v) if isinstance(v, Mapping) else v
                                           for k,v in self.supplier_time_band.items()}
        return value


def resolve_price(prices, input_total, *, at: str | None = None) -> PriceVersion:
    if input_total is None:
        raise ValueError('price unavailable: input total unknown')
    moment = datetime.fromisoformat(at.replace('Z','+00:00')) if at else None
    selected = [p for p in prices if p.min_input <= input_total and (p.max_input is None or input_total <= p.max_input)
                and (moment is None or (datetime.fromisoformat(p.effective_from.replace('Z','+00:00')) <= moment and
                     (p.effective_to is None or moment < datetime.fromisoformat(p.effective_to.replace('Z','+00:00')))))]
    if len(selected) != 1:
        raise ValueError('price ambiguous' if selected else 'price unavailable')
    return selected[0]


def rate_usage(usage: NormalizedUsage, price: PriceVersion, *, at=None, until=None) -> Decimal:
    if usage.completeness not in ('PROVIDER_REPORTED', 'RECONCILED'):
        raise ValueError('price cannot finalize incomplete native usage')
    resolve_price([price],usage.input_total,at=at)
    rates = price.rates
    if price.supplier_time_band is not None:
        from billing.supplier_catalog import supplier_time_band

        if until is None:
            raise ValueError('BILLING_TIME_UNAVAILABLE')
        resolve_price([price],usage.input_total,at=until)
        if supplier_time_band(at, price.supplier_time_band['window'], until=until) == 'offpeak':
            rates = price.supplier_time_band['offpeak_rates']
    with localcontext() as ctx:
        ctx.prec = 50
        cost = decimal_amount(price.fixed_fee)
        for key in ('uncached_input','cache_read_input','cache_write_input','output_total'):
            quantity = getattr(usage,key)
            if quantity is None:
                raise ValueError('price cannot finalize missing counter')
            if quantity:
                if key not in rates:
                    raise ValueError('price unavailable for '+key)
                cost += Decimal(quantity)*decimal_amount(rates[key])/Decimal(price.unit)
        return cost.quantize(Decimal('.000000000001'),rounding=ROUND_HALF_EVEN)


@dataclass(frozen=True)
class FxQuote:
    quote_id: str
    base: str
    quote: str
    rate: str
    source: str
    observed_at: str
    purpose: str = 'reporting'

    def __post_init__(self):
        currency_code(self.base); currency_code(self.quote)
        if self.base == self.quote or not decimal_amount(self.rate) or not self.quote_id or not self.source:
            raise ValueError('invalid FX quote')
        if datetime.fromisoformat(self.observed_at.replace('Z','+00:00')).utcoffset() is None:
            raise ValueError('FX timestamps require timezone')
        object.__setattr__(self,'observed_at',datetime.fromisoformat(self.observed_at.replace('Z','+00:00')).astimezone(timezone.utc).isoformat().replace('+00:00','Z'))

    def convert(self, amount, source, target):
        amount=decimal_amount(amount)
        if source == target: return amount
        if (source,target)==(self.base,self.quote): return amount*Decimal(self.rate)
        if (source,target)==(self.quote,self.base): return amount/Decimal(self.rate)
        raise ValueError('FX orientation unavailable')


def _usd(amount,currency,fx):
    currency_code(currency)
    if currency=='USD': return decimal_amount(amount)
    if fx is None: raise ValueError('FX unavailable')
    return fx.convert(amount,currency,'USD')


def _text(value):
    return format(value,'f').rstrip('0').rstrip('.') if '.' in format(value,'f') else format(value,'f')


def standard_usd_rates(price,fx=None):
    return {key:_text(_usd(value,price.currency,fx)*MILLION/Decimal(price.unit)) for key,value in price.rates.items()}


def effective_usd_per_million(cost,currency,total_tokens,fx=None,*,complete=True):
    result={'known_cost':{'amount':format(decimal_amount(cost),'f') if cost is not None else None,'currency':currency},'usd_per_million':None,'reason':None,'complete':complete,'fx_quote_id':fx.quote_id if fx else None}
    if not complete: result['reason']='unpriced_or_partial_coverage'
    elif total_tokens is None or total_tokens<=0: result['reason']='zero_or_unknown_denominator'
    else: result['usd_per_million']=_text(_usd(cost,currency,fx)*MILLION/Decimal(total_tokens))
    return result


def capacity_report(cost,currency,utilized_tokens,capacity_tokens,period,allocation_policy,fx=None):
    if capacity_tokens<=0 or utilized_tokens<0 or utilized_tokens>capacity_tokens or not period or not allocation_policy:
        raise ValueError('invalid capacity allocation')
    return effective_usd_per_million(cost,currency,utilized_tokens,fx) | {'period':period,'allocation_policy':allocation_policy,'idle_fraction':_text(Decimal(capacity_tokens-utilized_tokens)/Decimal(capacity_tokens)),'basis':'allocated_capacity; not invoice or marginal cash cost'}


def realized_report(cost,currency,total_tokens,period,allocation_policy,fx=None,*,complete=True,tax_basis='excluded',discount_basis='gross',cost_status='RATED'):
    """Period-attributed economics; never asserts an invoice or useful-task equivalence."""
    if not period or not allocation_policy or cost_status not in ('ESTIMATED','RATED','RECONCILED'):
        raise ValueError('realized cost requires a pinned period and allocation basis')
    return effective_usd_per_million(cost,currency,total_tokens,fx,complete=complete) | {'period':period,'allocation_policy':allocation_policy,'tax_basis':tax_basis,'discount_basis':discount_basis,'cost_status':cost_status}


def conservative_reservation(input_bound: int, output_bound: int, price: PriceVersion) -> Decimal:
    """Price a conservative request bound, never fabricate a provider usage receipt."""
    from decimal import ROUND_CEILING
    if any(type(n) is not int or n < 0 for n in (input_bound, output_bound)):
        raise ValueError('bounded token counts required')
    if price.min_input != 0 or price.max_input is not None and input_bound > price.max_input:
        raise ValueError('reservation price tier unavailable')
    keys = ('uncached_input', 'cache_read_input', 'cache_write_input', 'output_total')
    if price.supplier_time_band is not None:
        # The source declares implicit cache only. Peak rates cover both bands.
        keys = ('uncached_input', 'cache_read_input', 'output_total')
    if set(price.rates) != set(keys):
        raise ValueError('reservation pricing dimensions unavailable')
    with localcontext() as context:
        context.prec = 50
        rate = max(Decimal(price.rates[k]) for k in keys[:-1])
        amount = Decimal(price.fixed_fee) + (input_bound * rate + output_bound * Decimal(price.rates['output_total'])) / Decimal(price.unit)
        return amount.quantize(Decimal('.000000000001'), rounding=ROUND_CEILING)
