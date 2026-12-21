"""Exact acquisition bridge in one reporting currency, with half-even cent rounding."""

from datetime import date
from decimal import Decimal, ROUND_HALF_EVEN
import re

from services.governed_what_if_projection import NORMALIZED_BASIS_POINTS

CENTS_PER_MILLION = 100_000_000


def normalize_terms(pack: dict, changes: dict[str, str]) -> dict[str, str]:
    controls = {field["id"]: field for field in pack["controls"]}
    if changes.keys() - controls.keys():
        raise ValueError("UNKNOWN_SCENARIO_FIELD")
    result = {}
    for key, spec in controls.items():
        value = changes.get(key, spec["initial"])
        if not isinstance(value, str) or len(value) > 350 or "\x00" in value:
            raise ValueError("INVALID_SCENARIO_VALUE")
        if "choices" in spec and value not in {choice[0] for choice in spec["choices"]}:
            raise ValueError("INVALID_ASSUMPTION")
        if spec.get("type") == "number":
            if not re.fullmatch(r"[0-9]{1,7}(?:\.[0-9]{1,2})?", value) or not Decimal(
                str(spec["min"])
            ) <= Decimal(value) <= Decimal(str(spec["max"])):
                raise ValueError("INVALID_AMOUNT")
        if spec.get("type") == "date" and (
            date.fromisoformat(value).isoformat() != value or not spec["min"] <= value <= spec["max"]
        ):
            raise ValueError("INVALID_DATE")
        result[key] = value
    if not result["thesis"].strip():
        raise ValueError("THESIS_REQUIRED")
    if Decimal(result["pre"]) >= Decimal(result["votes"]):
        raise ValueError("PURCHASE_MUST_INCREASE_VOTES")
    if Decimal(result["cash"]) + Decimal(result["equity"]) > 100:
        raise ValueError("NEGATIVE_RESIDUAL_FUNDING")
    return result


def bp(value: str) -> int:
    return int(Decimal(value) * 100)


def _portion(cents: int, share: int) -> int:
    return int((Decimal(cents) * share / NORMALIZED_BASIS_POINTS).to_integral_value(rounding=ROUND_HALF_EVEN))


def bridge(terms: dict, target: dict[str, int], buyer: dict[str, int], control: str) -> dict:
    """Inputs are issuer currency units, buyer and EV in millions. Outputs are integer cents."""
    enterprise = int(Decimal(terms["price"]) * CENTS_PER_MILLION)
    debt, cash = target["debt"] * 100, target["cash"] * 100
    equity_value = enterprise - debt + cash
    balances = dict(enterprise=enterprise, target_debt=debt, target_cash=cash, equity_value=equity_value)
    if equity_value <= 0:
        return balances
    consideration = _portion(equity_value, bp(terms["votes"]) - bp(terms["pre"]))
    fees = _portion(consideration, bp(terms["fees"]))
    uses = consideration + fees
    raised = _portion(uses, bp(terms["equity"]))
    # Residual instrument absorbs the cent rounding. Net debt increases by
    # uses less outside equity irrespective of the buyer cash / debt split.
    cash_used = min(_portion(uses, bp(terms["cash"])), uses - raised)
    new_debt = uses - raised - cash_used
    liquidity = buyer["cash"] * CENTS_PER_MILLION - cash_used
    balances.update(
        consideration=consideration,
        fees=fees,
        uses=uses,
        raised=raised,
        cash_used=cash_used,
        new_debt=new_debt,
        liquidity=liquidity,
    )
    if control in {"yes", "no"}:
        consolidated = control == "yes"
        net = buyer["gross_debt"] * CENTS_PER_MILLION + new_debt - liquidity
        balances["net_debt"] = net + (debt - cash if consolidated else 0)
        acquired = target.get("ebitda") if consolidated else 0
        if acquired is not None:
            combined = buyer["ebitda"] * CENTS_PER_MILLION + acquired * 100
            if combined > 0:
                balances["ebitda"] = combined
    return balances
