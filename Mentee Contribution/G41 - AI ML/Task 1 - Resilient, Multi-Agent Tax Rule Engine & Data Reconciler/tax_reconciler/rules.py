import ast
import json
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, Optional, Protocol, Tuple

from .llm import LLMRouter
from .models import AssetInput, DepreciationResult


@dataclass(frozen=True)
class TaxRule:
    name: str
    source: str
    annual_rate: Decimal
    expression: Optional[str] = None


class TaxRuleProvider(Protocol):
    def get_rule(self, region: str, useful_life_years: int) -> TaxRule:
        ...


class DemoRuleProvider:
    """Illustrative straight-line rules; not suitable for tax filing."""

    def get_rule(self, region: str, useful_life_years: int) -> TaxRule:
        return TaxRule(
            name="Illustrative straight-line ({} years)".format(useful_life_years),
            source="built-in demo rules; not jurisdiction-specific",
            annual_rate=Decimal(1) / Decimal(useful_life_years),
        )

    def fingerprint(self) -> str:
        return "demo-straight-line-v1"


class JsonRuleProvider:
    """Loads rates keyed by region and useful life from a user-supplied JSON file."""

    def __init__(self, path: Path) -> None:
        with path.open("r", encoding="utf-8") as stream:
            raw = json.load(stream)
        if not isinstance(raw, dict):
            raise ValueError("rule file must be a JSON object keyed by region")
        self._rates: Dict[str, Dict[str, Decimal]] = {}
        for region, lifetimes in raw.items():
            if not isinstance(region, str) or not isinstance(lifetimes, dict):
                raise ValueError("rule entries for {!r} must be JSON objects".format(region))
            parsed_rates = {}
            for life, raw_rate in lifetimes.items():
                try:
                    rate = Decimal(str(raw_rate))
                except (ArithmeticError, ValueError) as error:
                    raise ValueError(
                        "invalid annual rate for region {!r}, useful life {!r}"
                        .format(region, life)
                    ) from error
                if not rate.is_finite() or rate <= 0 or rate > 1:
                    raise ValueError(
                        "annual rate for region {!r}, useful life {!r} must be greater than "
                        "0 and at most 1".format(region, life)
                    )
                parsed_rates[str(life)] = rate
            self._rates[region.lower()] = parsed_rates

    def get_rule(self, region: str, useful_life_years: int) -> TaxRule:
        try:
            rate = self._rates[region.lower()][str(useful_life_years)]
        except KeyError as error:
            raise ValueError(
                "no configured depreciation rule for region {!r}, useful life {}"
                .format(region, useful_life_years)
            ) from error
        return TaxRule(
            name="Configured annual-rate rule ({} years)".format(useful_life_years),
            source="user-supplied JSON rule file",
            annual_rate=rate,
        )

    def fingerprint(self) -> str:
        return json.dumps(
            {
                region: {life: str(rate) for life, rate in sorted(rates.items())}
                for region, rates in sorted(self._rates.items())
            },
            sort_keys=True,
        )


_FORMULA_NAMES = {"cost", "annual_rate", "bonus_rate"}
_FORMULA_OPERATORS = (ast.Add, ast.Sub, ast.Mult, ast.Div)


def _compile_formula(expression: str):
    if not isinstance(expression, str) or not expression.strip() or len(expression) > 512:
        raise ValueError("rule formula must be a non-empty expression of at most 512 characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError, ValueError) as error:
        raise ValueError("rule formula is not a valid expression") from error
    nodes = list(ast.walk(tree))
    if len(nodes) > 100:
        raise ValueError("rule formula is too complex")
    for node in nodes:
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _FORMULA_OPERATORS):
                raise ValueError("formula supports only +, -, *, and /")
        elif isinstance(node, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            continue
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, (ast.UAdd, ast.USub)):
                raise ValueError("formula contains an unsupported unary operator")
        elif isinstance(node, (ast.UAdd, ast.USub)):
            continue
        elif isinstance(node, ast.Name):
            if node.id not in _FORMULA_NAMES:
                raise ValueError("formula uses unsupported name {!r}".format(node.id))
        elif isinstance(node, ast.Load):
            continue
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int):
                raise ValueError("formula constants must be integers; use annual_rate for ratios")
        else:
            raise ValueError("formula contains unsupported syntax: {}".format(type(node).__name__))
    return compile(tree, "<tax-rule-formula>", "eval")


def _evaluate_compiled(
    compiled,
    cost: Decimal,
    annual_rate: Decimal,
    bonus_rate: Decimal,
) -> Decimal:
    value = eval(
        compiled,
        {"__builtins__": {}},
        {
            "cost": cost,
            "annual_rate": annual_rate,
            "bonus_rate": bonus_rate,
            "Decimal": Decimal,
        },
    )
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError("formula must return a finite Decimal value")
    return value


def evaluate_formula(
    expression: str,
    cost: Decimal,
    annual_rate: Decimal,
    bonus_rate: Decimal = Decimal(0),
) -> Decimal:
    compiled = _compile_formula(expression)
    zero_cost = _evaluate_compiled(compiled, Decimal(0), annual_rate, bonus_rate)
    if zero_cost != Decimal(0):
        raise ValueError("formula edge-case assertion failed: zero cost must yield zero")
    edge_cost = Decimal("1000")
    edge_result = _evaluate_compiled(compiled, edge_cost, annual_rate, bonus_rate)
    if not Decimal(0) < edge_result <= edge_cost:
        raise ValueError(
            "formula edge-case assertion failed: positive-cost depreciation must be "
            "greater than zero and no more than basis"
        )
    result = _evaluate_compiled(compiled, cost, annual_rate, bonus_rate)
    if result < 0 or result > cost:
        raise ValueError("formula result must be between zero and asset cost")
    return result


class NeuroSymbolicRuleProvider:
    """Uses LLMs only to propose restricted expressions; Decimal performs all math."""

    def __init__(
        self,
        base_provider: TaxRuleProvider,
        rule_context: str = "",
        router: Optional[LLMRouter] = None,
    ) -> None:
        self.base_provider = base_provider
        self.rule_context = rule_context
        self.router = router or LLMRouter.from_environment()
        self.last_path = "Deterministic fallback"
        self.chaos_mode = False
        self._formula_cache: Dict[str, Tuple[str, str]] = {}

    def set_chaos_mode(self, enabled: bool) -> None:
        self.chaos_mode = enabled

    def _resolve_formula(
        self,
        region: str,
        useful_life_years: int,
        context: str,
    ) -> Tuple[str, str]:
        cache_key = json.dumps([region.lower(), useful_life_years, self.rule_context, context])
        if cache_key in self._formula_cache:
            return self._formula_cache[cache_key]
        base_rule = self.base_provider.get_rule(region, useful_life_years)
        prompt = json.dumps(
            {
                "region": region,
                "useful_life_years": useful_life_years,
                "annual_rate": str(base_rule.annual_rate),
                "tax_rule_documentation": self.rule_context,
                "email_context_overrides": context,
                "allowed_variables": sorted(_FORMULA_NAMES),
            },
            sort_keys=True,
        )
        system_prompt = (
            "Generate a single Python arithmetic expression for annual depreciation using "
            "only cost, annual_rate, bonus_rate and integer constants. Supported operators: "
            "+ - * /. Return the expression alone, no code or prose. Formula must return zero "
            "for zero cost and 0 <= depreciation <= cost. Use only supplied documentation; "
            "never infer or invent tax law."
        )
        reply = self.router.generate(prompt, system_prompt, chaos=self.chaos_mode)
        candidate = reply.text.strip().strip("`") if reply.text else ""
        if candidate:
            try:
                evaluate_formula(
                    candidate,
                    Decimal("1000"),
                    base_rule.annual_rate,
                    Decimal("0.5"),
                )
                resolved = (candidate, reply.path)
            except (ValueError, ArithmeticError, SyntaxError):
                local_reply = (
                    self.router.generate(prompt, system_prompt, local_only=True)
                    if reply.path == "Cloud LLM"
                    else reply
                )
                local_candidate = local_reply.text.strip().strip("`") if local_reply.text else ""
                try:
                    if not local_candidate:
                        raise ValueError("local model did not return a formula")
                    evaluate_formula(
                        local_candidate,
                        Decimal("1000"),
                        base_rule.annual_rate,
                        Decimal("0.5"),
                    )
                    resolved = (local_candidate, local_reply.path)
                except (ValueError, ArithmeticError, SyntaxError):
                    resolved = (self._deterministic_formula(context), "Deterministic fallback")
        else:
            resolved = (self._deterministic_formula(context), "Deterministic fallback")
        self._formula_cache[cache_key] = resolved
        return resolved

    @staticmethod
    def _deterministic_formula(context: str) -> str:
        try:
            values = json.loads(context) if context else {}
            bonus_rate = Decimal(str(values.get("bonus_depreciation_rate", "0")))
        except (ValueError, TypeError, ArithmeticError):
            bonus_rate = Decimal(0)
        if bonus_rate.is_finite() and Decimal(0) < bonus_rate <= Decimal(1):
            return "cost * bonus_rate + (cost - cost * bonus_rate) * annual_rate"
        return "cost * annual_rate"

    def get_rule(self, region: str, useful_life_years: int) -> TaxRule:
        base_rule = self.base_provider.get_rule(region, useful_life_years)
        formula, path = self._resolve_formula(region, useful_life_years, "")
        self.last_path = path
        return TaxRule(
            name=base_rule.name + " + neuro-symbolic formula",
            source=base_rule.source + "; formula: " + formula,
            annual_rate=base_rule.annual_rate,
            expression=formula,
        )

    def formula_for_asset(self, asset: AssetInput, rule: TaxRule) -> Tuple[str, str]:
        context = json.dumps(dict(asset.contextual_overrides), sort_keys=True)
        if not context or context == "{}":
            return rule.expression or "cost * annual_rate", self.last_path
        formula, path = self._resolve_formula(asset.region, asset.useful_life_years, context)
        self.last_path = path
        return formula, path

    def fingerprint(self) -> str:
        base_fingerprint = getattr(self.base_provider, "fingerprint", None)
        base_value = base_fingerprint() if callable(base_fingerprint) else type(self.base_provider).__name__
        router_fingerprint = getattr(self.router, "fingerprint", None)
        router_value = router_fingerprint() if callable(router_fingerprint) else type(self.router).__name__
        return json.dumps(
            {
                "base": base_value,
                "context": self.rule_context,
                "router": router_value,
            },
            sort_keys=True,
        )

def calculate_depreciation(asset: AssetInput, provider: TaxRuleProvider) -> DepreciationResult:
    rule = provider.get_rule(asset.region, asset.useful_life_years)
    formula = rule.expression or "cost * annual_rate"
    rule_path = "deterministic"
    formula_resolver = getattr(provider, "formula_for_asset", None)
    if callable(formula_resolver):
        formula, rule_path = formula_resolver(asset, rule)
    try:
        bonus_rate = Decimal(dict(asset.contextual_overrides).get("bonus_depreciation_rate", "0"))
    except ArithmeticError as error:
        raise ValueError("bonus_depreciation_rate must be a decimal between 0 and 1") from error
    if not bonus_rate.is_finite() or not Decimal(0) <= bonus_rate <= Decimal(1):
        raise ValueError("bonus_depreciation_rate must be between 0 and 1")
    formula_failure = False
    if rule.expression:
        try:
            amount = evaluate_formula(formula, asset.cost, rule.annual_rate, bonus_rate)
        except (ArithmeticError, TypeError, ValueError):
            if not isinstance(provider, NeuroSymbolicRuleProvider):
                raise
            formula_failure = True
            formula = NeuroSymbolicRuleProvider._deterministic_formula(
                json.dumps(dict(asset.contextual_overrides), sort_keys=True)
            )
            amount = evaluate_formula(formula, asset.cost, rule.annual_rate, bonus_rate)
            rule_path = "Deterministic fallback"
    else:
        amount = asset.cost * rule.annual_rate
    amount = amount.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    if rule.expression:
        calculation = "{} with cost={}, annual_rate={}, bonus_rate={} = {}".format(
            formula, asset.cost, rule.annual_rate, bonus_rate, amount
        )
    else:
        calculation = "{} x {} = {}".format(asset.cost, rule.annual_rate, amount)
    return DepreciationResult(
        asset=asset,
        annual_depreciation=amount,
        rule_name=rule.name,
        rule_source=(
            rule.source
            if not rule.expression or rule.expression == formula
            else rule.source + "; asset formula: " + formula
        ) + ("; invalid generated formula fell back deterministically" if formula_failure else ""),
        calculation=calculation,
        formula=formula,
        rule_engine_path=rule_path,
    )
