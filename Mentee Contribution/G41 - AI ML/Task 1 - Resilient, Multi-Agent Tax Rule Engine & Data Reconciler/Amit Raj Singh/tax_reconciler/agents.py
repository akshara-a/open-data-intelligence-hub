import json
import os
import time
from typing import Dict, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import AssetInput, DepreciationResult
from .rules import TaxRuleProvider, calculate_depreciation


class ReasoningAgent:
    def __init__(self, rule_provider: TaxRuleProvider) -> None:
        self.rule_provider = rule_provider

    def calculate(self, assets: List[AssetInput]) -> List[DepreciationResult]:
        return [calculate_depreciation(asset, self.rule_provider) for asset in assets]


class _Narrator:
    def explain(self, results: List[DepreciationResult]) -> str:
        raise NotImplementedError


class _OpenAICompatibleNarrator(_Narrator):
    def __init__(self, endpoint: str, model: str, api_key: Optional[str], timeout: float) -> None:
        self.endpoint = endpoint.rstrip("/") + "/chat/completions"
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def explain(self, results: List[DepreciationResult]) -> str:
        facts = [
            {
                "asset_id": result.asset.asset_id,
                "cost": str(result.asset.cost),
                "rule": result.rule_name,
                "rule_source": result.rule_source,
                "calculation": result.calculation,
                "annual_depreciation": str(result.annual_depreciation),
            }
            for result in results
        ]
        request_data: Dict[str, object] = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Explain these supplied calculations for an audit. Do not recalculate, "
                        "alter, or infer tax rules. State that the supplied amounts are authoritative."
                    ),
                },
                {"role": "user", "content": json.dumps(facts, sort_keys=True)},
            ],
            "temperature": 0,
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(
            self.endpoint,
            data=json.dumps(request_data).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["choices"][0]["message"]["content"]


class _OllamaNarrator(_Narrator):
    def __init__(self, endpoint: str, model: str, timeout: float) -> None:
        self.endpoint = endpoint.rstrip("/") + "/api/generate"
        self.model = model
        self.timeout = timeout

    def explain(self, results: List[DepreciationResult]) -> str:
        facts = [
            "{}: {}".format(result.asset.asset_id, result.calculation)
            for result in results
        ]
        body = {
            "model": self.model,
            "prompt": (
                "Explain the supplied calculations without changing them. The calculated amounts "
                "are authoritative. Data:\n" + "\n".join(facts)
            ),
            "stream": False,
        }
        request = Request(
            self.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=self.timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        return payload["response"]


def deterministic_audit(results: List[DepreciationResult]) -> str:
    lines = [
        "Deterministic audit explanation (no language model was used).",
        "Calculated amounts are authoritative; review the cited rule source before filing.",
    ]
    for result in results:
        lines.append(
            "{} ({}): {} for tax year {}. Rule: {}. Source: {}."
            .format(
                result.asset.asset_id,
                result.asset.description,
                result.calculation,
                result.asset.tax_year,
                result.rule_name,
                result.rule_source,
            )
        )
    return "\n".join(lines)


class HybridCircuitBreaker:
    def __init__(self, recovery_timeout: float = 30.0) -> None:
        self.recovery_timeout = recovery_timeout
        self.open_until = 0.0
        self.failure_count = 0

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self.open_until

    def record_failure(self) -> None:
        self.failure_count += 1
        self.open_until = time.monotonic() + self.recovery_timeout

    def record_success(self) -> None:
        self.failure_count = 0
        self.open_until = 0.0


class SupervisorAgent:
    """Resilient narration; all financial calculations remain deterministic."""

    def __init__(
        self,
        cloud: Optional[_Narrator] = None,
        local: Optional[_Narrator] = None,
    ) -> None:
        self.cloud = cloud
        self.local = local
        self.circuit_breaker = HybridCircuitBreaker()
        self.last_failures: List[str] = []

    @classmethod
    def from_environment(cls, timeout: float = 10.0) -> "SupervisorAgent":
        cloud = None
        endpoint = os.environ.get("TAX_CLOUD_BASE_URL")
        if endpoint:
            cloud = _OpenAICompatibleNarrator(
                endpoint,
                os.environ.get("TAX_CLOUD_MODEL", "gpt-4o-mini"),
                os.environ.get("TAX_CLOUD_API_KEY"),
                timeout,
            )
        local = None
        ollama_endpoint = os.environ.get("TAX_OLLAMA_BASE_URL", "http://localhost:11434")
        ollama_model = os.environ.get("TAX_OLLAMA_MODEL")
        if ollama_model:
            local = _OllamaNarrator(ollama_endpoint, ollama_model, timeout)
        return cls(cloud=cloud, local=local)

    def explain(
        self,
        results: List[DepreciationResult],
        chaos_mode: bool = False,
    ) -> Tuple[str, str]:
        failures = []
        audit = deterministic_audit(results)
        self.last_failures = failures
        if self.cloud and chaos_mode:
            failures.append("cloud request intentionally skipped by chaos mode")
            self.circuit_breaker.record_failure()
        elif self.cloud and self.circuit_breaker.is_open:
            failures.append("cloud circuit breaker is open")
        elif self.cloud:
            try:
                narration = self.cloud.explain(results)
                self.circuit_breaker.record_success()
                return (
                    audit + "\nSupplemental cloud narration (informational only):\n" + narration,
                    "cloud",
                )
            except (
                HTTPError,
                URLError,
                TimeoutError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as error:
                failures.append("cloud narration unavailable: {}".format(error))
                self.circuit_breaker.record_failure()
        if self.local:
            try:
                narration = self.local.explain(results)
                prefix = audit + "\nSupplemental local Ollama narration (informational only):\n"
                if failures:
                    prefix += " " + failures[0]
                    prefix += "\n"
                return prefix + narration, "ollama"
            except (
                HTTPError,
                URLError,
                TimeoutError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                IndexError,
            ) as error:
                failures.append("local narration unavailable: {}".format(error))
        if failures:
            audit += "\nFallback details: " + "; ".join(failures)
        self.last_failures = failures
        return audit, "deterministic"
