import argparse
import json
import os
from pathlib import Path

from tax_agents import (
    IngestionAgent,
    ReasoningAgent,
    SupervisorAgent,
    cloud_fallback_probe,
)


BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Resilient tax reconciliation pipeline")
    parser.add_argument("--input", default=str(BASE_DIR / "sample_input.csv"))
    parser.add_argument("--export", default=str(BASE_DIR / "output" / "tax_export.csv"))
    parser.add_argument("--audit", default=str(BASE_DIR / "output" / "audit.txt"))
    args = parser.parse_args()

    endpoint = os.getenv("CLOUD_LLM_ENDPOINT", "")
    cloud_available = cloud_fallback_probe(endpoint)
    supervisor = SupervisorAgent(
        IngestionAgent(BASE_DIR / "models" / "schema_mapper.joblib"),
        ReasoningAgent(BASE_DIR / "tax_rules.json"),
    )
    result = supervisor.run(
        Path(args.input),
        Path(args.audit),
        Path(args.export),
    )
    result["reasoning_mode"] = "cloud" if cloud_available else "local-deterministic"
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
