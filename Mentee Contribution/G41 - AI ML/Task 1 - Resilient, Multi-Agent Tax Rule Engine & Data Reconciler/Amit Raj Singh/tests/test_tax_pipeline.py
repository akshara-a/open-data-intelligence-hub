from pathlib import Path

from tax_agents import (
    IngestionAgent,
    ReasoningAgent,
    SupervisorAgent,
    cloud_fallback_probe,
)


BASE_DIR = Path(__file__).resolve().parents[1]


def test_pipeline(tmp_path):
    supervisor = SupervisorAgent(
        IngestionAgent(BASE_DIR / "models" / "schema_mapper.joblib"),
        ReasoningAgent(BASE_DIR / "tax_rules.json"),
    )
    result = supervisor.run(
        BASE_DIR / "sample_input.csv",
        tmp_path / "audit.txt",
        tmp_path / "export.csv",
    )
    assert result["records"] == 2
    assert (tmp_path / "export.csv").exists()
    assert (tmp_path / "audit.txt").exists()


def test_cloud_probe_fallback():
    assert cloud_fallback_probe("") is False
