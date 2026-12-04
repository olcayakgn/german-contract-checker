from pathlib import Path

from contract_checker.config import PROJECT_ROOT, Settings


def test_defaults_point_inside_project(tmp_path: Path):
    s = Settings(data_dir=tmp_path / "data", _env_file=None)
    s.ensure_dirs()
    assert s.laws_raw_dir.is_dir()
    assert s.laws_processed_dir.is_dir()
    assert s.chroma_dir.is_dir()
    assert s.llm_temperature == 0.0
    assert (PROJECT_ROOT / "pyproject.toml").exists()


def test_env_override(monkeypatch):
    monkeypatch.setenv("OPENROUTER_MODEL", "some/model")
    monkeypatch.setenv("TOP_K", "3")
    s = Settings(_env_file=None)
    assert s.openrouter_model == "some/model"
    assert s.top_k == 3
