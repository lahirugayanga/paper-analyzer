from pathlib import Path

import pytest

from paper_analyzer.config import ConfigError, Settings, load_settings


def test_defaults_without_any_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    settings = load_settings()
    assert settings.figures.dpi == 300
    assert settings.analysis.enabled is False
    assert settings.output_dir is None


def test_cwd_config_is_used(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("figures:\n  dpi: 150\n")
    assert load_settings().figures.dpi == 150


def test_cli_flags_override_config(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("recursive: true\ndebug: true\nanalysis:\n  enabled: false\n")
    settings = load_settings(config, recursive=False, analyze=True, output_dir=Path("/out"))
    assert settings.recursive is False
    assert settings.debug is True  # not overridden: the flag was not given
    assert settings.analysis.enabled is True
    assert settings.output_dir == Path("/out")


def test_missing_explicit_config_fails(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_settings(tmp_path / "nope.yaml")


def test_unknown_key_fails(tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text("figures:\n  dip: 300\n")
    with pytest.raises(ConfigError):
        load_settings(config)


def test_shipped_config_matches_defaults():
    shipped = Path(__file__).parent.parent / "config.yaml"
    assert load_settings(shipped) == Settings()
