"""Settings: CLI flags override config.yaml, which overrides these defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a typo in config.yaml should fail, not be ignored


class EngineConfig(_Section):
    name: str = "mineru"
    backend: Literal["flash", "basic", "standard", "advanced"] = "standard"  # MinerU 4 tiers
    device: Literal["auto", "cuda", "cpu", "mps"] = "auto"
    timeout_seconds: int = 3600


class FiguresConfig(_Section):
    dpi: int = 300
    padding_pt: float = 4
    min_area_pt2: float = 2500
    repeat_hash_pages: int = 3
    split_panels: bool = True
    export_svg: bool = False


class EquationsConfig(_Section):
    crop_display: bool = True
    check_latex: bool = True


class PagesConfig(_Section):
    save_images: bool = True
    dpi: int = 200


class WatchConfig(_Section):
    stable_seconds: float = 3


class AnalysisConfig(_Section):
    enabled: bool = False
    model: str = "claude-sonnet-5-5"


class Settings(_Section):
    output_dir: Path | None = None
    recursive: bool = False
    engine: EngineConfig = EngineConfig()
    figures: FiguresConfig = FiguresConfig()
    equations: EquationsConfig = EquationsConfig()
    pages: PagesConfig = PagesConfig()
    watch: WatchConfig = WatchConfig()
    analysis: AnalysisConfig = AnalysisConfig()
    debug: bool = False


class ConfigError(Exception):
    pass


def find_config(explicit: Path | None) -> Path | None:
    """--config, then ./config.yaml, then None (built-in defaults)."""
    if explicit is not None:
        path = explicit.expanduser()
        if not path.is_file():
            raise ConfigError(f"Config file not found: {path}")
        return path
    cwd_config = Path.cwd() / "config.yaml"
    return cwd_config if cwd_config.is_file() else None


def load_settings(
    config_file: Path | None = None,
    *,
    output_dir: Path | None = None,
    recursive: bool | None = None,
    debug: bool | None = None,
    analyze: bool | None = None,
) -> Settings:
    """Load settings. A CLI override of None means the flag was not given."""
    data: dict[str, Any] = {}
    path = find_config(config_file)
    if path is not None:
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigError(f"Invalid YAML in {path}: {exc}") from exc
    try:
        settings = Settings.model_validate(data)
    except ValueError as exc:
        raise ConfigError(f"Invalid config in {path}: {exc}") from exc

    if output_dir is not None:
        settings.output_dir = output_dir
    if recursive is not None:
        settings.recursive = recursive
    if debug is not None:
        settings.debug = debug
    if analyze is not None:
        settings.analysis.enabled = analyze
    return settings
