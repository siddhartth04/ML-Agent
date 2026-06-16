"""Global settings via pydantic-settings. Values override config.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LiteLLMSettings(BaseSettings):
    model: str = "gpt-4o"
    provider: str = "openai"
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 4096


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="PDM_",
        env_nested_delimiter="__",
        case_sensitive=False,
    )

    config_path: Path = Path("config.yaml")
    db_url: str = ""

    litellm_model: str = "gpt-4o"
    litellm_provider: str = "openai"
    litellm_temperature: float = 0.0
    litellm_max_tokens: int = 4096

    abstain_confidence_threshold: float = 0.4
    default_window_seconds: int = 3600
    rolling_windows: List[int] = Field(default_factory=lambda: [60, 300, 900, 3600])

    min_failure_labels_for_classification: int = 5
    min_rtf_cycles_for_rul: int = 3

    graduation_threshold_anomaly_to_classification: int = 5
    graduation_threshold_classification_to_rul: int = 3

    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_telemetry_topic: str = "telemetry.normalized"
    kafka_outcomes_topic: str = "execution.outcomes"
    kafka_consumer_group: str = "pdm-agent"

    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    qdrant_url: str = "http://localhost:6333"
    rag_top_k: int = 5

    @classmethod
    def from_yaml(cls, path: Path = Path("config.yaml")) -> "Settings":
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            flat: dict = {}
            # flatten nested yaml into env-style keys
            for section, values in data.items():
                if isinstance(values, dict):
                    for k, v in values.items():
                        flat[f"{section}_{k}"] = v
                else:
                    flat[section] = values
            return cls(**{k: v for k, v in flat.items() if hasattr(cls.model_fields, k)})
        return cls()


_settings: Optional[Settings] = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings
