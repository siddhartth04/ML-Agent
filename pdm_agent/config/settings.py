"""Global settings via pydantic-settings. Values override config.yaml."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

# Load .env file before pydantic-settings reads env vars
try:
    from dotenv import load_dotenv
    load_dotenv(override=False)
except ImportError:
    pass

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LiteLLMSettings(BaseSettings):
    model: str = "gpt-4o"
    provider: str = "openai"
    api_key_env: str = "OPENAI_API_KEY"
    api_base_env: str = ""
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
    litellm_api_key_env: str = "OPENAI_API_KEY"   # env var name holding the API key
    litellm_api_base_env: str = ""                 # env var name holding the API base URL
    litellm_temperature: float = 0.0
    litellm_max_tokens: int = 4096

    @property
    def litellm_api_key(self) -> Optional[str]:
        """Resolved API key (None if env var is unset or empty)."""
        if self.litellm_api_key_env:
            return os.environ.get(self.litellm_api_key_env) or None
        return None

    @property
    def litellm_api_base(self) -> Optional[str]:
        """Resolved API base URL (None if not configured)."""
        if self.litellm_api_base_env:
            return os.environ.get(self.litellm_api_base_env) or None
        return None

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
            for section, values in data.items():
                if isinstance(values, dict):
                    for k, v in values.items():
                        flat[f"{section}_{k}"] = v
                else:
                    flat[section] = values
            # Env vars (PDM_*) override yaml values — only use yaml as fallback
            kwargs = {k: v for k, v in flat.items() if k in cls.model_fields}
            env_prefix = "PDM_"
            for field_name in list(kwargs.keys()):
                env_name = f"{env_prefix}{field_name}".upper()
                if env_name in os.environ:
                    del kwargs[field_name]   # let pydantic-settings read from env
            return cls(**kwargs)
        return cls()


_settings: Optional[Settings] = None


def get_settings(reload: bool = False) -> Settings:
    global _settings
    if _settings is None or reload:
        _settings = Settings.from_yaml()
    return _settings
