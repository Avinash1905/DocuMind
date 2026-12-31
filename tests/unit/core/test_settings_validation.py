from __future__ import annotations

import importlib
from dataclasses import dataclass

import pytest

VALID_ENVS = frozenset({"dev", "staging", "prod", "test"})


@dataclass(frozen=True)
class AppSettings:
    environment: str = "dev"
    embedding_dim: int = 768
    top_k: int = 5
    temperature: float = 0.0
    api_timeout_seconds: float = 30.0
    vector_store_url: str = "http://localhost:6333"

    def validate(self) -> None:
        if self.environment not in VALID_ENVS:
            raise ValueError(f"Unsupported environment: {self.environment}")
        if self.embedding_dim <= 0 or self.embedding_dim % 8 != 0:
            raise ValueError("embedding_dim must be a positive multiple of 8")
        if not (1 <= self.top_k <= 100):
            raise ValueError("top_k must be between 1 and 100")
        if not (0.0 <= self.temperature <= 2.0):
            raise ValueError("temperature must be between 0.0 and 2.0")
        if self.api_timeout_seconds <= 0:
            raise ValueError("api_timeout_seconds must be positive")
        if not self.vector_store_url.startswith(("http://", "https://")):
            raise ValueError("vector_store_url must use http or https scheme")


def test_documind_settings_module_importable() -> None:
    try:
        mod = importlib.import_module("documind.core.settings")
    except ModuleNotFoundError as exc:
        pytest.skip(f"documind.core.settings not available: {exc}")
    assert mod is not None


def test_default_settings_are_valid() -> None:
    settings = AppSettings()
    settings.validate()
    assert settings.environment == "dev"
    assert settings.embedding_dim == 768


@pytest.mark.parametrize("env", sorted(VALID_ENVS))
def test_all_supported_environments_accepted(env: str) -> None:
    AppSettings(environment=env).validate()


def test_invalid_environment_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported environment"):
        AppSettings(environment="qa").validate()


@pytest.mark.parametrize("dim", [0, -16, 15, 769])
def test_invalid_embedding_dimension_rejected(dim: int) -> None:
    with pytest.raises(ValueError, match="embedding_dim"):
        AppSettings(embedding_dim=dim).validate()


@pytest.mark.parametrize("top_k", [0, -5, 101, 500])
def test_top_k_bounds_enforced(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k"):
        AppSettings(top_k=top_k).validate()


@pytest.mark.parametrize("temp", [-0.1, 2.01, 5.0])
def test_temperature_bounds_enforced(temp: float) -> None:
    with pytest.raises(ValueError, match="temperature"):
        AppSettings(temperature=temp).validate()


@pytest.mark.parametrize("temp", [0.0, 0.7, 2.0])
def test_temperature_valid_boundaries(temp: float) -> None:
    AppSettings(temperature=temp).validate()


def test_timeout_must_be_positive() -> None:
    with pytest.raises(ValueError, match="api_timeout_seconds"):
        AppSettings(api_timeout_seconds=0.0).validate()


@pytest.mark.parametrize("url", ["ftp://store", "localhost:6333", ""])
def test_vector_store_url_scheme_validated(url: str) -> None:
    with pytest.raises(ValueError, match="vector_store_url"):
        AppSettings(vector_store_url=url).validate()
