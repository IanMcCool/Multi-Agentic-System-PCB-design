"""Shared pytest fixtures for codeagents tests."""

from __future__ import annotations

import pytest

from codeagents.config import Config


@pytest.fixture
def config() -> Config:
    return Config()
