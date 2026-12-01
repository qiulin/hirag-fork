"""Pytest configuration."""

import pytest
import shutil
from pathlib import Path


@pytest.fixture(autouse=True)
def cleanup_test_dirs():
    """Clean up test directories after each test."""
    yield
    # Clean up test directories
    test_dirs = [
        "/tmp/test_hirag",
        "/tmp/test_hirag_insert",
        "/tmp/test_hirag_query",
        "/tmp/test_hirag_naive",
        "/tmp/test_hirag_modes",
    ]
    for test_dir in test_dirs:
        path = Path(test_dir)
        if path.exists():
            shutil.rmtree(path)
