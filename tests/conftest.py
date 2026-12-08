"""Shared fixtures. Models are written to a temp dir so tests never touch ./artifacts."""

import os
import tempfile

os.environ.setdefault("NETFLIX_ARTIFACT_DIR", tempfile.mkdtemp(prefix="netflix-artifacts-"))

import pytest  # noqa: E402

from netflix_analytics.data import load_catalog  # noqa: E402
from netflix_analytics.modeling import train_audience_classifier  # noqa: E402


@pytest.fixture(scope="session")
def catalog():
    return load_catalog()


@pytest.fixture(scope="session")
def classifier(catalog):
    # Fewer trees / folds than production: enough to exercise every code path in ~2s.
    return train_audience_classifier(catalog, n_estimators=40, cv_folds=3)
