"""Train the audience classifier and persist it.

    python -m netflix_analytics.train            # train if missing or stale
    python -m netflix_analytics.train --force    # always retrain

Run at build time on Render so the dashboard starts instantly instead of training
(5-fold CV included) on the first visitor's request.
"""

from __future__ import annotations

import argparse
import logging
import time

from netflix_analytics.config import DATA_PATH, MODEL_ARTIFACT
from netflix_analytics.data import load_catalog
from netflix_analytics.modeling import load_classifier, save_classifier, train_audience_classifier


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true", help="retrain even if a fresh model exists")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    if not args.force and load_classifier(MODEL_ARTIFACT, DATA_PATH) is not None:
        print(f"Model at {MODEL_ARTIFACT} is up to date; nothing to do (use --force to retrain).")
        return 0

    started = time.perf_counter()
    classifier = train_audience_classifier(load_catalog(DATA_PATH), data_path=DATA_PATH)
    path = save_classifier(classifier, MODEL_ARTIFACT)
    print(
        f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB) in {time.perf_counter() - started:.1f}s | "
        f"test accuracy {classifier.test_accuracy:.1%} vs baseline {classifier.baseline_accuracy:.1%} | "
        f"CV RF {classifier.cv.random_forest.mean():.1%} vs LR {classifier.cv.logistic_regression.mean():.1%}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
