"""Build an explicitly read-only historical replay for static hosting."""

import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.config import Settings
from backend.app.services.dataset_service import DatasetService, MASTER
from backend.app.services.model_service import ModelService


def write(path, value):
    path.write_text(
        json.dumps(value, allow_nan=False, separators=(",", ":")), encoding="utf-8"
    )


def export():
    settings = Settings.from_environment()
    dataset = DatasetService(settings.data_dir)
    models = ModelService(settings.model_dir, dataset)
    path = ROOT / "public" / "archive"
    path.mkdir(exist_ok=True)
    (path / "runs").mkdir(exist_ok=True)
    with gzip.open(path / "master.csv.gz", "wb", compresslevel=6) as out:
        out.write(dataset.path.read_bytes())
    write(path / "schema.json", dataset.schema)
    write(path / "summary.json", dataset.summary)
    write(path / "models.json", models.report(dataset))
    manifest = {
        "delivery": "archive",
        "dataset_available": True,
        "models": models.availability(),
        "model_errors": models.errors,
        "files": {},
        "source_sha256": hashlib.sha256(dataset.path.read_bytes()).hexdigest(),
    }
    for city, group in dataset.df.groupby("city", sort=True):
        rows = group.sort_values("date")
        results = {}
        for kind, pipeline in models.pipelines.items():
            x = models.frame(kind, rows)
            results[kind] = pipeline.predict(x)
            if kind == "classification" and hasattr(pipeline, "predict_proba"):
                results["probability"] = pipeline.predict_proba(x)[
                    :, list(pipeline.classes_).index(1)
                ]

        def val(kind, i):
            return float(results[kind][i]) if kind in results else None

        city_runs = {}
        for i, day in enumerate(rows.date):
            city_runs[day] = [
                val(k, i)
                for k in (
                    "regression",
                    "classification",
                    "probability",
                    "ensemble",
                    "clustering",
                )
            ]
        file = f"runs/{len(manifest['files'])}.json"
        write(path / file, city_runs)
        manifest["files"][city] = file
    write(path / "manifest.json", manifest)
    print(
        f"Exported actual fitted-model outputs for {len(dataset.df)} observations in {len(manifest['files'])} locations."
    )


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        export()
