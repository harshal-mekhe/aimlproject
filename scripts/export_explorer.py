"""Publish a dated replay of the FastAPI model explorer for the static website."""

import json
import os
import sys
import tempfile
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.main import create_app
from backend.app.services.monthly_explorer import FAMILIES


def export():
    destination = ROOT / "public/archive/explorer"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with (
        TestClient(create_app()) as client,
        tempfile.TemporaryDirectory(dir=destination.parent) as tmp,
    ):
        stage = Path(tmp)

        def save(path, data):
            path = stage / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
                ),
                encoding="utf-8",
            )
            return data

        def fetch(path):
            response = client.get(path)
            response.raise_for_status()
            return response.json()

        catalog = save("catalog.json", fetch("/api/explorer/catalog"))
        for family in FAMILIES[:-1]:
            for lead in range(1, 13):
                save(
                    f"backtests/{family}/{lead}.json",
                    fetch(f"/api/explorer/backtests/{family}/{lead}"),
                )

        def city_export(row):
            city = row["city"]
            kinds = set()
            for target in catalog["months"]:
                month = target["target_month"]
                results = {}
                for family in FAMILIES:
                    body = dict(city=city, target_month=month, family=family)
                    response = client.post("/api/explorer/prediction", json=body)
                    response.raise_for_status()
                    data = response.json()
                    results[family] = data
                    if (
                        data["issue_month"] != catalog["issue_month"]
                        or data["lead"] != target["lead"]
                    ):
                        raise ValueError(
                            "Issue changed during the export. Restart to capture one issue."
                        )
                    kinds.add(data["prediction_type"])
                save(f"cities/{city}/{month[5:]}.json", results)
            print(city, ", ".join(sorted(kinds)), flush=True)

        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(city_export, catalog["locations"]))
        for path in sorted(
            stage.rglob("*.json"), key=lambda path: path.name == "catalog.json"
        ):
            target = destination / path.relative_to(stage)
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, target)


if __name__ == "__main__":
    export()
