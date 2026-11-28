"""Export actual API responses for the private static dashboard."""

import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.app.main import create_app


def write(folder, name, data):
    relative = folder / name
    relative.parent.mkdir(parents=True, exist_ok=True)
    relative.write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8"
    )


def export():
    folder = ROOT / "public" / "archive" / "outlook"
    with TestClient(create_app()) as client:

        def get(path):
            answer = client.get("/api/outlook/" + path)
            answer.raise_for_status()
            return answer.json()

        cities = get("locations")
        for key, data in [
            ("locations", cities),
            ("model-info", get("model-info")),
            ("backtest-results", get("backtest-results")),
        ]:
            write(folder, key + ".json", data)

        def save_city(entry):
            city = entry["city"]
            response = client.post("/api/outlook/12-months", json={"city": city})
            response.raise_for_status()
            data = response.json()
            assert len(data["months"]) == 12 and data["location"] == city
            write(folder, Path("cities") / (city + ".json"), data)
            # Archive-only data for displaying a current seasonal reference if a publication ages.
            # Templates are recurring calendar-month statistics, never future-dated model runs.
            service = client.app.state.outlook
            history = (
                service.monthly[service.monthly.city == city]
                .set_index("month")
                .rainfall_mm
            )
            import pandas as pd

            ref = {}
            for m in range(1, 13):
                periods = []
                for start in history.index:
                    if int(start[5:]) != m:
                        continue
                    window = history.reindex(
                        pd.period_range(start, periods=12, freq="M").astype(str)
                    )
                    if window.notna().all():
                        periods.append(float(window.sum()))
                ref[str(m)] = {
                    "historical_periods": len(periods),
                    "historical_median_mm": float(pd.Series(periods).median())
                    if periods
                    else None,
                }
            write(folder, Path("references") / (city + ".json"), ref)
            return (city, len(data["external"]["months"]), data["months"][-1]["method"])

        for result in ThreadPoolExecutor(max_workers=3).map(save_city, cities):
            print(*result, flush=True)


if __name__ == "__main__":
    export()
