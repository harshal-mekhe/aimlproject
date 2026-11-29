"""AquaSense's local, read-only historical dataset and fitted-model API."""

from contextlib import asynccontextmanager
from datetime import date
from typing import Literal

import sklearn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .config import Settings
from .schemas import CityRequest, HistoricalRequest, problem
from .services.dataset_service import DatasetService, MASTER, records
from .services.model_service import ModelService
from .services.outlook_service import OutlookService
from .services.monthly_explorer import Explorer, router as explorer_router
from .services.prediction_service import observation, predict
from .services.weather_service import get_current


def create_app(settings=None):
    settings = settings or Settings.from_environment()

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        state.dataset, state.error = None, None
        try:
            state.dataset = DatasetService(settings.data_dir)
        except (OSError, ValueError, KeyError) as exc:
            state.error = str(exc)
        state.models = ModelService(settings.model_dir, state.dataset)
        state.report = (
            state.models.report(state.dataset) if state.dataset is not None else {}
        )
        state.outlook, state.outlook_error = None, None
        if state.dataset is not None:
            try:
                state.outlook = OutlookService(state.dataset, settings.model_dir)
            except (OSError, ValueError, KeyError) as exc:
                state.outlook_error = str(exc)
        state.explorer = (
            Explorer(
                state.dataset,
                state.models,
                state.outlook,
                settings.model_dir,
                state.report,
            )
            if state.dataset is not None
            else None
        )
        yield

    app = FastAPI(title="AquaSense AI", version="2.0", lifespan=lifespan)
    app.include_router(explorer_router)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[s.strip() for s in settings.origins],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    def data():
        if app.state.dataset is None:
            raise problem(
                503,
                "dataset_unavailable",
                app.state.error or "Master dataset unavailable.",
            )
        return app.state.dataset

    @app.get("/api/health")
    def health():
        available = app.state.models.availability()
        return {
            "status": "ok" if all(available.values()) else "partial",
            "dataset_available": app.state.dataset is not None,
            "dataset_error": app.state.error,
            "models": available,
            "model_errors": app.state.models.errors,
            "sklearn_version": sklearn.__version__,
            "delivery": "fastapi",
        }

    @app.get("/api/dataset/summary")
    def summary():
        return data().summary

    @app.get("/api/dataset/columns")
    def columns():
        return data().schema

    @app.get("/api/dataset/download")
    def download():
        return FileResponse(data().path, media_type="text/csv", filename=MASTER)

    @app.get("/api/locations")
    def locations():
        return data().locations

    @app.get("/api/dataset/preview")
    def preview(
        page: int = Query(1, ge=1),
        page_size: int = Query(25, ge=1, le=250),
        city: str | None = None,
        start: date | None = None,
        end: date | None = None,
        sort: str = "date",
        direction: Literal["asc", "desc"] = "asc",
        search: str = "",
    ):
        ds = data()
        if sort not in ds.df:
            raise problem(422, "invalid_input", "Unknown sort column.")
        if start and end and start > end:
            raise problem(422, "invalid_input", "Start must precede end.")
        rows = ds.df
        if city:
            ds.check_city(city)
            rows = rows[rows.city == city]
        if start:
            rows = rows[rows.date >= start.isoformat()]
        if end:
            rows = rows[rows.date <= end.isoformat()]
        if search:
            mask = (
                rows.astype(str)
                .apply(lambda col: col.str.contains(search, regex=False, case=False))
                .any(axis=1)
            )
            rows = rows[mask]
        rows = rows.sort_values(sort, ascending=direction == "asc", kind="stable")
        offset = (page - 1) * page_size
        return {
            "total": len(rows),
            "page": page,
            "page_size": page_size,
            "rows": records(rows.iloc[offset : offset + page_size]),
        }

    @app.get("/api/dataset/charts")
    def charts(city: str | None = None):
        return data().charts(city)

    @app.get("/api/models")
    def models():
        return app.state.report

    @app.get("/api/observations")
    def historical_observation(city: str, date: date):
        return observation(data().row(city, date))

    def current_row(city):
        ds = data()
        ds.check_city(city)
        try:
            return get_current(ds.df, city)
        except (ValueError, RuntimeError) as exc:
            raise problem(503, "missing_features", str(exc)) from exc

    @app.get("/api/observations/current")
    def current_observation(city: str):
        row = current_row(city)
        return {
            **observation(row, True),
            "rainfall_history": row.attrs.get("rainfall_history", []),
        }

    @app.post("/api/predict/historical")
    def historical(request: HistoricalRequest):
        ds = data()
        row = ds.row(request.city, request.observation_date)
        return predict(
            app.state.models, row, ds.outcome(request.city, request.observation_date)
        )

    @app.post("/api/predict/current")
    def current(request: CityRequest):
        return predict(app.state.models, current_row(request.city), current=True)

    def monthly_service():
        data()
        if app.state.outlook is None:
            raise problem(
                503,
                "model_unavailable",
                app.state.outlook_error or "Monthly outlook artifact unavailable.",
            )
        return app.state.outlook

    @app.get("/api/outlook/locations")
    def outlook_locations():
        return data().locations

    @app.get("/api/outlook/model-info")
    def outlook_model_info():
        return monthly_service().info

    @app.get("/api/outlook/backtest-results")
    def outlook_backtest():
        service = monthly_service()
        return {
            "leads": service.scores,
            "per_horizon": service.report["per_horizon"],
            "folds": service.report["folds"],
        }

    @app.post("/api/outlook/12-months")
    def outlook_year(request: CityRequest):
        return monthly_service().outlook(request.city)

    return app


app = create_app()
