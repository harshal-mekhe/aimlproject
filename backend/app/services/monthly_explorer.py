"""Forecast issue, historical reference and family-specific read-only explorer API."""

from datetime import datetime
from functools import lru_cache
from typing import Literal
from zoneinfo import ZoneInfo

import pandas as pd
from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field, JsonValue

from ..schemas import CityRequest, problem
from .explorer_models import explain_month, load_explorer
from .explorer_patterns import historical_patterns
from .monthly_training import aggregate_daily
from .outlook_sources import recent_history

Family = Literal["regression", "classification", "ensemble", "clustering"]
FAMILIES = ("regression", "classification", "ensemble", "clustering")
ZONE = ZoneInfo("Asia/Kolkata")


class Selection(CityRequest):
    target_month: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")
    family: Family


class AnnualObservation(BaseModel):
    year: int
    rainfall_mm: float


class Reference(BaseModel):
    observations: list[AnnualObservation]
    median_mm: float
    mean_mm: float
    low_mm: float
    high_mm: float
    method: str


class FittedOutput(BaseModel):
    # Full original estimator diagnostics accompany the minimum typed API contract.
    model_config = ConfigDict(extra="allow")


class RidgeTerm(BaseModel):
    feature: str
    value: float
    coefficient: float
    contribution_mm: float


class RegressionOutput(FittedOutput):
    raw_mm: float
    rainfall_mm: float
    intercept_mm: float
    baseline_mm: float
    contributions: list[RidgeTerm]


class CategoryOutput(FittedOutput):
    label: str
    class_order: list[str]
    probabilities: dict[str, float]
    thresholds: dict[str, JsonValue]
    explanation: dict[str, JsonValue]


class TreeImportance(BaseModel):
    feature: str
    importance: float


class EnsembleOutput(FittedOutput):
    raw_mm: float
    rainfall_mm: float
    regression_mm: float
    tree_count: int
    tree_outputs_mm: list[float]
    feature_importance: list[TreeImportance]


class AnalogueOutput(FittedOutput):
    observed_days: int
    years: list[int]
    clusters: list[dict[str, JsonValue]]
    analogues: list[dict[str, JsonValue]]
    pca: list[dict[str, JsonValue]]
    pca_variance_ratio: list[float]


class EmptyOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Result(BaseModel):
    family: Family
    algorithm: str
    version: str
    city: str
    issue_month: str
    issued_at: str
    target_month: str
    lead: int
    prediction_type: Literal[
        "experimental_model", "historical_analogues", "historical_reference"
    ]
    units: str
    source: str
    reference: Reference
    output: RegressionOutput | CategoryOutput | EnsembleOutput | AnalogueOutput | EmptyOutput
    features: dict[str, float | int | str]
    warnings: list[str]
    evaluation_url: str | None = None


def now_local():
    return datetime.now(ZONE)


def month_options(issue):
    return [{"target_month": str(issue + h), "lead": h} for h in range(1, 13)]


class Explorer:
    def __init__(self, dataset, daily_models, outlook, model_dir, daily_report):
        self.dataset = dataset
        self.models = daily_models
        self.cluster_evaluation = {
            k: v
            for k, v in daily_report.get("clustering", {}).items()
            if k in ("metrics", "evaluation_set")
        }
        self.outlook = outlook
        self.monthly = outlook.monthly if outlook else aggregate_daily(dataset.df)
        self.bundle, self.report, self.load_error = None, {}, None
        try:
            self.bundle, self.report = load_explorer(model_dir, dataset.path)
        except (OSError, ValueError, KeyError) as exc:
            self.load_error = str(exc)

    def metadata(self, family):
        if family == "clustering":
            return {
                "algorithm": "K-Means",
                "available": "clustering" in self.models.pipelines,
                "features": self.models.features.get("clustering", []),
                "error": self.models.errors.get("clustering"),
            }
        info = self.report.get("families", {}).get(family, {})
        return {
            "algorithm": info.get("algorithm", family.title()),
            "features": info.get("features", []),
            "available": self.bundle is not None
            and self.outlook is not None
            and bool(info),
            "error": self.load_error
            if self.outlook
            else "Monthly outlook artifact unavailable.",
        }

    def catalog(self, now):
        issue = pd.Period(now.strftime("%Y-%m"), freq="M")
        return {
            "issue_month": str(issue),
            "months": month_options(issue),
            "locations": self.dataset.locations,
            "models": {f: self.metadata(f) for f in FAMILIES},
        }

    @lru_cache(maxsize=320)
    def reference(self, city, calendar_month):
        self.dataset.check_city(city)
        local = self.monthly.loc[
            (self.monthly.city == city)
            & (self.monthly.month.str[5:] == f"{calendar_month:02}"),
            ["month", "rainfall_mm"],
        ]
        if local.empty:
            raise problem(
                404,
                "reference_unavailable",
                "No complete historical month at this location.",
            )
        values = local.rainfall_mm
        return {
            "observations": [
                {"year": int(m[:4]), "rainfall_mm": float(v)}
                for m, v in local.itertuples(index=False)
            ],
            "mean_mm": float(values.mean()),
            "median_mm": float(values.median()),
            "low_mm": float(values.quantile(0.1)),
            "high_mm": float(values.quantile(0.9)),
            "method": "10th–90th percentiles of complete historical totals for this city and calendar month.",
        }

    def evidence(self, family, lead):
        if family == "clustering":
            raise problem(
                422,
                "historical_analysis",
                "Historical analogue groups have no forecast accuracy metric.",
            )
        info = self.report.get("families", {}).get(family)
        if not info:
            raise problem(
                503,
                "evidence_unavailable",
                self.load_error or "Monthly evaluation unavailable.",
            )
        return info["per_horizon"][str(lead)]

    @lru_cache(maxsize=80)
    def history(self, city, issue):
        totals = recent_history(self.dataset.df, city, issue)
        return pd.DataFrame(
            {
                "city": city,
                "month": totals.index.astype(str),
                "rainfall_mm": totals.to_numpy(),
            }
        )

    @lru_cache(maxsize=320)
    def inference(self, city, issue, lead):
        return explain_month(
            self.bundle,
            self.outlook.bundle,
            self.history(city, issue),
            city,
            issue,
            lead,
            include_details=True,
        )

    @lru_cache(maxsize=320)
    def patterns(self, city, calendar_month):
        self.dataset.check_city(city)
        result = historical_patterns(self.dataset, self.models, city, calendar_month)
        if not result["available"]:
            raise problem(
                503,
                "patterns_unavailable",
                result.get("reason") or "Historical K-Means unavailable.",
            )
        return {**result, "evaluation": self.cluster_evaluation}

    def result(self, selection, now):
        city, family = selection.city, selection.family
        self.dataset.check_city(city)
        issue = pd.Period(now.strftime("%Y-%m"), freq="M")
        target = pd.Period(selection.target_month, freq="M")
        lead = target.ordinal - issue.ordinal
        if not 1 <= lead <= 12:
            raise problem(
                422,
                "unsupported_horizon",
                f"Choose a target from {issue + 1} through {issue + 12}.",
            )
        meta = self.metadata(family)
        if not meta["available"]:
            raise problem(
                503,
                "model_unavailable",
                meta["error"] or "Selected fitted model is unavailable.",
            )
        ref = self.reference(city, target.month)
        common = dict(
            family=family,
            city=city,
            algorithm=meta["algorithm"],
            target_month=str(target),
            lead=lead,
            issue_month=str(issue),
            issued_at=now.isoformat(),
            reference=ref,
            source="Open-Meteo Historical Archive at the selected city coordinates.",
            version=self.report.get("version", "Monthly explorer"),
            warnings=[],
            features={},
        )
        if family == "clustering":
            profiles = self.patterns(city, target.month)
            return dict(
                common,
                prediction_type="historical_analogues",
                units="historical observations",
                version="Supplied fitted daily K-Means",
                output=profiles,
            )
        evidence = self.evidence(family, lead)
        common["evaluation_url"] = f"/api/explorer/backtests/{family}/{lead}"
        units = "rainfall category" if family == "classification" else "mm"
        try:
            if not evidence.get("validation") or not evidence.get("test"):
                raise ValueError("Insufficient backtesting evidence at this lead.")
            calculated = self.inference(city, str(issue), lead)
        except (ValueError, RuntimeError, OSError) as exc:
            return dict(
                common,
                prediction_type="historical_reference",
                units="mm",
                output={},
                warnings=[f"Fitted result unavailable. {exc}"],
            )
        output = dict(calculated[family])
        if family == "ensemble":
            output["regression_mm"] = calculated["regression"]["rainfall_mm"]
        if family != "classification":
            output["difference_from_median_mm"] = (
                output["rainfall_mm"] - ref["median_mm"]
            )
        return dict(
            common,
            output=output,
            features=calculated["features"],
            units=units,
            prediction_type="experimental_model",
        )


router = APIRouter(prefix="/api/explorer", tags=["Monthly Rainfall Model Explorer"])


def service(request):
    instance = request.app.state.explorer
    if instance is None:
        raise problem(
            503,
            "dataset_unavailable",
            request.app.state.error or "Master dataset unavailable.",
        )
    return instance


@router.get("/catalog")
def catalog(request: Request):
    return service(request).catalog(now_local())


@router.post("/prediction", response_model=Result)
def result(request: Request, body: Selection):
    return service(request).result(body, now_local())


@router.get("/backtests/{family}/{lead}")
def evidence(request: Request, family: Family, lead: int):
    if not 1 <= lead <= 12:
        raise problem(
            422, "unsupported_horizon", "A forecast lead must be between 1 and 12."
        )
    return service(request).evidence(family, lead)


@router.get("/climatology", response_model=Reference)
def climatology(request: Request, city: str, month: int = Query(ge=1, le=12)):
    return service(request).reference(city, month)


@router.get("/profiles")
def profiles(request: Request, city: str, month: int = Query(ge=1, le=12)):
    return service(request).patterns(city, month)
