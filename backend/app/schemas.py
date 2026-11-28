from datetime import date
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field


class CityRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    city: str = Field(min_length=1, max_length=100)


class HistoricalRequest(CityRequest):
    observation_date: date


def problem(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail={"code": code, "message": message})
