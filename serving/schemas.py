"""Pydantic request/response schemas for the churn API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class ChurnFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customerID: Optional[str] = Field(default=None, description="Opaque record id")
    gender: Optional[str] = None
    SeniorCitizen: Optional[int] = Field(default=None, ge=0, le=1)
    Partner: Optional[str] = None
    Dependents: Optional[str] = None
    tenure: Optional[float] = Field(default=None, ge=0)
    PhoneService: Optional[str] = None
    MultipleLines: Optional[str] = None
    InternetService: Optional[str] = None
    OnlineSecurity: Optional[str] = None
    OnlineBackup: Optional[str] = None
    DeviceProtection: Optional[str] = None
    TechSupport: Optional[str] = None
    StreamingTV: Optional[str] = None
    StreamingMovies: Optional[str] = None
    Contract: Optional[str] = None
    PaperlessBilling: Optional[str] = None
    PaymentMethod: Optional[str] = None
    MonthlyCharges: Optional[float] = Field(default=None, ge=0)
    TotalCharges: Optional[float] = Field(default=None, ge=0)


class PredictResponse(BaseModel):
    customerID: Optional[str]
    churn_probability: float = Field(ge=0, le=1)
    churn_prediction: int = Field(ge=0, le=1)
    decision_threshold: float
    model_used: Literal["lightgbm", "heuristic_fallback"]
    fallback_reason: Optional[str] = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    threshold: Optional[float] = None
