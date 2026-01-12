from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


# -------- Tasks --------

class TaskCreate(BaseModel):
    title: str = Field(min_length=1)
    duration_minutes: int = Field(ge=1, le=1440)
    priority: int = Field(ge=1, le=5)
    context: str = Field(min_length=1)
    deadline_ts: Optional[datetime] = None


class TaskOut(BaseModel):
    id: int
    title: str
    duration_minutes: int
    priority: int
    context: str
    deadline_ts: Optional[datetime]


# -------- Plans --------

class PlanGenerateRequest(BaseModel):
    day_start: str = "09:00"  # HH:MM
    day_end: str = "17:00"    # HH:MM


class PlanOut(BaseModel):
    id: int
    kind: str
    schedule: List[Dict[str, Any]]
    created_at: datetime


class ComparePlansOut(BaseModel):
    plan_a: PlanOut
    plan_b: PlanOut


# -------- Preferences (RLHF later) --------

class PreferenceCreate(BaseModel):
    plan_a_id: int
    plan_b_id: int
    choice: Literal["A", "B"]

class PlanOut(BaseModel):
    id: int
    kind: str
    schedule: List[Dict[str, Any]]
    metrics: Dict[str, Any]
    created_at: datetime
