from __future__ import annotations

import os
import math
from typing import Any, Dict, List

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from psycopg import Connection
from psycopg.types.json import Jsonb
from dotenv import load_dotenv
from app.planner import build_plan_baseline, build_plan_flowy, compute_metrics
from psycopg.types.json import Jsonb
from app.reward_model import build_dataset, train_logreg



from app.db import ensure_schema, get_conn
from app.schemas import (
    TaskCreate, TaskOut,
    PlanGenerateRequest, PlanOut,
    ComparePlansOut,
    PreferenceCreate,
)
from app.planner import build_plan_baseline, build_plan_flowy

load_dotenv()

app = FastAPI(title="FastPlanner API", version="0.1")

cors_origins = [x.strip() for x in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup() -> None:
    ensure_schema()


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"ok": True}


# -----------------------------
# TASKS
# -----------------------------

@app.post("/tasks", response_model=TaskOut)
def create_task(payload: TaskCreate, conn: Connection = Depends(get_conn)) -> Dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO tasks (title, duration_minutes, priority, context, deadline_ts)
            VALUES (%s, %s, %s, %s, %s)
            RETURNING id, title, duration_minutes, priority, context, deadline_ts
            """,
            (payload.title, payload.duration_minutes, payload.priority, payload.context, payload.deadline_ts),
        )
        row = cur.fetchone()
    return row


@app.get("/tasks", response_model=List[TaskOut])
def list_tasks(conn: Connection = Depends(get_conn)) -> List[Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, title, duration_minutes, priority, context, deadline_ts
            FROM tasks
            ORDER BY id ASC
            """
        )
        rows = cur.fetchall()
    return rows


@app.delete("/tasks/{task_id}")
def delete_task(task_id: int, conn: Connection = Depends(get_conn)) -> Dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute("DELETE FROM tasks WHERE id = %s RETURNING id", (task_id,))
        deleted = cur.fetchone()
    if not deleted:
        raise HTTPException(status_code=404, detail="Task not found")
    return {"ok": True}


# -----------------------------
# PLANS
# -----------------------------

def _fetch_tasks(conn: Connection) -> List[Dict[str, Any]]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT id, title, duration_minutes, priority, context, deadline_ts
            FROM tasks
            ORDER BY id ASC
            """
        )
        return cur.fetchall()


def _insert_plan(conn: Connection, kind: str, schedule: List[Dict[str, Any]], metrics: Dict[str, Any]) -> Dict[str, Any]:
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO plans (kind, schedule, metrics)
            VALUES (%s, %s, %s)
            RETURNING id, kind, schedule, metrics, created_at
            """,
            (kind, Jsonb(schedule), Jsonb(metrics)),
        )
        return cur.fetchone()



@app.post("/plans/generate", response_model=PlanOut)
def generate_plan(payload: PlanGenerateRequest, conn: Connection = Depends(get_conn)) -> Dict[str, Any]:
    tasks = _fetch_tasks(conn)
    if not tasks:
        raise HTTPException(status_code=400, detail="No tasks found. Create tasks first.")

    schedule = build_plan_baseline(tasks, payload.day_start, payload.day_end)
    metrics = compute_metrics(schedule, payload.day_start, payload.day_end)

    plan = _insert_plan(conn, kind="baseline", schedule=schedule, metrics=metrics)
    return plan


@app.post("/plans/compare", response_model=ComparePlansOut)
def compare_plans(payload: PlanGenerateRequest, conn: Connection = Depends(get_conn)) -> Dict[str, Any]:
    tasks = _fetch_tasks(conn)
    if not tasks:
        raise HTTPException(status_code=400, detail="No tasks found. Create tasks first.")

    schedule_a = build_plan_baseline(tasks, payload.day_start, payload.day_end)
    schedule_b = build_plan_flowy(tasks, payload.day_start, payload.day_end)

    metrics_a = compute_metrics(schedule_a, payload.day_start, payload.day_end)
    metrics_b = compute_metrics(schedule_b, payload.day_start, payload.day_end)

    plan_a = _insert_plan(conn, kind="baseline", schedule=schedule_a, metrics=metrics_a)
    plan_b = _insert_plan(conn, kind="flowy", schedule=schedule_b, metrics=metrics_b)

    return {"plan_a": plan_a, "plan_b": plan_b}

@app.post("/plans/compare/recommend")
def compare_plans_recommend(payload: PlanGenerateRequest, conn: Connection = Depends(get_conn)):
    # 1) get tasks
    tasks = _fetch_tasks(conn)
    if not tasks:
        raise HTTPException(status_code=400, detail="No tasks found. Create tasks first.")

    # 2) build A and B
    schedule_a = build_plan_baseline(tasks, payload.day_start, payload.day_end)
    schedule_b = build_plan_flowy(tasks, payload.day_start, payload.day_end)

    metrics_a = compute_metrics(schedule_a, payload.day_start, payload.day_end)
    metrics_b = compute_metrics(schedule_b, payload.day_start, payload.day_end)

    plan_a = _insert_plan(conn, kind="baseline", schedule=schedule_a, metrics=metrics_a)
    plan_b = _insert_plan(conn, kind="flowy", schedule=schedule_b, metrics=metrics_b)

    # 3) load latest model (if none, return no recommendation)
    with conn.cursor() as cur:
        cur.execute("""
            SELECT id, feature_names, weights, bias
            FROM reward_models
            ORDER BY id DESC
            LIMIT 1
        """)
        model = cur.fetchone()

    if not model:
        return {"plan_a": plan_a, "plan_b": plan_b, "recommendation": None}

    # 4) compute probability user prefers B over A
    def num(x):
        try:
            return float(x)
        except Exception:
            return 0.0

    def utility(metrics: dict, feature_names: list, weights: list) -> float:
        u = 0.0
        for name, w in zip(feature_names, weights):
            u += float(w) * num(metrics.get(name, 0))
        return u

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    uA = utility(plan_a["metrics"], model["feature_names"], model["weights"])
    uB = utility(plan_b["metrics"], model["feature_names"], model["weights"])

    prob_B = sigmoid((uB - uA) + float(model["bias"]))
    recommended = "B" if prob_B >= 0.5 else "A"

    return {
        "plan_a": plan_a,
        "plan_b": plan_b,
        "recommendation": {
            "model_id": model["id"],
            "prob_B": prob_B,
            "recommended": recommended,
        },
    }


# -----------------------------
# PREFERENCES (RLHF later)
# -----------------------------

@app.post("/preferences")
def create_preference(payload: PreferenceCreate, conn: Connection = Depends(get_conn)) -> Dict[str, Any]:
    # KISS: just store the click (A or B).
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO preferences (plan_a_id, plan_b_id, choice)
            VALUES (%s, %s, %s)
            RETURNING id, plan_a_id, plan_b_id, choice, created_at
            """,
            (payload.plan_a_id, payload.plan_b_id, payload.choice),
        )
        row = cur.fetchone()
    return row

@app.get("/preferences")
def list_preferences(conn: Connection = Depends(get_conn)):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT id, plan_a_id, plan_b_id, choice, created_at
            FROM preferences
            ORDER BY id DESC
            LIMIT 50
        """)
        return cur.fetchall()
    
@app.get("/preferences/stats")
def preference_stats(conn: Connection = Depends(get_conn)):
    with conn.cursor() as cur:
        cur.execute("SELECT COUNT(*) AS n FROM preferences;")
        total = cur.fetchone()["n"]

        cur.execute("SELECT choice, COUNT(*) AS n FROM preferences GROUP BY choice ORDER BY choice;")
        by_choice_rows = cur.fetchall()
        by_choice = {r["choice"]: r["n"] for r in by_choice_rows}

        cur.execute("""
            SELECT id, plan_a_id, plan_b_id, choice, created_at
            FROM preferences
            ORDER BY id DESC
            LIMIT 10
        """)
        last_10 = cur.fetchall()

    return {
        "total": total,
        "by_choice": {"A": by_choice.get("A", 0), "B": by_choice.get("B", 0)},
        "last_10": last_10,
    }

@app.post("/rlhf/train")
def rlhf_train(conn: Connection = Depends(get_conn)):
    """
    Trains a simple reward model from preferences.
    Uses plan metrics only (KISS).
    """

    with conn.cursor() as cur:
        cur.execute("""
            SELECT
              p.choice,
              pa.metrics AS metrics_a,
              pb.metrics AS metrics_b
            FROM preferences p
            JOIN plans pa ON pa.id = p.plan_a_id
            JOIN plans pb ON pb.id = p.plan_b_id
            ORDER BY p.id ASC
        """)
        rows = cur.fetchall()

    X, y = build_dataset(rows)
    result = train_logreg(X, y)

    if not result.get("ok"):
        return result

    # store model
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO reward_models (feature_names, weights, bias)
            VALUES (%s, %s, %s)
            RETURNING id, created_at
            """,
            (Jsonb(result["feature_names"]), Jsonb(result["weights"]), result["bias"]),
        )
        saved = cur.fetchone()

    return {
        **result,
        "model_id": saved["id"],
        "created_at": saved["created_at"],
        "samples": int(len(y)),
    }

@app.get("/rlhf/model/latest")
def rlhf_model_latest(conn: Connection = Depends(get_conn)):
    with conn.cursor() as cur:
        cur.execute("""
            SELECT id, feature_names, weights, bias, created_at
            FROM reward_models
            ORDER BY id DESC
            LIMIT 1
        """)
        row = cur.fetchone()
    return row or {"ok": False, "error": "No model trained yet."}
