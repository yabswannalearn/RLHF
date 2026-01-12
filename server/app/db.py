from __future__ import annotations

import os
from typing import Generator

import psycopg
from psycopg.rows import dict_row

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
  id SERIAL PRIMARY KEY,
  title TEXT NOT NULL,
  duration_minutes INT NOT NULL,
  priority INT NOT NULL,
  context TEXT NOT NULL,
  deadline_ts TIMESTAMPTZ NULL
);

CREATE TABLE IF NOT EXISTS plans (
  id SERIAL PRIMARY KEY,
  kind TEXT NOT NULL,
  schedule JSONB NOT NULL,
  metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS preferences (
  id SERIAL PRIMARY KEY,
  plan_a_id INT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
  plan_b_id INT NOT NULL REFERENCES plans(id) ON DELETE CASCADE,
  choice TEXT NOT NULL CHECK (choice IN ('A','B')),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS reward_models (
  id SERIAL PRIMARY KEY,
  feature_names JSONB NOT NULL,
  weights JSONB NOT NULL,
  bias DOUBLE PRECISION NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

"""


def _normalise_db_url(url: str) -> str:
  return url.replace("postgresql+psycopg://", "postgresql://", 1)


def get_db_url() -> str:
  url = os.getenv("DATABASE_URL", "")
  if not url:
    raise RuntimeError("DATABASE_URL is not set")
  return _normalise_db_url(url)


def get_conn() -> Generator[psycopg.Connection, None, None]:
  conn = psycopg.connect(get_db_url(), autocommit=True, row_factory=dict_row)
  try:
    yield conn
  finally:
    conn.close()


def ensure_schema() -> None:
  with psycopg.connect(get_db_url(), autocommit=True) as conn:
    with conn.cursor() as cur:
      # create tables
      cur.execute(SCHEMA_SQL)

      # KISS: auto-add metrics column if your plans table already existed
      cur.execute("ALTER TABLE plans ADD COLUMN IF NOT EXISTS metrics JSONB NOT NULL DEFAULT '{}'::jsonb;")

      cur.execute("""
      CREATE TABLE IF NOT EXISTS reward_models (
        id SERIAL PRIMARY KEY,
        feature_names JSONB NOT NULL,
        weights JSONB NOT NULL,
        bias DOUBLE PRECISION NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now()
      );
      """)
