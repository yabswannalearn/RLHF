from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple



AWARE_MAX = datetime.max.replace(tzinfo=timezone.utc)


def _parse_hhmm(hhmm: str) -> Tuple[int, int]:
    hh, mm = hhmm.strip().split(":")
    return int(hh), int(mm)


def _to_dt(today: date, hhmm: str) -> datetime:
    hh, mm = _parse_hhmm(hhmm)
    # This is a "local" naive datetime used only for schedule times.
    return datetime(today.year, today.month, today.day, hh, mm)


def build_plan_baseline(
    tasks: List[Dict[str, Any]],
    day_start: str,
    day_end: str,
) -> List[Dict[str, Any]]:
    """
    Very simple greedy plan:
    - deadlines first (earlier deadline gets picked earlier)
    - then higher priority
    - slight preference to keep same context (reduces switching)
    """
    today = date.today()
    now = _to_dt(today, day_start)

    remaining = tasks[:]
    schedule: List[Dict[str, Any]] = []

    last_context: Optional[str] = None

    while remaining:
        def sort_key(t: Dict[str, Any]):
            deadline = t["deadline_ts"]  # can be None (aware datetime from Postgres if set)
            has_deadline = 0 if deadline is not None else 1  # 0 comes first

            # IMPORTANT: use AWARE_MAX instead of datetime.max to match timezone-aware deadlines
            deadline_val = deadline if deadline is not None else AWARE_MAX

            # priority: higher first -> sort by negative priority
            priority_val = -int(t["priority"])

            # same context preferred
            context_penalty = 0 if (last_context and t["context"] == last_context) else 1

            return (has_deadline, deadline_val, context_penalty, priority_val)

        remaining.sort(key=sort_key)

        task = remaining.pop(0)

        start_ts = now
        end_ts = now + timedelta(minutes=int(task["duration_minutes"]))

        schedule.append(
            {
                "task_id": task["id"],
                "title": task["title"],
                "context": task["context"],
                "priority": task["priority"],
                "start": start_ts.isoformat(),
                "end": end_ts.isoformat(),
                "deadline_ts": task["deadline_ts"].isoformat() if task["deadline_ts"] else None,
            }
        )

        now = end_ts
        last_context = task["context"]

    return schedule


def build_plan_flowy(
    tasks: List[Dict[str, Any]],
    day_start: str,
    day_end: str,
) -> List[Dict[str, Any]]:
    """
    Variant plan (Plan B) that tries to reduce context switching more.
    Super simple: group by context first, then inside each group sort by deadline/priority.
    """
    today = date.today()
    now = _to_dt(today, day_start)

    # group by context
    contexts: Dict[str, List[Dict[str, Any]]] = {}
    for t in tasks:
        contexts.setdefault(t["context"], []).append(t)

    # order contexts by: soonest deadline in that context, then total priority
    def ctx_key(ctx: str):
        items = contexts[ctx]
        soonest = min(
            [it["deadline_ts"] for it in items if it["deadline_ts"] is not None],
            default=AWARE_MAX,  # IMPORTANT: timezone-aware fallback
        )
        total_priority = -sum(int(it["priority"]) for it in items)  # higher first
        return (soonest, total_priority)

    ordered_contexts = sorted(contexts.keys(), key=ctx_key)

    schedule: List[Dict[str, Any]] = []

    for ctx in ordered_contexts:
        items = contexts[ctx]

        # sort tasks inside context by deadline then priority
        def item_key(t: Dict[str, Any]):
            deadline = t["deadline_ts"] if t["deadline_ts"] is not None else AWARE_MAX
            return (deadline, -int(t["priority"]))

        items.sort(key=item_key)

        for task in items:
            start_ts = now
            end_ts = now + timedelta(minutes=int(task["duration_minutes"]))

            schedule.append(
                {
                    "task_id": task["id"],
                    "title": task["title"],
                    "context": task["context"],
                    "priority": task["priority"],
                    "start": start_ts.isoformat(),
                    "end": end_ts.isoformat(),
                    "deadline_ts": task["deadline_ts"].isoformat() if task["deadline_ts"] else None,
                }
            )
            now = end_ts

    return schedule

LOCAL_TZ = datetime.now().astimezone().tzinfo or timezone.utc


def compute_metrics(
    schedule: List[Dict[str, Any]],
    day_start: str,
    day_end: str,
) -> Dict[str, Any]:
    """
    KISS metrics for a schedule:
    - context switches
    - lateness vs deadline
    - overtime vs day_end
    - total_score (simple formula)
    """

    if not schedule:
        return {
            "task_count": 0,
            "context_switches": 0,
            "deadlines_missed": 0,
            "minutes_late_total": 0,
            "minutes_overtime": 0,
            "total_score": 0,
        }

    today = date.today()
    day_start_dt = _to_dt(today, day_start)
    day_end_dt = _to_dt(today, day_end)

    # context switches
    context_switches = 0
    for i in range(1, len(schedule)):
        if schedule[i]["context"] != schedule[i - 1]["context"]:
            context_switches += 1

    # lateness
    deadlines_missed = 0
    minutes_late_total = 0

    for b in schedule:
        if not b.get("deadline_ts"):
            continue

        end_dt = datetime.fromisoformat(b["end"])  # naive local schedule time
        end_local = end_dt.replace(tzinfo=LOCAL_TZ)

        deadline_dt = datetime.fromisoformat(b["deadline_ts"])  # from DB (usually tz-aware)
        if deadline_dt.tzinfo is None:
            deadline_local = deadline_dt.replace(tzinfo=LOCAL_TZ)
        else:
            deadline_local = deadline_dt.astimezone(LOCAL_TZ)

        if end_local > deadline_local:
            deadlines_missed += 1
            minutes_late_total += int((end_local - deadline_local).total_seconds() // 60)

    # overtime
    finish_dt = datetime.fromisoformat(schedule[-1]["end"])
    minutes_overtime = max(0, int((finish_dt - day_end_dt).total_seconds() // 60))

    # total score (simple)
    task_count = len(schedule)
    priority_sum = sum(int(b["priority"]) for b in schedule)

    total_score = (
        task_count * 10
        + priority_sum * 2
        - context_switches * 5
        - minutes_late_total * 1
        - minutes_overtime * 2
    )

    return {
        "task_count": task_count,
        "priority_sum": priority_sum,
        "context_switches": context_switches,
        "deadlines_missed": deadlines_missed,
        "minutes_late_total": minutes_late_total,
        "minutes_overtime": minutes_overtime,
        "total_score": total_score,
        "day_start": day_start_dt.isoformat(),
        "day_end": day_end_dt.isoformat(),
        "finish_time": finish_dt.isoformat(),
    }

