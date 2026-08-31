from __future__ import annotations

import os
import statistics
import time
from dataclasses import dataclass

from .. import __version__
from ..config import load_config
from ..continuity import ContinuityStore
from ..paths import FabricPaths
from ..reuse import ExactResponseCache
from ..storage import Database


@dataclass(frozen=True, slots=True)
class DashboardSnapshot:
    backend: str
    model: str
    cache_entries: int
    cache_hits: int
    recent_requests: int
    recent_cache_hits: int
    backend_calls_avoided: int
    median_ttft_ms: float | None
    median_total_ms: float | None
    active_project: str | None
    active_task: str | None
    recent_lines: tuple[str, ...]


def snapshot(paths: FabricPaths, *, scope_key: str = "user:local:default", limit: int = 20) -> DashboardSnapshot:
    paths.ensure()
    database = Database(paths.database)
    database.initialize()
    config = load_config(paths.config_file)
    stats = ExactResponseCache(database).stats()
    traces = database.list_traces(limit=limit)
    cache_hits = 0
    avoided = 0
    ttfts: list[float] = []
    totals: list[float] = []
    recent_lines: list[str] = []
    for record in traces:
        trace = record["trace"]
        labels = trace.get("labels", {})
        counters = trace.get("counters", {})
        if counters.get("cache_hit") == 1:
            cache_hits += 1
        avoided += int(counters.get("backend_calls_avoided", 0) or 0)
        if isinstance(counters.get("ttft_ms"), (int, float)):
            ttfts.append(float(counters["ttft_ms"]))
        if isinstance(counters.get("total_ms"), (int, float)):
            totals.append(float(counters["total_ms"]))
        recent_lines.append(
            f"{record['request_id'][:20]:20} {labels.get('reuse','?'):18} "
            f"ttft={_fmt(counters.get('ttft_ms')):>9} total={_fmt(counters.get('total_ms')):>9}"
        )
    continuity = ContinuityStore(database)
    project = continuity.active_project(scope_key=scope_key)
    task = continuity.active_task(scope_key=scope_key)
    return DashboardSnapshot(
        backend=config.backend_url or "not selected",
        model=config.backend_model or "auto",
        cache_entries=int(stats["entries"]),
        cache_hits=int(stats["hits"]),
        recent_requests=len(traces),
        recent_cache_hits=cache_hits,
        backend_calls_avoided=avoided,
        median_ttft_ms=statistics.median(ttfts) if ttfts else None,
        median_total_ms=statistics.median(totals) if totals else None,
        active_project=f"{project.record_id}  {project.title}" if project else None,
        active_task=f"{task.record_id}  {task.title}" if task else None,
        recent_lines=tuple(recent_lines),
    )


def render(value: DashboardSnapshot) -> str:
    hit_rate = (value.recent_cache_hits / value.recent_requests * 100.0) if value.recent_requests else 0.0
    lines = [
        f"Inference Fabric {__version__}",
        "=" * 72,
        f"Backend: {value.backend}",
        f"Model:   {value.model}",
        "",
        f"Recent requests:       {value.recent_requests}",
        f"Recent exact hits:     {value.recent_cache_hits} ({hit_rate:.1f}%)",
        f"Backend calls avoided: {value.backend_calls_avoided}",
        f"Median TTFT:           {_fmt(value.median_ttft_ms)}",
        f"Median total:          {_fmt(value.median_total_ms)}",
        f"Cache entries:         {value.cache_entries}",
        f"Lifetime cache hits:   {value.cache_hits}",
        "",
        f"Active project: {value.active_project or 'none'}",
        f"Active task:    {value.active_task or 'none'}",
        "",
        "Recent traces",
        "-" * 72,
    ]
    lines.extend(value.recent_lines or ("No traces yet.",))
    return "\n".join(lines)


def run(paths: FabricPaths, *, scope_key: str, interval: float = 1.0, once: bool = False) -> None:
    while True:
        text = render(snapshot(paths, scope_key=scope_key))
        if not once:
            print("\033[2J\033[H", end="")
        print(text, flush=True)
        if once:
            return
        time.sleep(interval)


def _fmt(value: object) -> str:
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{float(value):.1f}ms"
