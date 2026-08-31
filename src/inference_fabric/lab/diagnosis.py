from __future__ import annotations

from pathlib import Path
from typing import Any

from .ab import load_ab_report


def find_latest_ab_report(benchmarks_dir: Path) -> Path | None:
    candidates = list(benchmarks_dir.glob("ab-*/report.json"))
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime_ns)


def diagnose_ab_report(report: dict[str, Any]) -> dict[str, Any]:
    direct = _dict(report.get("direct_summary"))
    fabric = _dict(report.get("fabric_summary"))
    comparison = _dict(report.get("comparison"))
    profile = str(report.get("profile") or "unknown")

    findings: list[dict[str, Any]] = []
    direct_failed = int(direct.get("failed") or 0)
    fabric_failed = int(fabric.get("failed") or 0)
    parity = _float(comparison.get("cross_arm_exact_answer_rate"))

    if direct_failed or fabric_failed:
        findings.append({
            "priority": 0,
            "kind": "correctness",
            "status": "blocker",
            "detail": f"benchmark failures: direct={direct_failed}, fabric={fabric_failed}",
            "action": "fix request/backend failures before optimizing speed",
        })
    if parity is not None and parity < 1.0:
        findings.append({
            "priority": 0,
            "kind": "correctness",
            "status": "blocker",
            "detail": f"cross-arm exact answer parity is {parity * 100.0:.1f}%",
            "action": "inspect mismatched responses before enabling broader reuse",
        })

    avoided = int(comparison.get("backend_calls_avoided_vs_baseline") or 0)
    hits = int(fabric.get("cache_hits") or 0)
    if avoided == 0:
        findings.append({
            "priority": 1,
            "kind": "reuse",
            "status": "bottleneck",
            "detail": "no backend calls were avoided",
            "action": "inspect request identity/scope and deterministic reuse eligibility",
        })
    else:
        findings.append({
            "priority": 3,
            "kind": "reuse",
            "status": "working",
            "detail": f"avoided {avoided} backend calls with {hits} cache hits",
            "action": "preserve exact reuse behavior while testing broader workloads",
        })

    cache_hit_continuity = _float(fabric.get("cache_hit_continuity_lookup_ms_median"))
    revision_ms = _float(fabric.get("fabric_continuity_revision_ms_median"))
    if cache_hit_continuity is not None:
        if cache_hit_continuity > 2.0:
            findings.append({
                "priority": 1,
                "kind": "cache_hit_prework",
                "status": "bottleneck",
                "detail": f"exact hits still spend about {cache_hit_continuity:.1f} ms on full continuity retrieval",
                "action": "use a cheap continuity revision for exact identity and defer full retrieval until a miss",
            })
        else:
            findings.append({
                "priority": 3,
                "kind": "cache_hit_prework",
                "status": "working",
                "detail": f"exact hits avoid full continuity retrieval ({cache_hit_continuity:.2f} ms median; revision lookup {revision_ms or 0.0:.2f} ms)",
                "action": "preserve the revision fast path while testing larger memory stores",
            })

    near_ms = _float(fabric.get("fabric_near_lookup_ms_median"))
    if near_ms is not None:
        if near_ms > 5.0:
            findings.append({
                "priority": 1,
                "kind": "near_lookup",
                "status": "bottleneck",
                "detail": f"lexical near-candidate lookup costs about {near_ms:.1f} ms median",
                "action": "verify feature-index-first retrieval before adding broader semantic search",
            })
        else:
            findings.append({
                "priority": 3,
                "kind": "near_lookup",
                "status": "working",
                "detail": f"lexical near-candidate lookup is {near_ms:.2f} ms median",
                "action": "preserve index-first retrieval while growing the reuse corpus",
            })

    direct_miss = _float(direct.get("backend_call_total_ms_median"))
    fabric_miss = _float(fabric.get("backend_call_total_ms_median"))
    if direct_miss and fabric_miss:
        overhead = fabric_miss - direct_miss
        fraction = overhead / direct_miss if direct_miss > 0 else 0.0
        if overhead > 10.0 and fraction > 0.05:
            findings.append({
                "priority": 2,
                "kind": "gateway_overhead",
                "status": "bottleneck",
                "detail": f"Fabric backend-call median adds about {overhead:.1f} ms ({fraction * 100.0:.1f}%)",
                "action": "profile pre-backend retrieval/context work before adding features",
            })

    if profile == "concurrent":
        unique_requests = int(fabric.get("unique_requests") or 0)
        backend_calls = int(fabric.get("backend_calls") or 0)
        coalesced = int(fabric.get("coalesced_hits") or 0)
        if unique_requests and backend_calls > unique_requests:
            findings.append({
                "priority": 1,
                "kind": "concurrency",
                "status": "bottleneck",
                "detail": f"{backend_calls} backend calls served {unique_requests} unique simultaneous requests",
                "action": "collapse identical in-flight cache misses",
            })
        else:
            findings.append({
                "priority": 3,
                "kind": "concurrency",
                "status": "working",
                "detail": f"single-flight coalesced {coalesced} concurrent duplicate requests",
                "action": "increase burst clients/workers to find the next saturation point",
            })
    else:
        findings.append({
            "priority": 2,
            "kind": "concurrency",
            "status": "unmeasured",
            "detail": "this report does not test simultaneous duplicate cache misses",
            "action": "run `fabric bench ab --profile concurrent --users 8 --repeats 1 --workers 8`",
        })

    blockers = [item for item in findings if item["status"] == "blocker"]
    bottlenecks = [item for item in findings if item["status"] == "bottleneck"]
    if blockers:
        first = blockers[0]
    elif bottlenecks:
        first = sorted(bottlenecks, key=lambda item: item["priority"])[0]
    else:
        first = next((item for item in findings if item["status"] == "unmeasured"), findings[0] if findings else None)

    return {
        "profile": profile,
        "first_issue": first,
        "findings": findings,
    }


def diagnose_ab_file(path: Path) -> dict[str, Any]:
    return diagnose_ab_report(load_ab_report(path))


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None
