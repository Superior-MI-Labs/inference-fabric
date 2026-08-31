from __future__ import annotations

import argparse
import json
import mimetypes
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from . import __version__
from .backends import BackendProbeError, discover_backend, normalize_server_url, probe_backend
from .config import FabricConfig, load_config, save_config
from .continuity import ContinuityStore
from .context import ContextCompiler, ContinuityContextProvider
from .contracts import ContinuityRecord
from .doctor import run_checks
from .gateway import GatewayConfig, InferenceGateway
from .lab import compare as compare_benchmarks
from .lab import (
    BenchmarkInterrupted,
    generate_study_suite,
    diagnose_ab_file,
    find_latest_ab_report,
    qualify_backend,
    read_cases,
    read_results,
    replay_cases,
    run_ab_benchmark,
    run_live_benchmark,
    run_mixed_benchmark,
    summarize as summarize_benchmark,
    summarize_qualification,
    write_cases,
    write_qualification,
    write_results,
)
from .paths import get_paths
from .reuse import (
    ExactResponseCache,
    artifact_id_from_file,
    backend_config_hash,
    build_lexical_signature,
)
from .storage import Database
from .tui import run as run_dashboard


def cmd_doctor(_: argparse.Namespace) -> int:
    failed = False
    for check in run_checks():
        marker = "PASS" if check.ok else "FAIL"
        print(f"[{marker}] {check.name}: {check.detail}")
        failed = failed or not check.ok
    return 1 if failed else 0


def cmd_paths(_: argparse.Namespace) -> int:
    paths = get_paths()
    print(json.dumps({
        "config": str(paths.config_dir),
        "data": str(paths.data_dir),
        "cache": str(paths.cache_dir),
        "database": str(paths.database),
        "artifacts": str(paths.artifacts_dir),
        "traces": str(paths.traces_dir),
        "benchmarks": str(paths.benchmarks_dir),
    }, indent=2))
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    config = load_config(paths.config_file)
    receipt = db.latest_backend_receipt(config.backend_url) if config.backend_url else None

    print(f"Inference Fabric {__version__}")
    print(f"database: {paths.database}")
    print(f"schema: {db.schema_version()}")
    if not config.backend_url:
        print("backend: not selected; run `fabric connect --auto` or `fabric probe --save`")
        return 0
    print(f"backend: {config.backend_url}")
    print(f"model: {config.backend_model or 'auto'}")
    print(f"hint: {config.backend_hint or 'none'}")
    if receipt:
        print(f"last probe: {receipt['observed_at']}")
        print(f"family: {receipt['backend_family']}")
        print(f"variant: {receipt['backend_variant'] or 'unresolved'}")
    else:
        print("last probe: none")
    return 0


def cmd_probe(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    config = load_config(paths.config_file)

    ignore_config = bool(getattr(args, "ignore_config", False))
    endpoint = args.url or (None if ignore_config else config.backend_url)
    model = args.model or (None if ignore_config else config.backend_model)
    hint = args.backend_hint or (None if ignore_config else config.backend_hint)

    try:
        if endpoint is None:
            print("Searching common local inference endpoints...")
            discovered = discover_backend(
                model=model,
                backend_hint=hint,
                timeout=min(args.timeout, 0.8),
                qualify=args.qualify,
            )
            if discovered is None:
                print("No compatible local inference server found. Use --url http://HOST:PORT.")
                return 2
            endpoint, selection = discovered
        else:
            endpoint = normalize_server_url(endpoint)
            selection = probe_backend(
                endpoint,
                model=model,
                backend_hint=hint,
                timeout=args.timeout,
                qualify=args.qualify,
            )
        result = selection.result
    except (BackendProbeError, ValueError, OSError) as exc:
        print(f"Probe failed: {exc}")
        return 2

    profile = result.profile
    variant = profile.metadata.get("backend_variant")
    observed_at = datetime.now(timezone.utc).isoformat()
    receipt_id = f"backend:{uuid.uuid4().hex}"
    db.save_backend_receipt(
        receipt_id=receipt_id,
        endpoint=endpoint,
        model_id=profile.model_id,
        backend_family=profile.backend_family,
        backend_variant=variant if isinstance(variant, str) else None,
        profile=result.to_dict(),
        observed_at=observed_at,
    )

    if args.save:
        save_config(
            paths.config_file,
            FabricConfig(
                backend_url=endpoint,
                backend_model=profile.model_id or model,
                backend_hint=hint,
            ),
        )

    if args.json:
        print(json.dumps({"receipt_id": receipt_id, "observed_at": observed_at, **result.to_dict()}, indent=2))
        return 0

    print(f"[PASS] server: {endpoint}")
    print(f"       family: {profile.backend_family}")
    print(f"       variant: {variant or 'unresolved'}")
    print(f"       model: {profile.model_id or 'unresolved'}")
    print(f"       context: {profile.capabilities.get('context_length') or 'unknown'}")
    print(f"       vision: {_fmt_cap(profile.capabilities.get('vision'))}")
    print(f"       slots: {_fmt_cap(profile.capabilities.get('slots'))}")
    print(f"       metrics: {_fmt_cap(profile.capabilities.get('metrics'))}")
    print(f"       speculative: {_fmt_cap(profile.capabilities.get('speculative'))}")
    print("       native prompt cache: unknown (deferred to cache qualification)")
    if result.qualification.attempted:
        q = result.qualification
        marker = "PASS" if q.passed else "FAIL"
        print(f"[{marker}] chat qualification: {q.content or q.error or 'no content'}")
        print(f"       TTFT: {_fmt_ms(q.ttft_ms)}")
        print(f"       total: {_fmt_ms(q.total_ms)}")
        if q.prompt_ms is not None:
            print(f"       backend prompt: {_fmt_ms(q.prompt_ms)} ({q.prompt_tokens or 0} new, {q.cache_tokens or 0} cached tokens)")
        if q.predicted_ms is not None:
            print(f"       backend decode: {_fmt_ms(q.predicted_ms)} ({q.predicted_tokens or 0} tokens)")
    else:
        print("       chat qualification: not run (add --qualify)")
    print(f"       receipt: {receipt_id}")
    if args.save:
        print(f"       selected: yes ({paths.config_file})")
    return 0 if not result.qualification.attempted or result.qualification.passed else 3



def cmd_connect(args: argparse.Namespace) -> int:
    """Easy human-facing backend setup using the same evidence-driven probe path."""
    url = None if args.auto else args.url
    if args.url and args.auto:
        print("Choose either a URL or --auto, not both.")
        return 2
    return cmd_probe(argparse.Namespace(
        url=url,
        model=args.model,
        backend_hint=args.backend_hint,
        timeout=args.timeout,
        qualify=not args.no_qualify,
        save=True,
        json=False,
        ignore_config=True,
    ))


def cmd_qualify(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    config = load_config(paths.config_file)
    endpoint = args.url or config.backend_url
    if endpoint is None:
        print("No backend selected. Run `fabric probe --save` or pass --url.")
        return 2
    endpoint = normalize_server_url(endpoint)
    model = args.model or config.backend_model
    hint = args.backend_hint or config.backend_hint
    try:
        report = qualify_backend(
            endpoint,
            model=model,
            backend_hint=hint,
            timeout=args.timeout,
        )
    except (BackendProbeError, ValueError) as exc:
        print(f"Qualification failed: {exc}")
        return 2

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else paths.benchmarks_dir / f"qualification-{timestamp}.json"
    )
    write_qualification(output, report)
    summary = summarize_qualification(report)

    # Qualification is live evidence. Persist a new receipt so backend inspection
    # reflects what this exact process demonstrated rather than the fork name.
    db = Database(paths.database)
    db.initialize()
    qualified_profile = json.loads(json.dumps(report.profile))
    profile_payload = qualified_profile.get("profile")
    if isinstance(profile_payload, dict):
        capabilities = profile_payload.get("capabilities")
        if isinstance(capabilities, dict):
            capabilities["native_prompt_cache"] = report.native_prefix_reuse_observed
        evidence = profile_payload.get("evidence")
        if isinstance(evidence, dict):
            evidence["native_prompt_cache"] = {
                "kind": "qualification_test",
                "source": "repeated /v1/chat/completions",
                "confidence": 1.0 if report.native_prefix_reuse_observed is not None else 0.0,
                "detail": (
                    "observed" if report.native_prefix_reuse_observed is True
                    else "not observed" if report.native_prefix_reuse_observed is False
                    else "timing counters unavailable"
                ),
            }
    qualified_profile["live_qualification_report"] = report.to_dict()
    db.save_backend_receipt(
        receipt_id=f"backend:{uuid.uuid4().hex}",
        endpoint=endpoint,
        model_id=report.model_id,
        backend_family=report.backend_family,
        backend_variant=report.backend_variant,
        profile=qualified_profile,
        observed_at=report.observed_at,
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if summary["baseline_passed"] == summary["baseline_samples"] else 3

    print(f"backend: {report.backend_family}")
    print(f"variant: {report.backend_variant or 'unresolved'}")
    print(f"model: {report.model_id or 'unresolved'}")
    print(f"endpoint: {report.endpoint}")
    print(f"warmup: {'PASS' if report.warmup.passed else 'FAIL'}  TTFT={_fmt_ms(report.warmup.ttft_ms)}  total={_fmt_ms(report.warmup.total_ms)}")
    prefix = report.native_prefix_reuse_observed
    prefix_label = "observed" if prefix is True else "not observed" if prefix is False else "unknown"
    print(f"native prefix reuse: {prefix_label}")
    print(f"  first:  prompt={report.prefix_first.prompt_tokens or 0} cache={report.prefix_first.cache_tokens or 0} prompt_ms={_fmt_ms(report.prefix_first.prompt_ms)}")
    print(f"  second: prompt={report.prefix_second.prompt_tokens or 0} cache={report.prefix_second.cache_tokens or 0} prompt_ms={_fmt_ms(report.prefix_second.prompt_ms)}")
    print(f"baseline samples: {summary['baseline_passed']}/{summary['baseline_samples']}")
    print(f"median baseline TTFT: {_fmt_ms(_as_float(summary.get('median_ttft_ms')))}")
    print(f"median baseline total: {_fmt_ms(_as_float(summary.get('median_total_ms')))}")
    prompt_rate = _as_float(summary.get('median_prompt_tokens_per_second'))
    decode_rate = _as_float(summary.get('median_decode_tokens_per_second'))
    print(f"median backend prefill: {prompt_rate:.1f} tok/s" if prompt_rate is not None else "median backend prefill: unavailable")
    print(f"median backend decode: {decode_rate:.1f} tok/s" if decode_rate is not None else "median backend decode: unavailable")
    print(f"report: {output}")
    return 0 if summary["baseline_passed"] == summary["baseline_samples"] else 3

def cmd_backend_inspect(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    config = load_config(paths.config_file)
    endpoint = args.url or config.backend_url
    receipt = db.latest_backend_receipt(endpoint)
    if receipt is None:
        print("No backend qualification receipt found. Run `fabric probe --save --qualify`.")
        return 1
    if args.json:
        print(json.dumps(receipt, indent=2))
        return 0
    profile = receipt["profile"]["profile"]
    capabilities = profile.get("capabilities", {})
    print(f"endpoint: {receipt['endpoint']}")
    print(f"family: {receipt['backend_family']}")
    print(f"variant: {receipt['backend_variant'] or 'unresolved'}")
    print(f"model: {receipt['model_id'] or 'unresolved'}")
    print(f"observed: {receipt['observed_at']}")
    for key in sorted(capabilities):
        print(f"{key}: {capabilities[key]}")
    return 0


def cmd_backend_set(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    current = load_config(paths.config_file)
    endpoint = normalize_server_url(args.url)
    save_config(
        paths.config_file,
        FabricConfig(
            backend_url=endpoint,
            backend_model=args.model if args.model is not None else current.backend_model,
            backend_hint=args.backend_hint if args.backend_hint is not None else current.backend_hint,
        ),
    )
    print(f"backend selected: {endpoint}")
    return 0



def cmd_serve(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    config = load_config(paths.config_file)
    endpoint = args.backend_url or config.backend_url
    if endpoint is None:
        print("No backend selected. Run `fabric probe --save --qualify` or pass --backend-url.")
        return 2

    gateway = InferenceGateway(
        GatewayConfig(
            backend_url=normalize_server_url(endpoint),
            host=args.host,
            port=args.port,
            timeout=args.timeout,
            exact_cache_enabled=not args.no_exact_cache,
            exact_cache_ttl_seconds=args.cache_ttl,
            exact_cache_max_response_bytes=int(args.cache_max_mb * 1024 * 1024),
            exact_cache_policy=args.exact_cache_policy,
            near_reuse_enabled=not args.no_near_reuse,
            near_reuse_threshold=args.near_threshold,
            near_reuse_limit=args.near_limit,
            context_compiler_enabled=not args.no_context_compiler,
            answer_basis_enabled=args.enable_answer_basis,
            answer_basis_threshold=args.answer_basis_threshold,
            answer_basis_max_tokens=args.answer_basis_max_tokens,
            answer_basis_limit=args.answer_basis_limit,
            continuity_context_enabled=not args.no_continuity,
            continuity_max_tokens=args.continuity_max_tokens,
            continuity_limit=args.continuity_limit,
            singleflight_enabled=not args.no_singleflight,
        ),
        paths,
    )
    server = gateway.make_server()
    host, port = server.server_address[:2]
    print(f"Inference Fabric {__version__}")
    print(f"gateway: http://{host}:{port}")
    print(f"backend: {gateway.backend_url}")
    print(f"mode: exact reuse {'disabled' if args.no_exact_cache else 'enabled'}")
    if not args.no_exact_cache:
        print(f"cache TTL: {args.cache_ttl}s")
        print(f"cache policy: {args.exact_cache_policy}")
    print(f"near reuse: {'disabled' if args.no_near_reuse else 'candidate-only'}")
    if not args.no_near_reuse:
        print(f"near threshold: {args.near_threshold:.2f}")
    print(f"context compiler: {'disabled' if args.no_context_compiler else 'enabled'}")
    print(f"answer basis: {'EXPERIMENTAL enabled' if args.enable_answer_basis else 'disabled (default)'}")
    if args.enable_answer_basis:
        print(f"answer basis threshold: {args.answer_basis_threshold:.2f}")
        print(f"answer basis budget: {args.answer_basis_max_tokens} estimated tokens")
    print(f"continuity: {'disabled' if args.no_continuity else 'enabled'}")
    if not args.no_continuity:
        print(f"continuity budget: {args.continuity_max_tokens} estimated tokens")
    print(f"single-flight: {'disabled' if args.no_singleflight else 'enabled'}")
    print("stop: Ctrl+C")
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def cmd_trace(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()

    if args.request_id:
        record = db.get_trace(args.request_id)
        if record is None:
            print(f"Trace not found: {args.request_id}")
            return 1
        if args.json:
            print(json.dumps(record, indent=2))
            return 0
        _print_trace(record)
        return 0

    records = db.list_traces(limit=args.limit)
    if args.json:
        print(json.dumps(records, indent=2))
        return 0
    if not records:
        print("No request traces recorded yet.")
        return 0
    for record in records:
        trace = record["trace"]
        labels = trace.get("labels", {})
        counters = trace.get("counters", {})
        print(
            f"{record['request_id']}  "
            f"{labels.get('method', '?')} {labels.get('path', '?')}  "
            f"status={labels.get('response_status', labels.get('backend_status', '?'))}  "
            f"ttft={_fmt_ms(_as_float(counters.get('ttft_ms')))}  "
            f"total={_fmt_ms(_as_float(counters.get('total_ms')))}"
        )
    return 0


def _print_trace(record: dict[str, object]) -> None:
    trace = record["trace"]
    assert isinstance(trace, dict)
    labels = trace.get("labels", {})
    counters = trace.get("counters", {})
    assert isinstance(labels, dict)
    assert isinstance(counters, dict)
    print(f"request: {record['request_id']}")
    print(f"created: {record['created_at']}")
    print(f"method: {labels.get('method', 'unknown')}")
    print(f"path: {labels.get('path', 'unknown')}")
    print(f"model: {labels.get('model', 'unresolved')}")
    print(f"stream: {labels.get('stream', 'unknown')}")
    print(f"backend status: {labels.get('backend_status', 'not called')}")
    print(f"reuse: {labels.get('reuse', 'unknown')}")
    print(f"reuse scope: {labels.get('reuse_scope', 'unknown')}")
    print(f"cache hit: {counters.get('cache_hit', 0)}")
    print(f"backend calls avoided: {counters.get('backend_calls_avoided', 0)}")
    print(f"near candidates: {counters.get('near_candidates', 0)}")
    if labels.get("near_candidate"):
        print(
            f"near best: {labels['near_candidate']} "
            f"score={labels.get('near_candidate_score', 'unknown')}"
        )
        if labels.get("near_context_match"):
            print(f"near context match: {labels['near_context_match']}")
    print(f"near lookup: {_fmt_ms(_as_float(counters.get('near_lookup_ms')))}")
    print(f"context: {labels.get('context', 'unknown')}")
    print(f"continuity scope: {labels.get('continuity_scope', 'unknown')}")
    if labels.get("continuity_project"):
        print(f"continuity project: {labels['continuity_project']}")
    if labels.get("continuity_task"):
        print(f"continuity task: {labels['continuity_task']}")
    print(f"continuity records: {counters.get('continuity_context_count', counters.get('continuity_records', 0))}")
    print(f"continuity tokens (est): {counters.get('continuity_context_tokens_est', 0)}")
    print(f"continuity lookup: {_fmt_ms(_as_float(counters.get('continuity_lookup_ms')))}")
    print(f"answer bases: {counters.get('answer_basis_count', 0)}")
    if labels.get("answer_basis_sources"):
        print(f"answer basis sources: {labels['answer_basis_sources']}")
    print(f"answer basis tokens (est): {counters.get('answer_basis_tokens_est', 0)}")
    print(f"context compile: {_fmt_ms(_as_float(counters.get('context_compile_ms')))}")
    print(f"TTFT: {_fmt_ms(_as_float(counters.get('ttft_ms')))}")
    print(f"backend TTFT: {_fmt_ms(_as_float(counters.get('backend_ttft_ms')))}")
    print(f"total: {_fmt_ms(_as_float(counters.get('total_ms')))}")
    print(f"gateway pre-backend: {_fmt_ms(_as_float(counters.get('gateway_pre_backend_ms')))}")
    print(f"backend path: {_fmt_ms(_as_float(counters.get('backend_path_ms')))}")
    print(f"request bytes: {counters.get('request_bytes', 0)}")
    print(f"backend request bytes: {counters.get('backend_request_bytes', counters.get('request_bytes', 0))}")
    print(f"response bytes: {counters.get('response_bytes', 0)}")
    if labels.get("error"):
        print(f"error: {labels['error']}")


def cmd_cache_stats(_: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    stats = ExactResponseCache(db).stats()
    print("Response reuse store")
    print(f"entries: {stats['entries']}")
    print(f"ready: {stats['ready']}")
    print(f"hits: {stats['hits']}")
    print(f"expired: {stats['expired']}")
    print(f"invalidated: {stats['invalidated']}")
    return 0


def cmd_cache_clear(_: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    count = ExactResponseCache(db).clear()
    print(f"invalidated {count} ready response entr{'y' if count == 1 else 'ies'}")
    return 0


def cmd_cache_search(args: argparse.Namespace) -> int:
    signature = build_lexical_signature(args.query)
    if signature is None:
        print("Query has no searchable text after normalization.")
        return 2

    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    config = load_config(paths.config_file)
    if config.backend_url is None:
        print("No backend selected. Run `fabric probe --save --qualify` first.")
        return 2

    model = args.model or config.backend_model
    if model is None:
        receipt = db.latest_backend_receipt(config.backend_url)
        if receipt is not None and isinstance(receipt.get("model_id"), str):
            model = receipt["model_id"]
    config_hash = backend_config_hash(backend_url=config.backend_url, model=model)
    matches = ExactResponseCache(db).find_near(
        signature=signature,
        scope_key=args.scope_key,
        config_hash=config_hash,
        threshold=args.threshold,
        limit=args.limit,
    )
    if args.json:
        print(json.dumps([
            {
                "computation_id": item.computation_id,
                "score": item.score,
                "created_at": item.created_at,
                "hits": item.hits,
                "metadata": item.metadata,
            }
            for item in matches
        ], indent=2))
        return 0
    if not matches:
        print("No near-request candidates found.")
        return 0
    for item in matches:
        print(
            f"{item.computation_id}  score={item.score:.3f}  "
            f"hits={item.hits}  created={item.created_at}"
        )
    return 0


def cmd_artifact_hash(args: argparse.Namespace) -> int:
    path = Path(args.path).expanduser().resolve()
    if not path.is_file():
        print(f"Artifact not found: {path}")
        return 2
    artifact_id, size = artifact_id_from_file(path)
    media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    artifact_type = _artifact_type_for_media(media_type)
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    db.save_artifact(
        artifact_id=artifact_id,
        artifact_type=artifact_type,
        media_type=media_type,
        scope_key=args.scope_key,
        size_bytes=size,
        metadata={"filename": path.name},
        created_at=datetime.now(timezone.utc).isoformat(),
    )
    print(f"artifact: {artifact_id}")
    print(f"type: {artifact_type}")
    print(f"media: {media_type}")
    print(f"bytes: {size}")
    print(f"scope: {args.scope_key}")
    return 0


def _memory_store() -> ContinuityStore:
    paths = get_paths()
    paths.ensure()
    db = Database(paths.database)
    db.initialize()
    return ContinuityStore(db)


def _record_id(kind: str, explicit: str | None) -> str:
    return explicit or f"{kind}:{uuid.uuid4().hex[:12]}"


def _project_arg(store: ContinuityStore, value: str | None, scope_key: str) -> str | None:
    if value is None or value == "none":
        return None
    if value == "current":
        current = store.active_project(scope_key=scope_key)
        if current is None:
            raise ValueError("no active project; use `fabric memory project use <id>`")
        return current.record_id
    return value


def cmd_memory_project_add(args: argparse.Namespace) -> int:
    store = _memory_store()
    record = store.put(
        ContinuityRecord(
            record_id=_record_id("project", args.id),
            kind="project",
            scope_key=args.scope_key,
            title=args.title,
            content=args.content or "",
            salience=args.salience,
        ),
        source="cli",
    )
    if args.use:
        store.set_active_project(scope_key=args.scope_key, project_id=record.record_id, source="cli")
    print(f"project: {record.record_id}")
    print(f"title: {record.title}")
    print(f"active: {'yes' if args.use else 'no'}")
    return 0


def cmd_memory_project_list(args: argparse.Namespace) -> int:
    store = _memory_store()
    records = store.list_records(scope_key=args.scope_key, kinds=("project",), limit=args.limit)
    active = store.active_project(scope_key=args.scope_key)
    if args.json:
        print(json.dumps([r.to_dict() for r in records], indent=2))
        return 0
    if not records:
        print("No projects recorded.")
        return 0
    for record in records:
        marker = "*" if active and active.record_id == record.record_id else " "
        print(f"{marker} {record.record_id}  {record.title}  [{record.status}]")
    return 0


def cmd_memory_project_use(args: argparse.Namespace) -> int:
    store = _memory_store()
    try:
        store.set_active_project(scope_key=args.scope_key, project_id=args.project_id, source="cli")
    except ValueError as exc:
        print(str(exc))
        return 2
    print(f"active project: {args.project_id}")
    return 0


def cmd_memory_current(args: argparse.Namespace) -> int:
    store = _memory_store()
    project = store.active_project(scope_key=args.scope_key)
    task = store.active_task(scope_key=args.scope_key)
    print(f"scope: {args.scope_key}")
    print(f"project: {project.record_id + '  ' + project.title if project else 'none'}")
    print(f"task: {task.record_id + '  ' + task.title if task else 'none'}")
    if project:
        checkpoint = store.checkpoint_for_project(project.record_id, scope_key=args.scope_key)
        print(f"checkpoint: {checkpoint.record_id + '  ' + checkpoint.title if checkpoint else 'none'}")
    return 0


def cmd_memory_task_add(args: argparse.Namespace) -> int:
    store = _memory_store()
    try:
        project_id = _project_arg(store, args.project, args.scope_key)
        if project_id is None:
            raise ValueError("task requires --project <id|current>")
        record = store.put(
            ContinuityRecord(
                record_id=_record_id("task", args.id),
                kind="task",
                scope_key=args.scope_key,
                title=args.title,
                content=args.content or "",
                project_id=project_id,
                status=args.status,
                salience=args.salience,
            ),
            source="cli",
        )
        if args.use:
            store.set_active_task(scope_key=args.scope_key, task_id=record.record_id, source="cli")
    except ValueError as exc:
        print(str(exc))
        return 2
    print(f"task: {record.record_id}")
    print(f"project: {record.project_id}")
    print(f"title: {record.title}")
    return 0


def cmd_memory_task_list(args: argparse.Namespace) -> int:
    store = _memory_store()
    try:
        project_id = _project_arg(store, args.project, args.scope_key)
    except ValueError as exc:
        print(str(exc))
        return 2
    records = store.list_records(
        scope_key=args.scope_key,
        kinds=("task",),
        project_id=project_id,
        status=args.status,
        limit=args.limit,
    )
    active = store.active_task(scope_key=args.scope_key)
    if not records:
        print("No tasks recorded.")
        return 0
    for record in records:
        marker = "*" if active and active.record_id == record.record_id else " "
        print(f"{marker} {record.record_id}  {record.title}  [{record.status}] project={record.project_id}")
    return 0


def _put_memory_kind(args: argparse.Namespace, kind: str) -> int:
    store = _memory_store()
    try:
        project_id = _project_arg(store, args.project, args.scope_key)
        task_id = None
        if getattr(args, "task", None) == "current":
            task = store.active_task(scope_key=args.scope_key)
            task_id = task.record_id if task is not None else None
        elif getattr(args, "task", None):
            task_id = args.task
        record = store.put(
            ContinuityRecord(
                record_id=_record_id(kind, args.id),
                kind=kind,
                scope_key=args.scope_key,
                title=args.title,
                content=args.content,
                project_id=project_id,
                task_id=task_id,
                salience=args.salience,
                metadata={"tags": args.tag} if args.tag else {},
            ),
            source="cli",
        )
    except ValueError as exc:
        print(str(exc))
        return 2
    print(f"{kind}: {record.record_id}")
    print(f"project: {record.project_id or 'none'}")
    print(f"title: {record.title}")
    return 0


def cmd_memory_remember(args: argparse.Namespace) -> int:
    return _put_memory_kind(args, "memory")


def cmd_memory_episode_add(args: argparse.Namespace) -> int:
    return _put_memory_kind(args, "episode")


def cmd_memory_checkpoint(args: argparse.Namespace) -> int:
    return _put_memory_kind(args, "checkpoint")


def cmd_memory_search(args: argparse.Namespace) -> int:
    store = _memory_store()
    try:
        project_id = _project_arg(store, args.project, args.scope_key)
        kinds = tuple(args.kind) if args.kind else None
        matches = store.search(
            args.query,
            scope_key=args.scope_key,
            kinds=kinds,
            project_id=project_id,
            threshold=args.threshold,
            limit=args.limit,
        )
    except ValueError as exc:
        print(str(exc))
        return 2
    if args.json:
        print(json.dumps([m.to_dict() for m in matches], indent=2))
        return 0
    if not matches:
        print("No continuity matches found.")
        return 0
    for match in matches:
        record = match.record
        print(
            f"{record.record_id}  kind={record.kind}  score={match.score:.3f}  "
            f"project={record.project_id or '-'}  {record.title}"
        )
    return 0


def _artifact_type_for_media(media_type: str) -> str:
    major = media_type.split("/", 1)[0]
    if major in {"image", "audio", "video"}:
        return major
    if media_type in {"application/pdf", "text/plain", "text/markdown"}:
        return "document"
    return "file"


def _as_float(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None

def _fmt_cap(value: object) -> str:
    if value is True:
        return "yes"
    if value is False:
        return "no"
    if value is None:
        return "unknown"
    return str(value)


def _fmt_ms(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.1f} ms"



def cmd_context_explain(args: argparse.Namespace) -> int:
    store = _memory_store()
    provider = ContinuityContextProvider(store, limit=args.limit)
    context = provider.retrieve(
        args.query,
        scope_key=args.scope_key,
        project_id=args.project,
        task_id=args.task,
    )
    body = json.dumps(
        {
            "model": "context-explain",
            "messages": [{"role": "user", "content": args.query}],
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    compiled = ContextCompiler(max_basis_tokens=1, max_continuity_tokens=args.max_tokens).compile(
        body,
        [],
        continuity=context,
    )
    if args.json:
        print(json.dumps({
            "scope_key": context.scope_key,
            "resolution": context.reason,
            "project": context.project.to_dict() if context.project else None,
            "task": context.task.to_dict() if context.task else None,
            "checkpoint": context.checkpoint.to_dict() if context.checkpoint else None,
            "records": [record.to_dict() for record in context.records],
            "compiled": {
                "augmented": compiled.augmented,
                "source_ids": compiled.continuity_ids,
                "estimated_tokens": compiled.estimated_continuity_tokens,
                "reason": compiled.reason,
            },
        }, indent=2))
        return 0
    print(f"scope: {context.scope_key}")
    print(f"resolution: {context.reason}")
    print(f"project: {context.project.record_id + '  ' + context.project.title if context.project else 'none'}")
    print(f"task: {context.task.record_id + '  ' + context.task.title if context.task else 'none'}")
    print(f"checkpoint: {context.checkpoint.record_id + '  ' + context.checkpoint.title if context.checkpoint else 'none'}")
    print(f"additional records: {len(context.records)}")
    for record in context.records:
        print(f"  {record.kind:10} {record.record_id}  {record.title}")
    print(f"compiled continuity tokens (est): {compiled.estimated_continuity_tokens}")
    return 0





def cmd_bench_mixed(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    config = load_config(paths.config_file)
    endpoint = args.url or config.backend_url
    if endpoint is None:
        print("No backend selected. Run `fabric connect --auto` or pass --url.")
        return 2
    model = args.model or config.backend_model
    if model is None:
        receipt = Database(paths.database).latest_backend_receipt(normalize_server_url(endpoint))
        if receipt is not None and isinstance(receipt.get("model_id"), str):
            model = receipt["model_id"]
    if model is None:
        print("No model id resolved. Pass --model or qualify the backend first.")
        return 2

    phase_state: dict[str, float] = {}

    def progress(arm: str, completed: int, total: int, _result) -> None:
        if args.json:
            return
        now = time.monotonic()
        started = phase_state.setdefault(arm, now)
        step = max(1, total // 20)
        if completed not in {1, total} and completed % step != 0:
            return
        elapsed = max(0.001, now - started)
        rate = completed / elapsed
        eta = (total - completed) / rate if rate > 0 else 0.0
        print(
            f"[{arm}] {completed}/{total} ({completed / total * 100.0:.1f}%) "
            f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )

    try:
        report = run_mixed_benchmark(
            backend_url=normalize_server_url(endpoint),
            paths=paths,
            model=model,
            mode=args.mode,
            backend_cache_mode=args.backend_cache,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            workers=args.workers,
            burst_workers=args.burst_workers,
            seed=args.seed,
            progress=progress,
        )
    except BenchmarkInterrupted as exc:
        print()
        print(f"Mixed benchmark interrupted during {exc.phase}: {exc.completed}/{exc.total} complete")
        print(f"partial results preserved: {exc.run_dir}")
        print(f"metadata: {exc.run_dir / 'interrupted.json'}")
        return 130
    except (ValueError, OSError) as exc:
        print(f"Mixed benchmark error: {exc}")
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    comparison = report.comparison
    observed = _as_float(comparison.get("backend_observed_fraction_saved"))
    print(f"run: {report.run_id}")
    print(f"mode: {report.mode}")
    print(f"model: {report.model or 'server default'}")
    print(f"backend cache mode: {report.backend_cache_mode}")
    print(f"requests/arm: {report.requests_per_arm}")
    print("traffic mix: " + ", ".join(f"{k}={v}" for k, v in report.mix.items()))
    print(f"designed safe reuse opportunities: {report.designed_reuse_opportunities}")
    print(f"direct backend calls: {comparison.get('baseline_backend_calls', 0)}")
    print(f"fabric backend calls: {comparison.get('accelerated_backend_calls', 0)}")
    print(f"backend calls avoided: {comparison.get('backend_calls_avoided_vs_baseline', 0)}")
    print(f"fabric cache hits: {report.fabric_summary.get('cache_hits', 0)}")
    print(f"fabric coalesced hits: {report.fabric_summary.get('coalesced_hits', 0)}")
    print(f"near-candidate requests: {report.fabric_summary.get('near_candidate_requests', 0)}")
    if observed is None:
        print("backend reported work saved: unavailable")
    else:
        print(
            f"backend reported work saved: {float(comparison.get('backend_observed_ms_saved') or 0.0):.1f} ms "
            f"({observed * 100.0:.1f}%)"
        )
    print(f"prompt tokens avoided: {comparison.get('backend_prompt_tokens_avoided', 0)}")
    print(f"decode tokens avoided: {comparison.get('backend_decode_tokens_avoided', 0)}")
    print(f"direct median total: {_fmt_ms(_as_float(report.direct_summary.get('total_ms_median')))}")
    print(f"fabric median total: {_fmt_ms(_as_float(report.fabric_summary.get('total_ms_median')))}")
    print("categories:")
    for name in ("novel", "exact", "paraphrase", "conversation", "continuity", "burst"):
        payload = report.categories.get(name) or {}
        direct = payload.get("direct") or {}
        fabric = payload.get("fabric") or {}
        comp = payload.get("comparison") or {}
        parity = _as_float(comp.get("cross_arm_exact_answer_rate"))
        extra = ""
        if name == "continuity":
            expect = _as_float(fabric.get("expectation_pass_rate"))
            extra = f" continuity={'n/a' if expect is None else f'{expect * 100.0:.1f}%'}"
        print(
            f"  {name:12} requests={direct.get('requests', 0):>4} "
            f"backend={comp.get('baseline_backend_calls', 0)}->{comp.get('accelerated_backend_calls', 0)} "
            f"hits={fabric.get('cache_hits', 0)} near={fabric.get('near_candidate_requests', 0)} "
            f"parity={'n/a' if parity is None else f'{parity * 100.0:.1f}%'}{extra}"
        )
    print(f"correctness gate: {'PASS' if report.correctness.get('passed') else 'FAIL'}")
    if report.correctness.get("failures"):
        print("correctness failures: " + ", ".join(report.correctness["failures"]))
    print(f"report JSON: {Path(report.run_dir) / 'report.json'}")
    print(f"report Markdown: {Path(report.run_dir) / 'report.md'}")
    return 0 if report.correctness.get("passed") else 3


def cmd_bench_live(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    config = load_config(paths.config_file)
    endpoint = args.url or config.backend_url
    if endpoint is None:
        print("No backend selected. Run `fabric probe --save --qualify` or pass --url.")
        return 2
    model = args.model or config.backend_model
    if model is None:
        receipt = Database(paths.database).latest_backend_receipt(normalize_server_url(endpoint))
        if receipt is not None and isinstance(receipt.get("model_id"), str):
            model = receipt["model_id"]
    try:
        report = run_live_benchmark(
            backend_url=normalize_server_url(endpoint),
            paths=paths,
            model=model,
            mode=args.mode,
            backend_cache_mode=args.backend_cache,
            timeout=args.timeout,
            qualify=not args.skip_qualify,
            backend_hint=args.backend_hint,
        )
    except (ValueError, OSError) as exc:
        print(f"Live benchmark error: {exc}")
        return 2
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0

    print(f"run: {report.run_id}")
    print(f"backend: {report.backend_url}")
    print(f"model: {report.model or 'server default'}")
    print(f"mode: {report.mode}")
    print(f"backend cache mode: {report.backend_cache_mode}")
    if report.qualification:
        q = report.qualification.get("summary") or {}
        print("qualification:")
        print(f"  baseline passed: {q.get('baseline_passed', 0)}/{q.get('baseline_samples', 0)}")
        print(f"  median TTFT: {_fmt_ms(_as_float(q.get('median_ttft_ms')))}")
        print(f"  median total: {_fmt_ms(_as_float(q.get('median_total_ms')))}")
        print(f"  native prefix reuse observed: {_fmt_cap(q.get('native_prefix_reuse_observed'))}")

    print("profiles:")
    for name in ("exact", "concurrent", "cold", "paraphrase"):
        payload = report.profiles.get(name)
        if not isinstance(payload, dict):
            continue
        direct = payload.get("direct_summary") or {}
        fabric = payload.get("fabric_summary") or {}
        comparison = payload.get("comparison") or {}
        line = (
            f"  {name:10} requests={direct.get('requests', 0)} "
            f"backend={comparison.get('baseline_backend_calls', 0)}->{comparison.get('accelerated_backend_calls', 0)} "
            f"avoided={comparison.get('backend_calls_avoided_vs_baseline', 0)}"
        )
        if name == "paraphrase":
            line += (
                f" near={fabric.get('near_candidate_requests', 0)}"
                f" basis={fabric.get('answer_basis_requests', 0)}"
            )
        else:
            parity = _as_float(comparison.get("cross_arm_exact_answer_rate"))
            line += f" parity={'n/a' if parity is None else f'{parity * 100.0:.1f}%'}"
        print(line)

    totals = report.totals
    print("totals:")
    print(f"  direct backend calls: {totals.get('direct_backend_calls', 0)}")
    print(f"  Fabric backend calls: {totals.get('fabric_backend_calls', 0)}")
    print(f"  backend calls avoided: {totals.get('backend_calls_avoided', 0)} ({float(totals.get('backend_call_fraction_saved') or 0.0) * 100.0:.1f}%)")
    print(f"  prompt tokens avoided: {totals.get('backend_prompt_tokens_avoided', 0)}")
    print(f"  decode tokens avoided: {totals.get('backend_decode_tokens_avoided', 0)}")
    observed = _as_float(totals.get("backend_observed_fraction_saved"))
    if observed is None:
        print("  backend reported work saved: unavailable")
    else:
        print(f"  backend reported work saved: {float(totals.get('backend_observed_ms_saved') or 0.0):.1f} ms ({observed * 100.0:.1f}%)")
    print(f"  safe profile correctness: {'PASS' if totals.get('safe_profiles_passed') else 'FAIL'}")
    print(f"  paraphrase answer-basis uses: {totals.get('paraphrase_answer_basis_requests', 0)}")
    print(f"report: {Path(report.run_dir) / 'report.json'}")
    return 0 if totals.get("safe_profiles_passed") else 3

def cmd_bench_ab(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    config = load_config(paths.config_file)
    endpoint = args.url or config.backend_url
    if endpoint is None:
        print("No backend selected. Run `fabric probe --save --qualify` or pass --url.")
        return 2
    model = args.model or config.backend_model
    if model is None:
        receipt = Database(paths.database).latest_backend_receipt(normalize_server_url(endpoint))
        if receipt is not None and isinstance(receipt.get("model_id"), str):
            model = receipt["model_id"]
    phase_state: dict[str, float] = {}

    def progress(phase: str, completed: int, total: int, _result) -> None:
        if args.json:
            return
        now = time.monotonic()
        started = phase_state.setdefault(phase, now)
        step = max(1, total // 20)
        if completed not in {1, total} and completed % step != 0:
            return
        elapsed = max(0.001, now - started)
        rate = completed / elapsed
        eta = (total - completed) / rate if rate > 0 else 0.0
        print(
            f"[{phase}] {completed}/{total} ({completed / total * 100.0:.1f}%) "
            f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
            flush=True,
        )

    try:
        report = run_ab_benchmark(
            backend_url=normalize_server_url(endpoint),
            paths=paths,
            model=model,
            users=args.users,
            repeats=args.repeats,
            workers=args.workers,
            timeout=args.timeout,
            max_tokens=args.max_tokens,
            profile=args.profile,
            question_limit=args.questions,
            cache_prompt={"default": None, "off": False, "on": True}[args.backend_cache],
            progress=progress,
        )
    except BenchmarkInterrupted as exc:
        print()
        print(f"Benchmark interrupted during {exc.phase}: {exc.completed}/{exc.total} complete")
        print(f"partial results preserved: {exc.run_dir}")
        print(f"metadata: {exc.run_dir / 'interrupted.json'}")
        return 130
    except ValueError as exc:
        print(f"Benchmark configuration error: {exc}")
        return 2
    result = report.comparison
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(f"run: {report.run_id}")
    print(f"profile: {report.profile}")
    print(f"model: {report.model or 'server default'}")
    print(f"requests/arm: {report.direct_summary['requests']}")
    print(f"direct backend calls: {result.get('baseline_backend_calls', 0)}")
    print(f"fabric backend calls: {result.get('accelerated_backend_calls', 0)}")
    print(f"backend calls avoided: {result.get('backend_calls_avoided_vs_baseline', 0)}")
    print(f"fabric cache hits: {result.get('accelerated_cache_hits', 0)} ({float(result.get('accelerated_cache_hit_rate') or 0.0) * 100.0:.1f}%)")
    print(f"fabric coalesced hits: {report.fabric_summary.get('coalesced_hits', 0)}")
    observed_fraction = _as_float(result.get("backend_observed_fraction_saved"))
    if observed_fraction is not None:
        print(f"backend reported work saved: {float(result.get('backend_observed_ms_saved') or 0.0):.1f} ms ({observed_fraction * 100.0:.1f}%)")
    else:
        print("backend reported work saved: unavailable (server did not expose usable timing counters)")
    print(f"backend prompt tokens avoided: {result.get('backend_prompt_tokens_avoided', 0)}")
    print(f"backend decode tokens avoided: {result.get('backend_decode_tokens_avoided', 0)}")
    print(f"direct median total: {_fmt_ms(_as_float(report.direct_summary.get('total_ms_median')))}")
    print(f"fabric median total: {_fmt_ms(_as_float(report.fabric_summary.get('total_ms_median')))}")
    print(f"fabric hit median: {_fmt_ms(_as_float(report.fabric_summary.get('cache_hit_total_ms_median')))}")
    print(f"fabric revision lookup median: {_fmt_ms(_as_float(report.fabric_summary.get('fabric_continuity_revision_ms_median')))}")
    print(f"fabric full continuity lookup median: {_fmt_ms(_as_float(report.fabric_summary.get('fabric_continuity_lookup_ms_median')))}")
    print(f"cache-hit continuity lookup median: {_fmt_ms(_as_float(report.fabric_summary.get('cache_hit_continuity_lookup_ms_median')))}")
    print(f"fabric cache lookup median: {_fmt_ms(_as_float(report.fabric_summary.get('fabric_cache_lookup_ms_median')))}")
    cross_rate = _as_float(result.get("cross_arm_exact_answer_rate"))
    consistency = _as_float(result.get("accelerated_internal_consistency_rate"))
    print(f"cross-arm exact answer parity: {'unavailable' if cross_rate is None else f'{cross_rate * 100.0:.1f}%'}")
    print(f"Fabric repeated-answer consistency: {'unavailable' if consistency is None else f'{consistency * 100.0:.1f}%'}")
    print(f"report: {Path(report.run_dir) / 'report.json'}")
    return 0 if report.direct_summary["failed"] == 0 and report.fabric_summary["failed"] == 0 else 3

def cmd_bench_diagnose(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    report_path = Path(args.report).expanduser().resolve() if args.report else find_latest_ab_report(paths.benchmarks_dir)
    if report_path is None or not report_path.exists():
        print("No A/B report found. Run `fabric bench ab` first or pass a report path.")
        return 2
    try:
        diagnosis = diagnose_ab_file(report_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Could not diagnose report: {exc}")
        return 2
    if args.json:
        print(json.dumps({"report": str(report_path), **diagnosis}, indent=2))
        return 0
    print(f"report: {report_path}")
    first = diagnosis.get("first_issue")
    if isinstance(first, dict):
        print(f"first issue: {first.get('kind')} [{first.get('status')}]")
        print(f"  {first.get('detail')}")
        print(f"  next: {first.get('action')}")
    print("findings:")
    for item in diagnosis.get("findings", []):
        if not isinstance(item, dict):
            continue
        print(f"  - {item.get('kind')}: {item.get('status')} - {item.get('detail')}")
    return 1 if isinstance(first, dict) and first.get("status") == "blocker" else 0


def cmd_bench_baseline(args: argparse.Namespace) -> int:
    paths = get_paths()
    paths.ensure()
    config = load_config(paths.config_file)
    endpoint = args.url or config.backend_url
    if endpoint is None:
        print("No backend selected. Run `fabric probe --save` or pass --url.")
        return 2
    cases = generate_study_suite(users=args.users, repeats=args.repeats)
    selected_model = args.model or config.backend_model
    if selected_model:
        cases = [
            type(case)(
                case_id=case.case_id,
                path=case.path,
                body={**case.body, "model": selected_model},
                headers=case.headers,
            )
            for case in cases
        ]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else paths.benchmarks_dir / f"baseline-{timestamp}.jsonl"
    )
    results = replay_cases(normalize_server_url(endpoint), cases, workers=args.workers, timeout=args.timeout)
    write_results(output, results)
    summary = summarize_benchmark(results)
    _print_benchmark_summary(summary)
    print(f"results: {output}")
    return 0 if summary["failed"] == 0 else 3

def cmd_bench_generate(args: argparse.Namespace) -> int:
    if args.suite != "study":
        print(f"Unknown suite: {args.suite}")
        return 2
    cases = generate_study_suite(users=args.users, repeats=args.repeats)
    output = Path(args.output).expanduser().resolve()
    write_cases(output, cases)
    print(f"suite: {args.suite}")
    print(f"cases: {len(cases)}")
    print(f"output: {output}")
    return 0


def cmd_bench_replay(args: argparse.Namespace) -> int:
    source = Path(args.input).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    cases = read_cases(source)
    results = replay_cases(args.url, cases, workers=args.workers, timeout=args.timeout)
    write_results(output, results)
    summary = summarize_benchmark(results)
    _print_benchmark_summary(summary)
    print(f"results: {output}")
    return 0 if summary["failed"] == 0 else 3


def cmd_bench_summary(args: argparse.Namespace) -> int:
    summary = summarize_benchmark(read_results(Path(args.input).expanduser().resolve()))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        _print_benchmark_summary(summary)
    return 0


def cmd_bench_compare(args: argparse.Namespace) -> int:
    baseline = summarize_benchmark(read_results(Path(args.baseline).expanduser().resolve()))
    accelerated = summarize_benchmark(read_results(Path(args.accelerated).expanduser().resolve()))
    result = compare_benchmarks(baseline, accelerated)
    if args.json:
        print(json.dumps(result, indent=2))
        return 0
    print(f"baseline total:    {result['baseline_total_ms']:.1f} ms")
    print(f"accelerated total: {result['accelerated_total_ms']:.1f} ms")
    print(f"request-wall time saved: {result['wall_request_ms_saved']:.1f} ms ({result['wall_compute_fraction_saved'] * 100.0:.1f}%)")
    print(f"accelerated cache hits: {result['accelerated_cache_hits']} ({result['accelerated_cache_hit_rate'] * 100.0:.1f}%)")
    print(f"backend calls avoided vs baseline: {result.get('backend_calls_avoided_vs_baseline', 0)}")
    print(f"backend prompt tokens avoided: {result.get('backend_prompt_tokens_avoided', 0)}")
    return 0


def _print_benchmark_summary(summary: dict[str, object]) -> None:
    print(f"requests: {summary['requests']}")
    print(f"successful: {summary['successful']}")
    print(f"failed: {summary['failed']}")
    print(f"cache hits: {summary['cache_hits']} ({float(summary['cache_hit_rate']) * 100.0:.1f}%)")
    print(f"median TTFT: {_fmt_ms(_as_float(summary.get('ttft_ms_median')))}")
    print(f"median total: {_fmt_ms(_as_float(summary.get('total_ms_median')))}")
    print(f"p95 total: {_fmt_ms(_as_float(summary.get('total_ms_p95')))}")
    print(f"backend calls: {summary.get('backend_calls', 0)}")
    print(f"backend calls avoided: {summary.get('backend_calls_avoided', 0)}")
    print(f"backend prompt tokens: {summary.get('backend_prompt_tokens', 0)}")
    print(f"backend cached prefix tokens: {summary.get('backend_cache_tokens', 0)}")
    prompt_rate = _as_float(summary.get("backend_prompt_tokens_per_second"))
    decode_rate = _as_float(summary.get("backend_decode_tokens_per_second"))
    if prompt_rate is not None:
        print(f"backend prefill: {prompt_rate:.1f} tok/s")
    if decode_rate is not None:
        print(f"backend decode: {decode_rate:.1f} tok/s")


def cmd_top(args: argparse.Namespace) -> int:
    if args.interval <= 0:
        print("--interval must be positive")
        return 2
    try:
        run_dashboard(get_paths(), scope_key=args.scope_key, interval=args.interval, once=args.once)
    except KeyboardInterrupt:
        pass
    return 0

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fabric", description="Inference Fabric CLI")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    doctor = sub.add_parser("doctor", help="verify local installation and state")
    doctor.set_defaults(func=cmd_doctor)

    paths = sub.add_parser("paths", help="show source-independent state paths")
    paths.set_defaults(func=cmd_paths)

    status = sub.add_parser("status", help="show current fabric status")
    status.set_defaults(func=cmd_status)

    probe = sub.add_parser("probe", help="discover and qualify a local inference backend")
    probe.add_argument("--url", help="server root or /v1 URL; auto-discovers common local servers when omitted")
    probe.add_argument("--model", help="model id when the server hosts more than one model")
    probe.add_argument("--backend-hint", help="explicit variant hint, e.g. tq3")
    probe.add_argument("--timeout", type=float, default=2.0, help="read-only probe timeout in seconds")
    probe.add_argument("--qualify", action="store_true", help="make one tiny streaming generation request")
    probe.add_argument("--save", action="store_true", help="select this backend as the local default")
    probe.add_argument("--json", action="store_true", help="print the full qualification receipt")
    probe.set_defaults(func=cmd_probe)

    connect = sub.add_parser("connect", help="auto-connect Reuse/Fabric to a local model server")
    connect.add_argument("url", nargs="?", help="server root or /v1 URL; omit to auto-discover")
    connect.add_argument("--auto", action="store_true", help="explicitly auto-discover common local server ports")
    connect.add_argument("--model", help="model id when the server hosts more than one model")
    connect.add_argument("--backend-hint", help="optional backend hint, e.g. tq3 or llama.cpp")
    connect.add_argument("--timeout", type=float, default=2.0, help="probe timeout in seconds")
    connect.add_argument("--no-qualify", action="store_true", help="skip the tiny live chat qualification")
    connect.set_defaults(func=cmd_connect)

    qualify = sub.add_parser("qualify", help="run live backend capability and latency qualification")
    qualify.add_argument("--url", help="backend server root; defaults to selected backend")
    qualify.add_argument("--model", help="override selected model id")
    qualify.add_argument("--backend-hint", help="explicit backend variant hint, e.g. tq3")
    qualify.add_argument("--timeout", type=float, default=120.0, help="per-generation timeout in seconds")
    qualify.add_argument("--output", help="qualification JSON output path")
    qualify.add_argument("--json", action="store_true", help="print the full qualification report")
    qualify.set_defaults(func=cmd_qualify)

    backend = sub.add_parser("backend", help="backend selection and qualification receipts")
    backend_sub = backend.add_subparsers(dest="backend_command", required=True)

    inspect = backend_sub.add_parser("inspect", help="show the latest backend qualification receipt")
    inspect.add_argument("--url", help="inspect a specific endpoint")
    inspect.add_argument("--json", action="store_true")
    inspect.set_defaults(func=cmd_backend_inspect)

    set_cmd = backend_sub.add_parser("set", help="select a backend without probing it")
    set_cmd.add_argument("url")
    set_cmd.add_argument("--model")
    set_cmd.add_argument("--backend-hint")
    set_cmd.set_defaults(func=cmd_backend_set)

    serve = sub.add_parser("serve", help="run the transparent local inference gateway")
    serve.add_argument("--host", default="127.0.0.1", help="gateway listen address")
    serve.add_argument("--port", type=int, default=9000, help="gateway listen port")
    serve.add_argument("--backend-url", help="override the selected backend for this run")
    serve.add_argument("--timeout", type=float, default=600.0, help="backend request timeout in seconds")
    serve.add_argument("--cache-ttl", type=int, default=3600, help="response-reuse TTL in seconds; 0 disables expiry")
    serve.add_argument("--cache-max-mb", type=float, default=8.0, help="largest response retained by reuse store")
    serve.add_argument("--no-exact-cache", action="store_true", help="disable exact response reuse for this run")
    serve.add_argument(
        "--exact-cache-policy",
        choices=("safe", "aggressive"),
        default="safe",
        help="safe reuses deterministic requests; aggressive memoizes any eligible request",
    )
    serve.add_argument("--no-near-reuse", action="store_true", help="disable near-request candidate retrieval")
    serve.add_argument("--near-threshold", type=float, default=0.30, help="minimum lexical candidate score")
    serve.add_argument("--near-limit", type=int, default=5, help="maximum near candidates recorded per request")
    serve.add_argument("--no-context-compiler", action="store_true", help="disable context compilation, including continuity injection")
    serve.add_argument("--enable-answer-basis", action="store_true", help="EXPERIMENTAL: inject compatible prior answers as reference context")
    serve.add_argument("--answer-basis-threshold", type=float, default=0.40, help="minimum near score eligible for experimental answer-basis augmentation")
    serve.add_argument("--answer-basis-max-tokens", type=int, default=512, help="estimated token budget for reused answer material")
    serve.add_argument("--answer-basis-limit", type=int, default=1, help="maximum answer bases injected into one request")
    serve.add_argument("--no-continuity", action="store_true", help="disable continuity retrieval/context injection")
    serve.add_argument("--continuity-max-tokens", type=int, default=1024, help="estimated continuity token budget")
    serve.add_argument("--continuity-limit", type=int, default=6, help="maximum additional memory/episode records")
    serve.add_argument("--no-singleflight", action="store_true", help="disable concurrent identical-request coalescing")
    serve.set_defaults(func=cmd_serve)

    cache = sub.add_parser("cache", help="inspect or invalidate reusable computations")
    cache_sub = cache.add_subparsers(dest="cache_command", required=True)
    cache_stats = cache_sub.add_parser("stats", help="show response reuse statistics")
    cache_stats.set_defaults(func=cmd_cache_stats)
    cache_clear = cache_sub.add_parser("clear", help="invalidate ready exact response cache entries")
    cache_clear.set_defaults(func=cmd_cache_clear)
    cache_search = cache_sub.add_parser("search", help="find lexical reuse candidates without calling the LM")
    cache_search.add_argument("query")
    cache_search.add_argument("--scope-key", default="user:local:default")
    cache_search.add_argument("--model")
    cache_search.add_argument("--threshold", type=float, default=0.30)
    cache_search.add_argument("--limit", type=int, default=5)
    cache_search.add_argument("--json", action="store_true")
    cache_search.set_defaults(func=cmd_cache_search)

    artifact = sub.add_parser("artifact", help="content-address local artifacts")
    artifact_sub = artifact.add_subparsers(dest="artifact_command", required=True)
    artifact_hash = artifact_sub.add_parser("hash", help="hash and register a local file")
    artifact_hash.add_argument("path")
    artifact_hash.add_argument("--scope-key", default="user:local:default")
    artifact_hash.set_defaults(func=cmd_artifact_hash)

    memory = sub.add_parser("memory", help="inspect and manage continuity state")
    memory_sub = memory.add_subparsers(dest="memory_command", required=True)

    project = memory_sub.add_parser("project", help="project continuity")
    project_sub = project.add_subparsers(dest="project_command", required=True)
    project_add = project_sub.add_parser("add", help="create a project")
    project_add.add_argument("title")
    project_add.add_argument("--id")
    project_add.add_argument("--content")
    project_add.add_argument("--scope-key", default="user:local:default")
    project_add.add_argument("--salience", type=float, default=0.8)
    project_add.add_argument("--use", action="store_true", help="make the new project active")
    project_add.set_defaults(func=cmd_memory_project_add)
    project_list = project_sub.add_parser("list", help="list projects")
    project_list.add_argument("--scope-key", default="user:local:default")
    project_list.add_argument("--limit", type=int, default=50)
    project_list.add_argument("--json", action="store_true")
    project_list.set_defaults(func=cmd_memory_project_list)
    project_use = project_sub.add_parser("use", help="set the active project")
    project_use.add_argument("project_id")
    project_use.add_argument("--scope-key", default="user:local:default")
    project_use.set_defaults(func=cmd_memory_project_use)

    task = memory_sub.add_parser("task", help="task continuity")
    task_sub = task.add_subparsers(dest="task_command", required=True)
    task_add = task_sub.add_parser("add", help="create a task")
    task_add.add_argument("title")
    task_add.add_argument("--project", default="current")
    task_add.add_argument("--id")
    task_add.add_argument("--content")
    task_add.add_argument("--status", default="open")
    task_add.add_argument("--salience", type=float, default=0.7)
    task_add.add_argument("--scope-key", default="user:local:default")
    task_add.add_argument("--use", action="store_true")
    task_add.set_defaults(func=cmd_memory_task_add)
    task_list = task_sub.add_parser("list", help="list tasks")
    task_list.add_argument("--project", default="current")
    task_list.add_argument("--status")
    task_list.add_argument("--scope-key", default="user:local:default")
    task_list.add_argument("--limit", type=int, default=50)
    task_list.set_defaults(func=cmd_memory_task_list)

    current = memory_sub.add_parser("current", help="show active project, task and checkpoint")
    current.add_argument("--scope-key", default="user:local:default")
    current.set_defaults(func=cmd_memory_current)

    remember = memory_sub.add_parser("remember", help="store a durable memory")
    remember.add_argument("title")
    remember.add_argument("--content", required=True)
    remember.add_argument("--project", default="current")
    remember.add_argument("--task")
    remember.add_argument("--id")
    remember.add_argument("--salience", type=float, default=0.7)
    remember.add_argument("--tag", action="append", default=[])
    remember.add_argument("--scope-key", default="user:local:default")
    remember.set_defaults(func=cmd_memory_remember)

    episode = memory_sub.add_parser("episode", help="episodic continuity")
    episode_sub = episode.add_subparsers(dest="episode_command", required=True)
    episode_add = episode_sub.add_parser("add", help="record an episode")
    episode_add.add_argument("title")
    episode_add.add_argument("--content", required=True)
    episode_add.add_argument("--project", default="current")
    episode_add.add_argument("--task")
    episode_add.add_argument("--id")
    episode_add.add_argument("--salience", type=float, default=0.6)
    episode_add.add_argument("--tag", action="append", default=[])
    episode_add.add_argument("--scope-key", default="user:local:default")
    episode_add.set_defaults(func=cmd_memory_episode_add)

    checkpoint = memory_sub.add_parser("checkpoint", help="record a project state checkpoint")
    checkpoint.add_argument("title")
    checkpoint.add_argument("--content", required=True)
    checkpoint.add_argument("--project", default="current")
    checkpoint.add_argument("--task")
    checkpoint.add_argument("--id")
    checkpoint.add_argument("--salience", type=float, default=0.9)
    checkpoint.add_argument("--tag", action="append", default=[])
    checkpoint.add_argument("--scope-key", default="user:local:default")
    checkpoint.set_defaults(func=cmd_memory_checkpoint)

    memory_search = memory_sub.add_parser("search", help="search continuity records")
    memory_search.add_argument("query")
    memory_search.add_argument("--kind", action="append", choices=("project", "task", "episode", "memory", "checkpoint"))
    memory_search.add_argument("--project")
    memory_search.add_argument("--scope-key", default="user:local:default")
    memory_search.add_argument("--threshold", type=float, default=0.10)
    memory_search.add_argument("--limit", type=int, default=10)
    memory_search.add_argument("--json", action="store_true")
    memory_search.set_defaults(func=cmd_memory_search)


    context = sub.add_parser("context", help="inspect context compilation")
    context_sub = context.add_subparsers(dest="context_command", required=True)
    context_explain = context_sub.add_parser("explain", help="show continuity selected for a request")
    context_explain.add_argument("query")
    context_explain.add_argument("--scope-key", default="user:local:default")
    context_explain.add_argument("--project")
    context_explain.add_argument("--task")
    context_explain.add_argument("--limit", type=int, default=6)
    context_explain.add_argument("--max-tokens", type=int, default=1024)
    context_explain.add_argument("--json", action="store_true")
    context_explain.set_defaults(func=cmd_context_explain)

    bench = sub.add_parser("bench", help="generate, replay and compare inference workloads")
    bench_sub = bench.add_subparsers(dest="bench_command", required=True)
    bench_ab = bench_sub.add_parser("ab", help="run one controlled direct-vs-Fabric benchmark")
    bench_ab.add_argument("--url", help="backend server root; defaults to selected backend")
    bench_ab.add_argument("--model", help="override selected model id")
    bench_ab.add_argument("--users", type=int, default=2)
    bench_ab.add_argument("--repeats", type=int, default=2)
    bench_ab.add_argument("--workers", type=int, default=1)
    bench_ab.add_argument("--timeout", type=float, default=600.0)
    bench_ab.add_argument("--max-tokens", type=int, default=128)
    bench_ab.add_argument("--profile", choices=("exact", "full", "concurrent", "cold", "paraphrase"), default="exact")
    bench_ab.add_argument("--questions", type=int, help="limit study questions for exact/full profiles")
    bench_ab.add_argument("--backend-cache", choices=("default", "off", "on"), default="default", help="control backend cache_prompt during the A/B run")
    bench_ab.add_argument("--json", action="store_true")
    bench_ab.set_defaults(func=cmd_bench_ab)
    bench_mixed = bench_sub.add_parser("mixed", help="run a realistic mixed direct-vs-Fabric workload")
    bench_mixed.add_argument("--url", help="backend server root; defaults to selected backend")
    bench_mixed.add_argument("--model", help="override selected model id")
    bench_mixed.add_argument("--mode", choices=("quick", "standard", "full"), default="quick")
    bench_mixed.add_argument("--backend-cache", choices=("isolated", "native"), default="isolated")
    bench_mixed.add_argument("--workers", type=int, default=4, help="parallel workers for non-burst traffic")
    bench_mixed.add_argument("--burst-workers", type=int, default=8, help="parallel workers for duplicate bursts")
    bench_mixed.add_argument("--timeout", type=float, default=600.0)
    bench_mixed.add_argument("--max-tokens", type=int, help="override mode token limit")
    bench_mixed.add_argument("--seed", type=int, default=17)
    bench_mixed.add_argument("--json", action="store_true")
    bench_mixed.set_defaults(func=cmd_bench_mixed)
    bench_live = bench_sub.add_parser("live", help="run the live Qwen/TQ3 direct-vs-Fabric benchmark matrix")
    bench_live.add_argument("--url", help="backend server root; defaults to selected backend")
    bench_live.add_argument("--model", help="override selected model id")
    bench_live.add_argument("--mode", choices=("quick", "full"), default="quick")
    bench_live.add_argument("--backend-cache", choices=("isolated", "native"), default="isolated")
    bench_live.add_argument("--backend-hint", default="tq3")
    bench_live.add_argument("--timeout", type=float, default=600.0)
    bench_live.add_argument("--skip-qualify", action="store_true")
    bench_live.add_argument("--json", action="store_true")
    bench_live.set_defaults(func=cmd_bench_live)
    bench_diagnose = bench_sub.add_parser("diagnose", help="identify the first measured bottleneck in an A/B report")
    bench_diagnose.add_argument("report", nargs="?", help="report.json path; defaults to latest A/B run")
    bench_diagnose.add_argument("--json", action="store_true")
    bench_diagnose.set_defaults(func=cmd_bench_diagnose)
    bench_baseline = bench_sub.add_parser("baseline", help="run a controlled direct-backend study baseline")
    bench_baseline.add_argument("--url", help="backend server root; defaults to selected backend")
    bench_baseline.add_argument("--model", help="override model id in generated cases")
    bench_baseline.add_argument("--users", type=int, default=1)
    bench_baseline.add_argument("--repeats", type=int, default=1)
    bench_baseline.add_argument("--workers", type=int, default=1)
    bench_baseline.add_argument("--timeout", type=float, default=600.0)
    bench_baseline.add_argument("--output", help="result JSONL path")
    bench_baseline.set_defaults(func=cmd_bench_baseline)
    bench_generate = bench_sub.add_parser("generate", help="generate a deterministic benchmark suite")
    bench_generate.add_argument("--suite", choices=("study",), default="study")
    bench_generate.add_argument("--users", type=int, default=20)
    bench_generate.add_argument("--repeats", type=int, default=2)
    bench_generate.add_argument("--output", required=True)
    bench_generate.set_defaults(func=cmd_bench_generate)
    bench_replay = bench_sub.add_parser("replay", help="replay a JSONL workload against an inference endpoint")
    bench_replay.add_argument("input")
    bench_replay.add_argument("--url", required=True)
    bench_replay.add_argument("--workers", type=int, default=1)
    bench_replay.add_argument("--timeout", type=float, default=600.0)
    bench_replay.add_argument("--output", required=True)
    bench_replay.set_defaults(func=cmd_bench_replay)
    bench_summary = bench_sub.add_parser("summary", help="summarize benchmark results")
    bench_summary.add_argument("input")
    bench_summary.add_argument("--json", action="store_true")
    bench_summary.set_defaults(func=cmd_bench_summary)
    bench_compare = bench_sub.add_parser("compare", help="compare baseline and accelerated result files")
    bench_compare.add_argument("baseline")
    bench_compare.add_argument("accelerated")
    bench_compare.add_argument("--json", action="store_true")
    bench_compare.set_defaults(func=cmd_bench_compare)

    top = sub.add_parser("top", help="live read-only human dashboard")
    top.add_argument("--scope-key", default="user:local:default")
    top.add_argument("--interval", type=float, default=1.0)
    top.add_argument("--once", action="store_true", help="print one dashboard snapshot and exit")
    top.set_defaults(func=cmd_top)

    trace = sub.add_parser("trace", help="inspect transparent gateway request telemetry")
    trace.add_argument("request_id", nargs="?", help="show one request trace")
    trace.add_argument("--limit", type=int, default=20, help="number of recent traces to list")
    trace.add_argument("--json", action="store_true")
    trace.set_defaults(func=cmd_trace)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
