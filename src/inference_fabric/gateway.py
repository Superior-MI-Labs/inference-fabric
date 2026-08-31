from __future__ import annotations

import hashlib
import http.client
import json
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from .backends import normalize_server_url
from .contracts import RequestTrace, TraceEvent
from .continuity import ContinuityStore
from .context import (
    ContextCompiler,
    ContinuityContextProvider,
    answer_basis_from_candidate,
    continuity_fingerprint,
    continuity_revision_fingerprint,
    continuity_scope_key,
    continuity_selector,
)
from .paths import FabricPaths
from .reuse import (
    ExactResponseCache,
    backend_config_hash,
    build_lexical_signature,
    canonical_json_bytes,
    direct_reuse_allowed,
    exact_request_hash,
    extract_query_text,
    request_context_hash,
    request_cacheable,
    resolve_reuse_context,
    response_cacheable,
    SingleFlightCoordinator,
)
from .storage import Database

_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
}
_IDENTITY_HEADER_EXCLUDE = _HOP_BY_HOP | {
    "host",
    "content-length",
    "x-request-id",
    "cache-control",
}


@dataclass(frozen=True, slots=True)
class GatewayConfig:
    backend_url: str
    host: str = "127.0.0.1"
    port: int = 9000
    timeout: float = 600.0
    exact_cache_enabled: bool = True
    exact_cache_ttl_seconds: int = 3600
    exact_cache_max_response_bytes: int = 8 * 1024 * 1024
    exact_cache_policy: str = "safe"
    near_reuse_enabled: bool = True
    near_reuse_threshold: float = 0.30
    near_reuse_limit: int = 5
    context_compiler_enabled: bool = True
    answer_basis_enabled: bool = False
    answer_basis_threshold: float = 0.40
    answer_basis_max_tokens: int = 512
    answer_basis_limit: int = 1
    continuity_context_enabled: bool = True
    continuity_max_tokens: int = 1024
    continuity_limit: int = 6
    singleflight_enabled: bool = True

    def __post_init__(self) -> None:
        normalize_server_url(self.backend_url)
        if not (0 <= self.port <= 65535):
            raise ValueError("port must be between 0 and 65535")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.exact_cache_ttl_seconds < 0:
            raise ValueError("exact_cache_ttl_seconds cannot be negative")
        if self.exact_cache_max_response_bytes < 1:
            raise ValueError("exact_cache_max_response_bytes must be positive")
        if self.exact_cache_policy not in {"safe", "aggressive"}:
            raise ValueError("exact_cache_policy must be safe or aggressive")
        if not 0.0 <= self.near_reuse_threshold <= 1.0:
            raise ValueError("near_reuse_threshold must be within [0, 1]")
        if self.near_reuse_limit < 1:
            raise ValueError("near_reuse_limit must be positive")
        if not 0.0 <= self.answer_basis_threshold <= 1.0:
            raise ValueError("answer_basis_threshold must be within [0, 1]")
        if self.answer_basis_max_tokens < 1:
            raise ValueError("answer_basis_max_tokens must be positive")
        if self.answer_basis_limit < 1:
            raise ValueError("answer_basis_limit must be positive")
        if self.continuity_max_tokens < 0:
            raise ValueError("continuity_max_tokens cannot be negative")
        if self.continuity_limit < 0:
            raise ValueError("continuity_limit cannot be negative")


class InferenceGateway:
    """Local inference gateway coordinating reuse, context, and backend I/O.

    Exact response reuse can avoid an inference call. Near matches remain
    candidates; Turn 6 may derive a bounded, context-compatible answer basis
    from them for the single backend call, without changing client cache identity.
    """

    def __init__(self, config: GatewayConfig, paths: FabricPaths):
        self.config = config
        self.paths = paths
        self.backend_url = normalize_server_url(config.backend_url)
        self.database = Database(paths.database)
        self.database.initialize()
        self.exact_cache = ExactResponseCache(
            self.database,
            ttl_seconds=config.exact_cache_ttl_seconds,
        )
        self.continuity_store = ContinuityStore(self.database)
        self.continuity_provider = ContinuityContextProvider(
            self.continuity_store,
            limit=config.continuity_limit,
        )
        self.singleflight = SingleFlightCoordinator()
        self.context_compiler = ContextCompiler(
            max_basis_tokens=config.answer_basis_max_tokens,
            max_bases=config.answer_basis_limit,
            max_continuity_tokens=config.continuity_max_tokens,
        )
        self._server: ThreadingHTTPServer | None = None

    def make_server(self) -> ThreadingHTTPServer:
        gateway = self

        class Handler(_GatewayHandler):
            fabric_gateway = gateway

        server = ThreadingHTTPServer((self.config.host, self.config.port), Handler)
        server.daemon_threads = True
        self._server = server
        return server

    def serve_forever(self) -> None:
        server = self.make_server()
        try:
            server.serve_forever(poll_interval=0.2)
        finally:
            server.server_close()
            self._server = None

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()


class _GatewayHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    fabric_gateway: InferenceGateway

    def log_message(self, format: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/fabric/health":
            self._send_json(
                200,
                {
                    "status": "ok",
                    "backend": self.fabric_gateway.backend_url,
                    "exact_cache": self.fabric_gateway.config.exact_cache_enabled,
                    "near_reuse": self.fabric_gateway.config.near_reuse_enabled,
                    "context_compiler": self.fabric_gateway.config.context_compiler_enabled,
                    "answer_basis": self.fabric_gateway.config.answer_basis_enabled,
                    "continuity": self.fabric_gateway.config.continuity_context_enabled,
                    "singleflight": self.fabric_gateway.config.singleflight_enabled,
                },
            )
            return
        self._proxy()

    def do_POST(self) -> None:  # noqa: N802
        self._proxy()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._proxy()

    def _proxy(self) -> None:
        request_id = self.headers.get("x-request-id") or f"req_{uuid.uuid4().hex}"
        started_ns = time.perf_counter_ns()
        wall_time = datetime.now(timezone.utc).isoformat()
        events: list[TraceEvent] = [TraceEvent(name="request.received", at_ns=started_ns)]
        counters: dict[str, int | float] = {}
        labels: dict[str, str] = {
            "method": self.command,
            "path": self.path,
            "backend": self.fabric_gateway.backend_url,
        }

        body = self._read_request_body()
        if body is None:
            return
        counters["request_bytes"] = len(body)
        content_type = self.headers.get("content-type")
        stream_requested, model = _inspect_request(body, content_type)
        labels["stream"] = "true" if stream_requested else "false"
        if model:
            labels["model"] = model

        request_headers = dict(self.headers.items())
        answer_basis_enabled = (
            self.fabric_gateway.config.answer_basis_enabled
            or _truthy_header(request_headers.get("X-Inference-Fabric-Answer-Basis"))
            or _truthy_header(request_headers.get("x-inference-fabric-answer-basis"))
        )
        labels["answer_basis"] = "enabled" if answer_basis_enabled else "disabled"
        reuse = resolve_reuse_context(request_headers, request_id=request_id)
        labels["reuse_scope"] = reuse.scope_kind
        canonical_body = canonical_json_bytes(body) if body else None
        request_shape_cacheable = request_cacheable(
            method=self.command,
            path=urlsplit(self.path).path,
            content_type=content_type,
            canonical_body=canonical_body,
        )
        direct_semantics_safe = bool(
            canonical_body is not None
            and direct_reuse_allowed(
                canonical_body,
                policy=self.fabric_gateway.config.exact_cache_policy,
                force=reuse.mode == "force",
            )
        )
        response_store_eligible = bool(
            canonical_body is not None
            and request_shape_cacheable
            and (
                self.fabric_gateway.config.exact_cache_enabled
                or self.fabric_gateway.config.near_reuse_enabled
            )
        )
        direct_lookup_eligible = (
            self.fabric_gateway.config.exact_cache_enabled
            and response_store_eligible
            and direct_semantics_safe
        )

        query_text = extract_query_text(canonical_body) if canonical_body is not None else None
        lexical_signature = build_lexical_signature(query_text) if query_text else None

        continuity = None
        continuity_scope = continuity_scope_key(request_headers)
        labels["continuity_scope"] = continuity_scope
        counters["continuity_lookup_ms"] = 0.0

        # Exact hits should not pay for full project/memory retrieval. A cheap,
        # durable scope revision conservatively invalidates cached responses on
        # any continuity mutation. Precise retrieved-record identity is still
        # computed after a miss for answer-basis compatibility.
        revision_started_ns = time.perf_counter_ns()
        continuity_revision = 0
        if self.fabric_gateway.config.continuity_context_enabled and query_text:
            try:
                continuity_revision = self.fabric_gateway.continuity_store.revision(
                    scope_key=continuity_scope
                )
            except Exception as exc:
                labels["continuity_revision_error"] = str(exc)[:300]
        revision_finished_ns = time.perf_counter_ns()
        counters["continuity_revision_ms"] = (revision_finished_ns - revision_started_ns) / 1_000_000.0
        counters["continuity_revision"] = continuity_revision
        events.append(TraceEvent(name="continuity.revision", at_ns=revision_finished_ns))

        base_context_hash = request_context_hash(canonical_body) if canonical_body is not None else None
        cache_context_hash = None
        if base_context_hash is not None:
            revision_hash = continuity_revision_fingerprint(continuity_scope, continuity_revision)
            cache_context_hash = hashlib.sha256(
                f"{base_context_hash}:{revision_hash}".encode("utf-8")
            ).hexdigest()

        identity_hash: str | None = None
        config_hash: str | None = None
        identity_headers: dict[str, str] | None = None
        if response_store_eligible and canonical_body is not None:
            identity_headers = self._identity_headers()
            if cache_context_hash is not None:
                identity_headers["x-inference-fabric-context-fingerprint"] = cache_context_hash
            identity_hash = exact_request_hash(
                method=self.command,
                path=self.path,
                canonical_body=canonical_body,
                semantic_headers=identity_headers,
            )
            config_hash = backend_config_hash(
                backend_url=self.fabric_gateway.backend_url,
                model=model,
            )

        lookup_started_ns = time.perf_counter_ns()
        cached = None
        if direct_lookup_eligible and reuse.lookup_enabled and identity_hash and config_hash:
            try:
                cached = self.fabric_gateway.exact_cache.lookup(
                    identity_hash=identity_hash,
                    scope_key=reuse.scope_key,
                    config_hash=config_hash,
                )
            except Exception as exc:
                labels["cache_error"] = str(exc)[:300]
        lookup_finished_ns = time.perf_counter_ns()
        counters["cache_lookup_ms"] = (lookup_finished_ns - lookup_started_ns) / 1_000_000.0
        events.append(TraceEvent(name="reuse.lookup", at_ns=lookup_finished_ns))

        if cached is not None:
            labels["reuse"] = "exact_hit"
            labels["response_status"] = str(cached.status)
            counters["cache_hit"] = 1
            counters["backend_calls_avoided"] = 1
            events.append(TraceEvent(name="reuse.hit", at_ns=time.perf_counter_ns()))
            first_data_ns: int | None = None
            try:
                first_data_ns, cached_bytes = self._send_cached_response(request_id, cached)
            except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                labels["error"] = f"client_disconnected: {exc}"[:300]
                counters["failed"] = 1
            finished_ns = time.perf_counter_ns()
            if first_data_ns is not None:
                events.append(TraceEvent(name="response.first_byte", at_ns=first_data_ns))
                counters["ttft_ms"] = (first_data_ns - started_ns) / 1_000_000.0
            counters["response_bytes"] = cached_bytes if 'cached_bytes' in locals() else len(cached.body)
            counters["total_ms"] = (finished_ns - started_ns) / 1_000_000.0
            events.append(TraceEvent(name="request.completed", at_ns=finished_ns))
            self._save_trace(request_id, wall_time, events, counters, labels)
            return

        counters["cache_hit"] = 0
        if not self.fabric_gateway.config.exact_cache_enabled:
            labels["reuse"] = "disabled"
        elif not request_shape_cacheable:
            labels["reuse"] = "ineligible"
        elif not direct_semantics_safe:
            labels["reuse"] = "ineligible_sampling"
        elif reuse.mode == "off":
            labels["reuse"] = "bypass"
        elif reuse.mode == "refresh":
            labels["reuse"] = "refresh"
        else:
            labels["reuse"] = "exact_miss"
        events.append(TraceEvent(name="reuse.miss", at_ns=time.perf_counter_ns()))

        continuity_started_ns = time.perf_counter_ns()
        if self.fabric_gateway.config.continuity_context_enabled and query_text:
            try:
                continuity = self.fabric_gateway.continuity_provider.retrieve(
                    query_text,
                    scope_key=continuity_scope,
                    project_id=continuity_selector(request_headers, "x-inference-fabric-project"),
                    task_id=continuity_selector(request_headers, "x-inference-fabric-task"),
                )
                labels["continuity_resolution"] = continuity.reason
                if continuity.project is not None:
                    labels["continuity_project"] = continuity.project.record_id
                if continuity.task is not None:
                    labels["continuity_task"] = continuity.task.record_id
                counters["continuity_records"] = len(continuity.source_ids)
            except Exception as exc:
                labels["continuity_error"] = str(exc)[:300]
        continuity_finished_ns = time.perf_counter_ns()
        counters["continuity_lookup_ms"] = (continuity_finished_ns - continuity_started_ns) / 1_000_000.0
        events.append(TraceEvent(name="continuity.lookup", at_ns=continuity_finished_ns))

        # If memory changed while it was being read, take one fresh snapshot and
        # move the cache identity forward. A second concurrent mutation makes
        # this request non-storeable rather than risking a stale exact entry.
        if self.fabric_gateway.config.continuity_context_enabled and query_text:
            try:
                revision_after = self.fabric_gateway.continuity_store.revision(scope_key=continuity_scope)
                if revision_after != continuity_revision:
                    labels["continuity_revision_changed"] = "true"
                    continuity_revision = revision_after
                    continuity = self.fabric_gateway.continuity_provider.retrieve(
                        query_text,
                        scope_key=continuity_scope,
                        project_id=continuity_selector(request_headers, "x-inference-fabric-project"),
                        task_id=continuity_selector(request_headers, "x-inference-fabric-task"),
                    )
                    revision_confirm = self.fabric_gateway.continuity_store.revision(scope_key=continuity_scope)
                    if revision_confirm != continuity_revision:
                        labels["continuity_revision_unstable"] = "true"
                        response_store_eligible = False
                    continuity_revision = revision_confirm
                    counters["continuity_revision"] = continuity_revision
                    if base_context_hash is not None:
                        revision_hash = continuity_revision_fingerprint(continuity_scope, continuity_revision)
                        cache_context_hash = hashlib.sha256(
                            f"{base_context_hash}:{revision_hash}".encode("utf-8")
                        ).hexdigest()
                    if identity_headers is not None and canonical_body is not None:
                        identity_headers = dict(identity_headers)
                        if cache_context_hash is not None:
                            identity_headers["x-inference-fabric-context-fingerprint"] = cache_context_hash
                        identity_hash = exact_request_hash(
                            method=self.command,
                            path=self.path,
                            canonical_body=canonical_body,
                            semantic_headers=identity_headers,
                        )
            except Exception as exc:
                labels["continuity_revision_error"] = str(exc)[:300]
                response_store_eligible = False

        # Full retrieved-record identity remains stricter than the coarse cache
        # revision and is used only for near-answer-basis compatibility.
        basis_context_hash = None
        if base_context_hash is not None:
            continuity_hash = continuity_fingerprint(continuity)
            basis_context_hash = hashlib.sha256(
                f"{base_context_hash}:{continuity_hash}".encode("utf-8")
            ).hexdigest()

        near_started_ns = time.perf_counter_ns()
        near_candidates = []
        if (
            self.fabric_gateway.config.near_reuse_enabled
            and response_store_eligible
            and reuse.lookup_enabled
            and lexical_signature is not None
            and config_hash is not None
        ):
            try:
                near_candidates = self.fabric_gateway.exact_cache.find_near(
                    signature=lexical_signature,
                    scope_key=reuse.scope_key,
                    config_hash=config_hash,
                    threshold=self.fabric_gateway.config.near_reuse_threshold,
                    limit=self.fabric_gateway.config.near_reuse_limit,
                    exclude_identity_hash=identity_hash if direct_lookup_eligible else None,
                )
            except Exception as exc:
                labels["near_error"] = str(exc)[:300]
        near_finished_ns = time.perf_counter_ns()
        counters["near_lookup_ms"] = (near_finished_ns - near_started_ns) / 1_000_000.0
        counters["near_candidates"] = len(near_candidates)
        events.append(TraceEvent(name="reuse.near_lookup", at_ns=near_finished_ns))
        if near_candidates:
            best = near_candidates[0]
            labels["near_candidate"] = best.computation_id
            labels["near_candidate_score"] = f"{best.score:.4f}"
            best_context_hash = best.metadata.get("context_hash")
            if basis_context_hash and isinstance(best_context_hash, str):
                labels["near_context_match"] = "true" if best_context_hash == basis_context_hash else "false"
            counters["near_best_score"] = best.score
            events.append(TraceEvent(name="reuse.near_candidate", at_ns=time.perf_counter_ns()))

        compiled_body = body
        context_started_ns = time.perf_counter_ns()
        if self.fabric_gateway.config.context_compiler_enabled and canonical_body is not None:
            bases = []
            if answer_basis_enabled and basis_context_hash is not None and reuse.lookup_enabled:
                for candidate in near_candidates:
                    basis = answer_basis_from_candidate(
                        candidate,
                        required_context_hash=basis_context_hash,
                        minimum_score=self.fabric_gateway.config.answer_basis_threshold,
                        max_chars=self.fabric_gateway.config.answer_basis_max_tokens * 4,
                    )
                    if basis is not None:
                        bases.append(basis)
            compiled = self.fabric_gateway.context_compiler.compile(
                canonical_body,
                bases,
                continuity=continuity if self.fabric_gateway.config.continuity_context_enabled else None,
            )
            if compiled.augmented:
                compiled_body = compiled.body
                labels["context"] = "augmented"
                labels["context_reason"] = compiled.reason
                if compiled.basis_ids:
                    labels["answer_basis_sources"] = ",".join(compiled.basis_ids)
                if compiled.continuity_ids:
                    labels["continuity_sources"] = ",".join(compiled.continuity_ids)
                counters["answer_basis_count"] = len(compiled.basis_ids)
                counters["answer_basis_chars"] = compiled.basis_chars
                counters["answer_basis_tokens_est"] = compiled.estimated_basis_tokens
                counters["continuity_context_count"] = len(compiled.continuity_ids)
                counters["continuity_context_chars"] = compiled.continuity_chars
                counters["continuity_context_tokens_est"] = compiled.estimated_continuity_tokens
                events.append(TraceEvent(name="context.augmented", at_ns=time.perf_counter_ns()))
            else:
                labels["context"] = compiled.reason
        else:
            labels["context"] = "disabled"
        context_finished_ns = time.perf_counter_ns()
        counters["context_compile_ms"] = (context_finished_ns - context_started_ns) / 1_000_000.0
        counters["backend_request_bytes"] = len(compiled_body)

        flight_key: str | None = None
        flight = None
        flight_leader = False
        if (
            self.fabric_gateway.config.singleflight_enabled
            and direct_lookup_eligible
            and reuse.lookup_enabled
            and reuse.store_enabled
            and identity_hash
            and config_hash
        ):
            flight_key = f"{reuse.scope_key}:{config_hash}:{identity_hash}"
            flight_leader, flight = self.fabric_gateway.singleflight.claim(flight_key)
            if flight_leader:
                labels["singleflight"] = "leader"
                events.append(TraceEvent(name="reuse.singleflight_leader", at_ns=time.perf_counter_ns()))
            else:
                labels["singleflight"] = "waiter"
                wait_started_ns = time.perf_counter_ns()
                completed = flight.event.wait(timeout=self.fabric_gateway.config.timeout)
                wait_finished_ns = time.perf_counter_ns()
                counters["singleflight_wait_ms"] = (wait_finished_ns - wait_started_ns) / 1_000_000.0
                events.append(TraceEvent(name="reuse.singleflight_wait", at_ns=wait_finished_ns))
                if completed:
                    try:
                        coalesced = self.fabric_gateway.exact_cache.lookup(
                            identity_hash=identity_hash,
                            scope_key=reuse.scope_key,
                            config_hash=config_hash,
                        )
                    except Exception as exc:
                        coalesced = None
                        labels["cache_error"] = str(exc)[:300]
                    if coalesced is not None:
                        labels["reuse"] = "exact_coalesced"
                        labels["response_status"] = str(coalesced.status)
                        counters["cache_hit"] = 1
                        counters["backend_calls_avoided"] = 1
                        counters["singleflight_coalesced"] = 1
                        events.append(TraceEvent(name="reuse.singleflight_hit", at_ns=time.perf_counter_ns()))
                        first_data_ns: int | None = None
                        try:
                            first_data_ns, cached_bytes = self._send_cached_response(request_id, coalesced, coalesced=True)
                        except (BrokenPipeError, ConnectionResetError, OSError) as exc:
                            labels["error"] = f"client_disconnected: {exc}"[:300]
                            counters["failed"] = 1
                        finished_ns = time.perf_counter_ns()
                        if first_data_ns is not None:
                            events.append(TraceEvent(name="response.first_byte", at_ns=first_data_ns))
                            counters["ttft_ms"] = (first_data_ns - started_ns) / 1_000_000.0
                        counters["response_bytes"] = cached_bytes if 'cached_bytes' in locals() else len(coalesced.body)
                        counters["total_ms"] = (finished_ns - started_ns) / 1_000_000.0
                        events.append(TraceEvent(name="request.completed", at_ns=finished_ns))
                        self._save_trace(request_id, wall_time, events, counters, labels)
                        return
                labels["singleflight"] = "wait_miss" if completed else "timeout"

        backend_started_ns = time.perf_counter_ns()
        events.append(TraceEvent(name="backend.started", at_ns=backend_started_ns))

        connection: http.client.HTTPConnection | None = None
        response_bytes = 0
        first_data_ns: int | None = None
        backend_status: int | None = None
        error: str | None = None
        cache_payload: bytes | None = None
        cache_headers: tuple[tuple[str, str], ...] = ()
        stream_response = False
        backend_reason: str | None = None

        try:
            connection = self._open_backend_connection()
            connection.request(
                self.command,
                self.path,
                body=compiled_body if compiled_body else None,
                headers=self._backend_headers(len(compiled_body)),
            )
            backend_response = connection.getresponse()
            backend_status = backend_response.status
            backend_reason = backend_response.reason
            labels["backend_status"] = str(backend_status)
            labels["response_status"] = str(backend_status)
            headers_ns = time.perf_counter_ns()
            events.append(TraceEvent(name="backend.headers", at_ns=headers_ns))

            content_type_out = backend_response.getheader("content-type", "")
            is_event_stream = "text/event-stream" in content_type_out.lower()
            stream_response = stream_requested or is_event_stream
            cache_headers = self._forward_response_headers(backend_response)

            self.send_response(backend_response.status, backend_response.reason)
            self.send_header("x-inference-fabric-request-id", request_id)
            self.send_header("x-inference-fabric-cache", "MISS")
            for key, value in cache_headers:
                self.send_header(key, value)

            if stream_response:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                response_bytes, first_data_ns, cache_payload = self._stream_response(
                    backend_response,
                    capture_limit=self.fabric_gateway.config.exact_cache_max_response_bytes,
                )
                self._maybe_store_response(
                    eligible=response_store_eligible,
                    reuse_store_enabled=reuse.store_enabled,
                    identity_hash=identity_hash,
                    config_hash=config_hash,
                    scope_key=reuse.scope_key,
                    status=backend_status,
                    reason=backend_reason,
                    headers=cache_headers,
                    body=cache_payload,
                    stream=True,
                    response_bytes=response_bytes,
                    model=model,
                    lexical_signature=lexical_signature,
                    context_hash=basis_context_hash,
                    labels=labels,
                    events=events,
                )
                self._write_chunk(b"")
            else:
                payload = backend_response.read()
                response_bytes = len(payload)
                cache_payload = (
                    payload
                    if response_bytes <= self.fabric_gateway.config.exact_cache_max_response_bytes
                    else None
                )
                self._maybe_store_response(
                    eligible=response_store_eligible,
                    reuse_store_enabled=reuse.store_enabled,
                    identity_hash=identity_hash,
                    config_hash=config_hash,
                    scope_key=reuse.scope_key,
                    status=backend_status,
                    reason=backend_reason,
                    headers=cache_headers,
                    body=cache_payload,
                    stream=False,
                    response_bytes=response_bytes,
                    model=model,
                    lexical_signature=lexical_signature,
                    context_hash=basis_context_hash,
                    labels=labels,
                    events=events,
                )
                if payload:
                    first_data_ns = time.perf_counter_ns()
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                if payload:
                    self.wfile.write(payload)
                    self.wfile.flush()

        except (BrokenPipeError, ConnectionResetError) as exc:
            error = f"client_disconnected: {exc}"
            labels["error"] = error[:300]
        except (OSError, http.client.HTTPException, TimeoutError) as exc:
            error = str(exc)
            labels["error"] = error[:300]
            if not self.wfile.closed:
                try:
                    self._send_json(502, {"error": {"type": "backend_error", "message": error}})
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
        finally:
            if connection is not None:
                connection.close()
            if flight_leader and flight_key is not None and flight is not None:
                self.fabric_gateway.singleflight.release(flight_key, flight)
            finished_ns = time.perf_counter_ns()
            if first_data_ns is not None:
                events.append(TraceEvent(name="response.first_byte", at_ns=first_data_ns))
                counters["ttft_ms"] = (first_data_ns - started_ns) / 1_000_000.0
                counters["backend_ttft_ms"] = (first_data_ns - backend_started_ns) / 1_000_000.0
            events.append(TraceEvent(name="request.completed", at_ns=finished_ns))
            counters["total_ms"] = (finished_ns - started_ns) / 1_000_000.0
            counters["gateway_pre_backend_ms"] = (backend_started_ns - started_ns) / 1_000_000.0
            counters["backend_path_ms"] = (finished_ns - backend_started_ns) / 1_000_000.0
            counters["response_bytes"] = response_bytes
            if backend_status is not None:
                counters["backend_status"] = backend_status
            if error is not None:
                counters["failed"] = 1
            self._save_trace(request_id, wall_time, events, counters, labels)

    def _maybe_store_response(
        self,
        *,
        eligible: bool,
        reuse_store_enabled: bool,
        identity_hash: str | None,
        config_hash: str | None,
        scope_key: str,
        status: int | None,
        reason: str | None,
        headers: tuple[tuple[str, str], ...],
        body: bytes | None,
        stream: bool,
        response_bytes: int,
        model: str | None,
        lexical_signature: Any,
        context_hash: str | None,
        labels: dict[str, str],
        events: list[TraceEvent],
    ) -> None:
        if not (
            eligible
            and reuse_store_enabled
            and identity_hash
            and config_hash
            and body is not None
            and status is not None
            and response_cacheable(
                status=status,
                response_bytes=response_bytes,
                max_response_bytes=self.fabric_gateway.config.exact_cache_max_response_bytes,
                error=None,
            )
        ):
            return
        try:
            self.fabric_gateway.exact_cache.store(
                computation_id=f"exact:{uuid.uuid4().hex}",
                identity_hash=identity_hash,
                scope_key=scope_key,
                config_hash=config_hash,
                status=status,
                reason=reason,
                headers=headers,
                body=body,
                stream=stream,
                metadata={
                    "path": self.path,
                    "model": model or "",
                    "lexical_indexed": lexical_signature is not None,
                    "context_hash": context_hash or "",
                },
                lexical_signature=lexical_signature,
            )
            labels["cache_store"] = "stored"
            events.append(TraceEvent(name="reuse.stored", at_ns=time.perf_counter_ns()))
        except Exception as exc:
            labels["cache_store"] = "error"
            labels["cache_error"] = str(exc)[:300]

    def _send_cached_response(self, request_id: str, cached: Any, *, coalesced: bool = False) -> tuple[int | None, int]:
        cache_state = "COALESCED" if coalesced else "HIT"
        body = _fresh_cached_body(cached, request_id=request_id)
        self.send_response(cached.status, cached.reason)
        self.send_header("x-inference-fabric-request-id", request_id)
        self.send_header("x-inference-fabric-cache", cache_state)
        self.send_header("x-inference-fabric-source-computation", cached.computation_id)
        self.send_header("x-inference-fabric-source-created", cached.created_at)
        if coalesced:
            self.send_header("x-inference-fabric-coalesced", "true")
        for key, value in cached.headers:
            lower = key.lower()
            if lower in _HOP_BY_HOP or lower in {"content-length", "server", "date"}:
                continue
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not body:
            return None, 0
        first_data_ns = time.perf_counter_ns()
        self.wfile.write(body)
        self.wfile.flush()
        return first_data_ns, len(body)


    def _save_trace(
        self,
        request_id: str,
        wall_time: str,
        events: list[TraceEvent],
        counters: dict[str, int | float],
        labels: dict[str, str],
    ) -> None:
        trace = RequestTrace(
            request_id=request_id,
            events=tuple(events),
            counters=counters,
            labels=labels,
        )
        try:
            self.fabric_gateway.database.save_trace(trace, created_at=wall_time)
        except Exception as exc:
            print(f"[fabric] trace save failed for {request_id}: {exc}", file=sys.stderr)

    def _read_request_body(self) -> bytes | None:
        transfer_encoding = self.headers.get("transfer-encoding")
        if transfer_encoding and transfer_encoding.lower() != "identity":
            self._send_json(
                501,
                {"error": {"type": "unsupported_request", "message": "chunked client requests are not supported yet"}},
            )
            return None
        raw_length = self.headers.get("content-length")
        if not raw_length:
            return b""
        try:
            length = int(raw_length)
        except ValueError:
            self._send_json(400, {"error": {"type": "invalid_request", "message": "invalid Content-Length"}})
            return None
        if length < 0:
            self._send_json(400, {"error": {"type": "invalid_request", "message": "invalid Content-Length"}})
            return None
        return self.rfile.read(length)

    def _open_backend_connection(self) -> http.client.HTTPConnection:
        parsed = urlsplit(self.fabric_gateway.backend_url)
        if parsed.scheme == "https":
            return http.client.HTTPSConnection(
                parsed.hostname,
                parsed.port or 443,
                timeout=self.fabric_gateway.config.timeout,
            )
        return http.client.HTTPConnection(
            parsed.hostname,
            parsed.port or 80,
            timeout=self.fabric_gateway.config.timeout,
        )

    def _backend_headers(self, body_length: int) -> dict[str, str]:
        parsed = urlsplit(self.fabric_gateway.backend_url)
        headers: dict[str, str] = {}
        for key, value in self.headers.items():
            lower = key.lower()
            if lower in _HOP_BY_HOP or lower in {"host", "content-length"}:
                continue
            if lower == "x-request-id" or lower.startswith("x-inference-fabric-"):
                continue
            headers[key] = value
        headers["Host"] = parsed.netloc
        if body_length:
            headers["Content-Length"] = str(body_length)
        return headers

    def _identity_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {}
        for key, value in self.headers.items():
            lower = key.lower()
            if lower in _IDENTITY_HEADER_EXCLUDE or lower.startswith("x-inference-fabric-"):
                continue
            headers[lower] = value
        return headers

    def _forward_response_headers(self, response: http.client.HTTPResponse) -> tuple[tuple[str, str], ...]:
        kept: list[tuple[str, str]] = []
        for key, value in response.getheaders():
            lower = key.lower()
            if lower in _HOP_BY_HOP or lower in {"content-length", "server", "date"}:
                continue
            kept.append((key, value))
        return tuple(kept)

    def _stream_response(
        self,
        response: http.client.HTTPResponse,
        *,
        capture_limit: int,
    ) -> tuple[int, int | None, bytes | None]:
        total = 0
        first_data_ns: int | None = None
        content_type = response.getheader("content-type", "").lower()
        line_mode = "text/event-stream" in content_type
        captured: bytearray | None = bytearray()

        while True:
            chunk = response.readline() if line_mode else response.read1(64 * 1024)
            if not chunk:
                break
            if first_data_ns is None and _is_meaningful_stream_data(chunk, line_mode=line_mode):
                first_data_ns = time.perf_counter_ns()
            total += len(chunk)
            if captured is not None:
                if len(captured) + len(chunk) <= capture_limit:
                    captured.extend(chunk)
                else:
                    captured = None
            self._write_chunk(chunk)
        return total, first_data_ns, bytes(captured) if captured is not None else None

    def _write_chunk(self, data: bytes) -> None:
        if data:
            self.wfile.write(f"{len(data):X}\r\n".encode("ascii"))
            self.wfile.write(data)
            self.wfile.write(b"\r\n")
        else:
            self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.wfile.flush()
        self.close_connection = True


def _truthy_header(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes", "on", "enable", "enabled"}


def _fresh_cached_body(cached: Any, *, request_id: str) -> bytes:
    """Refresh request-envelope metadata without changing assistant content."""
    content_type = ""
    for key, value in cached.headers:
        if key.lower() == "content-type":
            content_type = value.lower()
            break
    fresh_id = f"chatcmpl-fabric-{request_id.removeprefix('req_')[:24]}"
    created = int(time.time())
    if cached.stream or "text/event-stream" in content_type:
        return _fresh_cached_sse(cached.body, fresh_id=fresh_id, created=created)
    if "json" not in content_type and not cached.body.lstrip().startswith((b"{", b"[")):
        return cached.body
    try:
        payload = json.loads(cached.body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return cached.body
    if not isinstance(payload, dict):
        return cached.body
    _refresh_response_payload(payload, fresh_id=fresh_id, created=created)
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _fresh_cached_sse(body: bytes, *, fresh_id: str, created: int) -> bytes:
    out: list[bytes] = []
    for line in body.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped.startswith(b"data:"):
            out.append(line)
            continue
        data = stripped[5:].strip()
        if not data or data == b"[DONE]":
            out.append(line)
            continue
        try:
            payload = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            out.append(line)
            continue
        if not isinstance(payload, dict):
            out.append(line)
            continue
        _refresh_response_payload(payload, fresh_id=fresh_id, created=created)
        ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
        out.append(b"data: " + json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + ending)
    return b"".join(out)


def _refresh_response_payload(payload: dict[str, Any], *, fresh_id: str, created: int) -> None:
    if "id" in payload:
        payload["id"] = fresh_id
    if "created" in payload:
        payload["created"] = created
    # Backend timings describe the original inference and are false if replayed
    # as current-request work. The source computation remains available via
    # response headers and Fabric traces.
    payload.pop("timings", None)


def _inspect_request(body: bytes, content_type: str | None) -> tuple[bool, str | None]:
    if not body or not content_type or "application/json" not in content_type.lower():
        return False, None
    try:
        payload = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False, None
    if not isinstance(payload, dict):
        return False, None
    stream = payload.get("stream") is True
    model = payload.get("model") if isinstance(payload.get("model"), str) else None
    return stream, model


def _is_meaningful_stream_data(chunk: bytes, *, line_mode: bool) -> bool:
    if not chunk:
        return False
    if not line_mode:
        return bool(chunk.strip())
    stripped = chunk.strip()
    if not stripped or stripped.startswith(b":"):
        return False
    if stripped.startswith(b"data:"):
        data = stripped[5:].strip()
        return bool(data and data != b"[DONE]")
    return True
