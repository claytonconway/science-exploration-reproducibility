#!/usr/bin/env python3
"""In-process wall-clock stage watchdog, thread caps, and bounded HTTP helpers.

Prevents silent 100%-CPU hangs inside SymPy symbolic integration/simplification,
unbounded Monte Carlo loops, BLAS thread storms, and hung external API sockets.
"""

from __future__ import annotations

import contextlib
import os
import resource
import signal
import time
from collections.abc import Iterator
from typing import Any

import requests


DEFAULT_HTTP_TIMEOUT: tuple[float, float] = (5.0, 25.0)


class StageTimeoutError(TimeoutError):
    """Raised when a guarded computation stage exceeds its wall-clock budget."""


def enforce_thread_caps(max_threads: int = 2, soft_mem_gb: float | None = None) -> None:
    """Pin BLAS/OpenMP environment variables and optional RLIMIT_AS soft ceiling."""
    val = str(max(1, int(max_threads)))
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ.setdefault(key, val)

    if soft_mem_gb is not None and soft_mem_gb > 0:
        limit_bytes = int(soft_mem_gb * (1024**3))
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_AS)
            new_soft = limit_bytes if (hard == resource.RLIM_INFINITY or limit_bytes <= hard) else hard
            if soft == resource.RLIM_INFINITY or new_soft < soft:
                resource.setrlimit(resource.RLIMIT_AS, (new_soft, hard))
        except (ValueError, OSError):
            # macOS kernels may reject RLIMIT_AS adjustments; fail gracefully.
            pass


@contextlib.contextmanager
def stage_timeout(seconds: float, label: str = "stage") -> Iterator[None]:
    """Raise StageTimeoutError with a full Python traceback if block exceeds `seconds`."""
    sec_int = max(1, int(round(seconds)))

    def _handler(signum: int, frame: Any) -> None:
        raise StageTimeoutError(f"Stage {label!r} exceeded {sec_int}s wall-clock watchdog ceiling.")

    old_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handler)
    signal.setitimer(signal.ITIMER_REAL, float(seconds))
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)


def bounded_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[float, float] = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = 2,
    backoff_s: float = 1.5,
) -> requests.Response:
    """Execute an HTTP GET with mandatory connect/read timeouts and fast 429 fail-closed cap."""
    last_exc: Exception | None = None
    req_headers = {"User-Agent": "science-exploration/2.0 (reproducible-research)"}
    if headers:
        req_headers.update(headers)

    for attempt in range(max_retries + 1):
        try:
            resp = requests.get(url, params=params, headers=req_headers, timeout=timeout)
            if resp.status_code == 429:
                if attempt >= max_retries:
                    resp.raise_for_status()
                time.sleep(backoff_s * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(backoff_s * (attempt + 1))

    assert last_exc is not None
    raise last_exc


def bounded_post(
    url: str,
    *,
    data: Any = None,
    json_body: Any = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[float, float] = DEFAULT_HTTP_TIMEOUT,
    max_retries: int = 2,
    backoff_s: float = 1.5,
) -> requests.Response:
    """Execute an HTTP POST with mandatory connect/read timeouts and bounded retries."""
    last_exc: Exception | None = None
    req_headers = {"User-Agent": "science-exploration/2.0 (reproducible-research)"}
    if headers:
        req_headers.update(headers)

    for attempt in range(max_retries + 1):
        try:
            resp = requests.post(
                url,
                data=data,
                json=json_body,
                headers=req_headers,
                timeout=timeout,
            )
            if resp.status_code == 429 and attempt < max_retries:
                time.sleep(backoff_s * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(backoff_s * (attempt + 1))

    assert last_exc is not None
    raise last_exc
