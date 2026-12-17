"""app.concurrency: the CPU bulkhead and the thread-pool sizing."""

import dataclasses
import threading
import time

import anyio
import anyio.to_thread
import pytest
from fastapi import HTTPException

from app import concurrency


def _with(monkeypatch, **overrides):
    monkeypatch.setattr(concurrency, "settings", dataclasses.replace(concurrency.settings, **overrides))
    concurrency._semaphore = None  # rebuilt at the new size on next use


def test_bulkhead_never_runs_more_than_the_configured_slots(monkeypatch):
    _with(monkeypatch, cpu_concurrency=2, cpu_bulkhead_timeout_s=10.0)
    active = 0
    peak = 0
    lock = threading.Lock()

    def work():
        nonlocal active, peak
        with concurrency.cpu_bulkhead("test"):
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with lock:
                active -= 1

    threads = [threading.Thread(target=work) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak == 2


def test_a_request_that_cannot_get_a_slot_in_time_is_shed_with_503(monkeypatch):
    _with(monkeypatch, cpu_concurrency=1, cpu_bulkhead_timeout_s=0.05)
    holding = threading.Event()
    release = threading.Event()

    def hold():
        with concurrency.cpu_bulkhead("test"):
            holding.set()
            release.wait(5)

    holder = threading.Thread(target=hold)
    holder.start()
    assert holding.wait(2)
    shed_before = concurrency.CPU_BULKHEAD_SHED.labels(stage="test")._value.get()

    with pytest.raises(HTTPException) as excinfo:
        with concurrency.cpu_bulkhead("test"):
            pytest.fail("should not have been admitted")

    release.set()
    holder.join()
    assert excinfo.value.status_code == 503
    assert excinfo.value.headers["Retry-After"] == "2"
    assert concurrency.CPU_BULKHEAD_SHED.labels(stage="test")._value.get() == shed_before + 1


def test_the_slot_is_released_when_the_block_raises(monkeypatch):
    _with(monkeypatch, cpu_concurrency=1, cpu_bulkhead_timeout_s=0.5)
    with pytest.raises(ValueError):
        with concurrency.cpu_bulkhead("test"):
            raise ValueError("inference blew up")
    with concurrency.cpu_bulkhead("test"):  # would raise 503 if the slot leaked
        pass


def test_zero_concurrency_means_one_slot_per_cpu_core(monkeypatch):
    _with(monkeypatch, cpu_concurrency=0)
    monkeypatch.setattr(concurrency.os, "cpu_count", lambda: 6)
    assert concurrency.cpu_slots() == 6


def test_configure_threadpool_resizes_the_pool_blocking_endpoints_run_in(monkeypatch):
    _with(monkeypatch, api_threadpool_size=77)

    async def main():
        size = concurrency.configure_threadpool()
        return size, anyio.to_thread.current_default_thread_limiter().total_tokens

    assert anyio.run(main) == (77, 77)


def test_threadpool_size_zero_keeps_the_library_default(monkeypatch):
    _with(monkeypatch, api_threadpool_size=0)

    async def main():
        return concurrency.configure_threadpool()

    assert anyio.run(main) is None
