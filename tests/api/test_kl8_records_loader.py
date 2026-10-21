"""Slow archives must not hold an HTTP request or spawn duplicate reads."""
import threading
import time
from unittest.mock import patch

from src.api.runtime.kl8_records_loader import RecordsPageLoader


def completed(loader, key, compute):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        result = loader.read(key, compute)
        if result.get('status') != 'loading':
            return result
        threading.Event().wait(.005)
    raise AssertionError('background read did not finish')


def test_blocked_reader_returns_loading_and_duplicate_polls_share_one_job():
    loader = RecordsPageLoader(capacity=1)
    entered, release = threading.Event(), threading.Event()
    calls = []

    def slow():
        calls.append(1)
        entered.set()
        assert release.wait(3)
        return {'result': {'records': [{'target_issue': '2026250'}]}}

    try:
        assert loader.read((1, 8), slow)['status'] == 'loading'
        assert entered.wait(1)
        for _ in range(20):
            assert loader.read((1, 8), slow)['status'] == 'loading'
        assert calls == [1]
        assert 'error' in loader.read((2, 8), slow)
        release.set()
        result = completed(loader, (1, 8), slow)
        result['result']['records'].clear()
        assert len(loader.read((1, 8), slow)['result']['records']) == 1
    finally:
        release.set()
        loader._executor.shutdown(wait=True)


def test_failure_is_reported_and_completed_pages_expire_or_can_be_evicted():
    loader = RecordsPageLoader(capacity=1)
    try:
        def fail():
            raise OSError('not available')
        assert 'error' in completed(loader, 1, fail)
        assert completed(loader, 2, lambda: {'result': {'count': 2}})['result']['count'] == 2
        with patch('src.api.runtime.kl8_records_loader.time.monotonic', return_value=time.monotonic() + 10):
            assert loader.read(2, lambda: {'result': {'count': 3}})['status'] == 'loading'
        assert completed(loader, 2, lambda: None)['result']['count'] == 3
    finally:
        loader._executor.shutdown(wait=True)


def test_async_route_does_not_use_shared_blocking_pool():
    import asyncio
    from src.api.routers import kl8 as router
    with patch.object(router, 'run_blocking', side_effect=AssertionError('shared pool used')), \
         patch.object(router.service, 'kl8_records_async_payload', return_value={'status': 'loading'}) as read:
        params = {'async': ['1'], 'page': ['2'], 'page_size': ['8']}
        assert asyncio.run(router.records(params)) == {'status': 'loading'}
        read.assert_called_once_with(params)
