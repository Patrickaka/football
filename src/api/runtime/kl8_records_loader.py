"""Bounded, single-flight record page reads outside HTTP/request worker pools."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import threading
import time


class RecordsPageLoader:
    def __init__(self, *, capacity=16, ttl=5.0):
        self.capacity, self.ttl = capacity, ttl
        self._lock = threading.Lock()
        self._pages = OrderedDict()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='kl8-records')

    def read(self, key, compute):
        now = time.monotonic()
        with self._lock:
            entry = self._pages.get(key)
            if entry and entry['finished'] is not None and now - entry['finished'] >= self.ttl:
                del self._pages[key]
                entry = None
            if entry is None:
                if len(self._pages) >= self.capacity:
                    removable = next((k for k, value in self._pages.items()
                                      if value['finished'] is not None), None)
                    if removable is None:
                        return {'error': '预测记录读取队列已满，请稍后重试'}
                    del self._pages[removable]
                entry = {'finished': None, 'payload': None}
                self._pages[key] = entry
                try:
                    self._executor.submit(self._load, entry, compute)
                except Exception:
                    del self._pages[key]
                    return {'error': '预测记录读取任务未能启动，请稍后重试'}
            self._pages.move_to_end(key)
            if entry['finished'] is None:
                return {'status': 'loading', 'retry_after_ms': 1000}
            return deepcopy(entry['payload'])

    def _load(self, entry, compute):
        try:
            payload = compute()
        except Exception:
            payload = {'error': '预测记录读取失败，请稍后重试'}
        with self._lock:
            entry['payload'] = payload
            entry['finished'] = time.monotonic()


pages = RecordsPageLoader()
