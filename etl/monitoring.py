"""Мониторинг RSS-памяти процесса."""
from __future__ import annotations
import threading
import time
import psutil


class MemoryMonitor:
    def __init__(self, interval: float = 0.25):
        self.interval = interval
        self.process = psutil.Process()
        self.peak_rss_bytes = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample(self):
        while not self._stop.is_set():
            try:
                self.peak_rss_bytes = max(self.peak_rss_bytes, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self.peak_rss_bytes = self.process.memory_info().rss
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        try:
            self.peak_rss_bytes = max(self.peak_rss_bytes, self.process.memory_info().rss)
        except psutil.Error:
            pass
        return self.peak_rss_bytes / (1024 ** 2)
