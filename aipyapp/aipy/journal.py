#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
AppendOnlyJournal — 通用追加写入日志。

将结构化数据实时追加写入独立的 JSON Lines (.journal) 文件，
支持文件锁保护、可配置 fsync 频率、批量写入和可选的异步后台写入。

适用于 events、messages、tool_calls 等任何需要实时持久化的追加数据。
"""

from __future__ import annotations

import json
import os
import time
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

from loguru import logger

# fcntl only on Unix; Windows uses msvcrt for file locking
msvcrt = None
try:
    import fcntl
except ImportError:
    fcntl = None
    try:
        import msvcrt
    except ImportError:
        pass


class AppendOnlyJournal:
    """
    通用追加写入日志。

    将 dict 数据实时追加写入 JSON Lines 文件，支持：
    - 文件锁保护（fcntl.flock / msvcrt.locking）
    - 可配置 fsync 频率（平衡性能与崩溃安全性）
    - 批量写入（多个记录合并一次写入）
    - 可选的异步后台写入（不阻塞调用方）
    - 文件大小阈值告警

    Args:
        path: journal 文件路径（如 /path/to/events.journal）
        flush_interval: fsync 间隔秒数，0 表示每次写入都 fsync
        batch_size: 批量写入的缓冲区大小，<=1 表示立即写入
        max_size_bytes: 文件大小告警阈值（字节），0 表示不告警
        async_write: 是否使用后台线程异步写入
    """

    def __init__(
        self,
        path: str | Path,
        *,
        flush_interval: int = 1,
        batch_size: int = 1,
        max_size_bytes: int = 0,
        async_write: bool = False,
    ):
        self.path = Path(path)
        self._flush_interval = flush_interval
        self._batch_size = max(batch_size, 1)
        self._max_size_bytes = max_size_bytes
        self._async_write = async_write

        self._fd: Any = None  # BinaryIO | None
        self._count = 0
        self._last_flush = 0.0
        self._closed = False

        # 批量写入缓冲区
        self._batch_buffer: list[bytes] = []
        self._batch_lock = threading.Lock()

        # 异步写入线程
        self._async_thread: threading.Thread | None = None
        self._async_queue: list[bytes] = []
        self._async_event = threading.Event()
        self._async_stop = threading.Event()

    # ---- 文件生命周期 ----

    def open(self) -> None:
        """打开文件用于追加写入。"""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = open(self.path, "ab")  # binary append mode
        self._count = 0
        self._last_flush = time.time()

        if self._async_write and not self._async_thread:
            self._start_async_worker()

    def close(self) -> None:
        """关闭文件描述符，确保所有数据已写入。"""
        self._closed = True
        self._stop_async_worker()
        self._flush_batch(force=True)
        if self._fd:
            try:
                self._fd.close()
            except Exception:
                pass
            self._fd = None

    def clear(self) -> None:
        """清空 journal 文件（关闭后删除，重置计数器）。"""
        self.close()
        try:
            if self.path.exists():
                self.path.unlink()
        except Exception as e:
            logger.warning(f"Failed to clear journal {self.path}: {e}")
        # Also clean up the lock file
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        try:
            if lock_path.exists():
                lock_path.unlink()
        except Exception as e:
            logger.warning(f"Failed to clear journal lock {lock_path}: {e}")
        self._count = 0
        self._closed = False

    # ---- 写入 ----

    def append(self, data: dict) -> None:
        """追加写入一条记录。"""
        if self._closed:
            logger.warning(f"Journal {self.path} is closed, skipping append")
            return

        if self._fd is None:
            self.open()

        line = json.dumps(data, ensure_ascii=False, default=str) + "\n"
        encoded = line.encode("utf-8")

        if self._async_write:
            # 异步模式：放入队列，由后台线程写入
            self._async_queue.append(encoded)
            self._async_event.set()
            return

        if self._batch_size > 1:
            # 批量模式：先缓冲
            with self._batch_lock:
                self._batch_buffer.append(encoded)
                if len(self._batch_buffer) >= self._batch_size:
                    self._flush_batch(force=True)
            return

        # 立即写入
        self._write_one(encoded)

    def _write_one(self, encoded: bytes) -> None:
        """写入单条记录（带文件锁和可配置 fsync）。"""
        if self._fd is None:
            return

        with self._file_lock():
            self._fd.write(encoded)
            self._fd.flush()
            now = time.time()
            if self._flush_interval <= 0 or (now - self._last_flush >= self._flush_interval):
                os.fsync(self._fd.fileno())
                self._last_flush = now
        self._count += 1

        # 文件大小告警
        if self._max_size_bytes > 0 and self._count % 100 == 0:
            try:
                size = self.path.stat().st_size
                if size > self._max_size_bytes:
                    logger.warning(
                        f"Journal {self.path} size {size} bytes exceeds threshold "
                        f"{self._max_size_bytes} bytes ({self._count} records)"
                    )
            except OSError:
                pass

    def _flush_batch(self, *, force: bool = False) -> None:
        """将缓冲区中的记录批量写入文件。"""
        with self._batch_lock:
            if not self._batch_buffer:
                return
            batch = self._batch_buffer
            self._batch_buffer = []

        if not batch or self._fd is None:
            return

        with self._file_lock():
            for encoded in batch:
                self._fd.write(encoded)
            now = time.time()
            if force or self._flush_interval <= 0 or (now - self._last_flush >= self._flush_interval):
                self._fd.flush()
                os.fsync(self._fd.fileno())
                self._last_flush = now
        self._count += len(batch)

    # ---- 读取 ----

    def read_all(self) -> list[dict]:
        """读取 journal 中所有记录。"""
        if not self.path.exists():
            return []
        records: list[dict] = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        except Exception as e:
            logger.warning(f"Failed to read journal {self.path}: {e}")
        return records

    def read_from(self, offset: int) -> list[dict]:
        """从指定行号开始读取（支持断点续传）。"""
        if not self.path.exists():
            return []
        records: list[dict] = []
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i < offset:
                        continue
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))
        except Exception as e:
            logger.warning(f"Failed to read journal from offset {offset}: {e}")
        return records

    # ---- 查询 ----

    @property
    def count(self) -> int:
        """已写入的记录数。"""
        return self._count

    @property
    def size(self) -> int:
        """journal 文件当前大小（字节）。"""
        try:
            return self.path.stat().st_size if self.path.exists() else 0
        except OSError:
            return 0

    # ---- 异步写入 ----

    def _start_async_worker(self) -> None:
        """启动后台异步写入线程。"""
        self._async_stop.clear()
        self._async_thread = threading.Thread(
            target=self._async_worker_loop,
            name=f"journal-writer-{self.path.name}",
            daemon=True,
        )
        self._async_thread.start()

    def _stop_async_worker(self) -> None:
        """停止后台异步写入线程。"""
        if self._async_thread and self._async_thread.is_alive():
            self._async_stop.set()
            self._async_event.set()  # 唤醒线程
            self._async_thread.join(timeout=5)
            self._async_thread = None

    def _async_worker_loop(self) -> None:
        """后台异步写入线程主循环。"""
        while not self._async_stop.is_set():
            self._async_event.wait(timeout=1.0)
            self._async_event.clear()

            # 取出队列中的所有数据
            queue = self._async_queue
            self._async_queue = []
            if not queue:
                continue

            # 批量写入
            if self._fd is None:
                continue
            with self._file_lock():
                for encoded in queue:
                    self._fd.write(encoded)
                now = time.time()
                if self._flush_interval <= 0 or (now - self._last_flush >= self._flush_interval):
                    self._fd.flush()
                    os.fsync(self._fd.fileno())
                    self._last_flush = now
            self._count += len(queue)

    # ---- 文件锁 ----

    @contextmanager
    def _file_lock(self):
        """文件锁保护（跨进程排他锁）。

        参考 memory.py 的 fcntl.flock 实现。
        """
        lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        if fcntl is None and msvcrt is None:
            yield
            return

        if msvcrt and (not lock_path.exists() or lock_path.stat().st_size == 0):
            lock_path.write_text(" ", encoding="utf-8")

        fd = open(lock_path, "r+" if msvcrt else "a+")
        try:
            if fcntl:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                fd.seek(0)
                msvcrt.locking(fd.fileno(), msvcrt.LK_LOCK, 1)
            yield
        finally:
            if fcntl:
                fcntl.flock(fd, fcntl.LOCK_UN)
            elif msvcrt:
                try:
                    fd.seek(0)
                    msvcrt.locking(fd.fileno(), msvcrt.LK_UNLCK, 1)
                except (OSError, IOError):
                    pass
            fd.close()

    # ---- 上下文管理器 ----

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
