"""CUDA/RAM telemetry, bounded concurrency gating, and observable device fallback control."""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
import ctypes.wintypes
import os
import threading
from typing import Any, Dict, Iterator, Optional, Tuple

import torch


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.wintypes.DWORD),
        ("PageFaultCount", ctypes.wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.wintypes.DWORD),
        ("dwMemoryLoad", ctypes.wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_process_and_system_memory() -> Dict[str, Any]:
    """Read current process RAM RSS and CUDA VRAM allocation cleanly on Windows/POSIX."""
    info: Dict[str, Any] = {
        "process_rss_mib": None,
        "process_peak_rss_mib": None,
        "system_total_ram_mib": None,
        "system_avail_ram_mib": None,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_allocated_mib": 0.0,
        "cuda_reserved_mib": 0.0,
        "cuda_free_mib": 0.0,
        "cuda_total_mib": 0.0,
    }
    if os.name == "nt":
        try:
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.wintypes.HANDLE,
                ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
                ctypes.wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.wintypes.BOOL
            k32.GlobalMemoryStatusEx.argtypes = [ctypes.POINTER(_MEMORYSTATUSEX)]
            k32.GlobalMemoryStatusEx.restype = ctypes.wintypes.BOOL

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                info["process_rss_mib"] = round(pmc.WorkingSetSize / (1024**2), 2)
                info["process_peak_rss_mib"] = round(pmc.PeakWorkingSetSize / (1024**2), 2)

            ms = _MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if k32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                info["system_total_ram_mib"] = round(ms.ullTotalPhys / (1024**2), 2)
                info["system_avail_ram_mib"] = round(ms.ullAvailPhys / (1024**2), 2)
        except Exception:
            pass

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        info["cuda_allocated_mib"] = round(torch.cuda.memory_allocated(0) / (1024**2), 2)
        info["cuda_reserved_mib"] = round(torch.cuda.memory_reserved(0) / (1024**2), 2)
        info["cuda_free_mib"] = round(free_b / (1024**2), 2)
        info["cuda_total_mib"] = round(total_b / (1024**2), 2)

    return info


class ResourceManager:
    """Manages bounded concurrent inference, device guards, and observable fallback events."""

    def __init__(
        self,
        max_concurrent_requests: int = 4,
        min_cuda_free_mib: float = 700.0,
    ) -> None:
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be >= 1")
        self.max_concurrent_requests = int(max_concurrent_requests)
        self.min_cuda_free_mib = float(min_cuda_free_mib)
        self._semaphore = threading.BoundedSemaphore(self.max_concurrent_requests)
        self._gpu_exec_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._active_requests = 0
        self._peak_active_requests = 0

    @contextmanager
    def acquire_request_slot(self, timeout_s: float = 30.0) -> Iterator[None]:
        """Acquire a bounded concurrency slot cleanly preventing thread explosion under load."""
        acquired = self._semaphore.acquire(timeout=timeout_s)
        if not acquired:
            raise TimeoutError(
                f"Engine concurrency limit reached ({self.max_concurrent_requests} active requests)."
            )
        with self._stats_lock:
            self._active_requests += 1
            if self._active_requests > self._peak_active_requests:
                self._peak_active_requests = self._active_requests
        try:
            yield
        finally:
            with self._stats_lock:
                self._active_requests -= 1
            self._semaphore.release()

    @contextmanager
    def inference_execution_guard(self, uses_gpu: bool) -> Iterator[None]:
        """Serialize GPU forward passes safely when concurrent requests target a single CUDA card."""
        if uses_gpu:
            with self._gpu_exec_lock:
                yield
        else:
            yield

    def resolve_device(
        self,
        requested_device: str,
        component_name: str,
    ) -> Tuple[str, Optional[Dict[str, str]]]:
        """Resolve execution device cleanly, always returning explicit fallback event metadata."""
        if requested_device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Unsupported device {requested_device!r}; expected 'auto', 'cpu', or 'cuda'.")
        if requested_device == "cpu":
            return "cpu", None
        if not torch.cuda.is_available():
            if requested_device == "cuda":
                raise RuntimeError(f"CUDA requested for {component_name}, but torch.cuda.is_available() is False.")
            return "cpu", {
                "component": component_name,
                "from": "cuda",
                "to": "cpu",
                "reason": "CUDA unavailable; loaded explicitly on CPU.",
            }
        free_b, _ = torch.cuda.mem_get_info(0)
        free_mib = free_b / (1024**2)
        if free_mib < self.min_cuda_free_mib:
            if requested_device == "cuda":
                raise RuntimeError(
                    f"Insufficient free CUDA VRAM ({free_mib:.1f} MiB < {self.min_cuda_free_mib:.1f} MiB) for {component_name}."
                )
            return "cpu", {
                "component": component_name,
                "from": "cuda",
                "to": "cpu",
                "reason": f"Low free CUDA VRAM ({free_mib:.1f} MiB < {self.min_cuda_free_mib:.1f} MiB); explicit CPU fallback.",
            }
        return "cuda", None

    def snapshot(self) -> Dict[str, Any]:
        """Return live memory and concurrency telemetry."""
        with self._stats_lock:
            active = self._active_requests
            peak = self._peak_active_requests
        snap = get_process_and_system_memory()
        snap["active_requests"] = active
        snap["peak_active_requests"] = peak
        snap["max_concurrent_requests"] = self.max_concurrent_requests
        return snap
