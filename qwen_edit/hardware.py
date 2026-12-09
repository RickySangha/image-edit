"""Read the Mac's memory, chip and GPU wired-memory limit, and pick a RAM tier."""

from __future__ import annotations

import platform
import subprocess
from dataclasses import dataclass

GB = 1024**3


def _sysctl(name: str) -> str | None:
    try:
        out = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    value = out.stdout.strip()
    return value if out.returncode == 0 and value else None


def _metal_working_set_bytes() -> int | None:
    """MLX's view of how much memory the GPU may use (Metal's recommended working set)."""
    try:
        import mlx.core as mx

        info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
        value = info.get("max_recommended_working_set_size")
        return int(value) if value else None
    except Exception:  # noqa: BLE001 - not on Apple Silicon, or an older MLX
        return None


@dataclass(frozen=True)
class Hardware:
    chip: str
    ram_bytes: int
    gpu_limit_bytes: int | None  # what Metal lets MLX wire; None when unknown
    wired_limit_override_mb: int | None  # iogpu.wired_limit_mb when the user raised it

    @property
    def ram_gb(self) -> float:
        return self.ram_bytes / GB

    @property
    def gpu_limit_gb(self) -> float | None:
        return self.gpu_limit_bytes / GB if self.gpu_limit_bytes else None

    @property
    def tier(self) -> str:
        """'16', '24' or '32+'. Machines between tiers take the lower one."""
        if self.ram_gb < 20:
            return "16"
        if self.ram_gb < 30:
            return "24"
        return "32+"

    def suggested_wired_limit_mb(self) -> int:
        """Leave ~3.5 GB for macOS and apps; give the rest to the GPU."""
        return int(self.ram_bytes / (1024**2) - 3584)

    def wired_limit_command(self) -> str:
        return f"sudo sysctl iogpu.wired_limit_mb={self.suggested_wired_limit_mb()}"

    def summary(self) -> str:
        gpu = f"{self.gpu_limit_gb:.1f} GB" if self.gpu_limit_gb else "unknown"
        return f"{self.chip}, {self.ram_gb:.0f} GB RAM (tier {self.tier}), GPU limit {gpu}"


def detect() -> Hardware:
    ram = _sysctl("hw.memsize")
    if ram is None:
        try:
            import psutil

            ram_bytes = psutil.virtual_memory().total
        except Exception:  # noqa: BLE001
            ram_bytes = 16 * GB
    else:
        ram_bytes = int(ram)
    chip = _sysctl("machdep.cpu.brand_string") or platform.processor() or "unknown"
    override = _sysctl("iogpu.wired_limit_mb")
    override_mb = int(override) if override and override.isdigit() and int(override) > 0 else None
    return Hardware(
        chip=chip,
        ram_bytes=ram_bytes,
        gpu_limit_bytes=_metal_working_set_bytes(),
        wired_limit_override_mb=override_mb,
    )


def swap_used_bytes() -> int | None:
    """Current swap use from `sysctl vm.swapusage` (e.g. 'total = 2048.00M  used = 512.25M ...')."""
    raw = _sysctl("vm.swapusage")
    if not raw:
        return None
    try:
        used = raw.split("used =")[1].split()[0]
        unit = used[-1].upper()
        number = float(used[:-1])
        return int(number * {"K": 1024, "M": 1024**2, "G": GB}.get(unit, 1))
    except (IndexError, ValueError):
        return None
