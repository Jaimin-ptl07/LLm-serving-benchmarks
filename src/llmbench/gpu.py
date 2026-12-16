"""GPU utilisation / memory / power sampling via nvidia-smi or rocm-smi (whichever is installed).

Only meaningful when the benchmark runs on the same host as the GPU. Memory is the whole device,
including anything else that shares the GPU.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time

MIB = 1024 * 1024


def vendor() -> str | None:
    if shutil.which("nvidia-smi"):
        return "nvidia"
    if shutil.which("rocm-smi"):
        return "amd"
    return None


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=10).stdout


def _nvidia_sample(index: int) -> dict:
    out = _run(["nvidia-smi", f"--id={index}", "--format=csv,noheader,nounits",
                "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw"])
    util, used, total, power = (x.strip() for x in out.strip().split(","))
    return {"util": float(util), "mem_used_gib": float(used) / 1024, "mem_total_gib": float(total) / 1024,
            "power_w": float(power) if power not in ("[N/A]", "") else None}


def _rocm_card(data: dict, index: int) -> dict:
    return data.get(f"card{index}") or next(iter(v for k, v in data.items() if k.startswith("card")))


def _amd_sample(index: int) -> dict:
    data = json.loads(_run(["rocm-smi", "-d", str(index), "--showuse", "--showmeminfo", "vram",
                            "--showpower", "--json"]))
    c = _rocm_card(data, index)
    power = next((float(v) for k, v in c.items() if "Power (W)" in k), None)
    return {"util": float(c["GPU use (%)"]), "mem_used_gib": int(c["VRAM Total Used Memory (B)"]) / 1024**3,
            "mem_total_gib": int(c["VRAM Total Memory (B)"]) / 1024**3, "power_w": power}


def sample(index: int = 0) -> dict | None:
    try:
        v = vendor()
        if v == "nvidia":
            return _nvidia_sample(index)
        if v == "amd":
            return _amd_sample(index)
    except Exception:  # noqa: BLE001
        return None
    return None


def info(index: int = 0) -> dict:
    """GPU name, memory and driver, for the run record. Never fails."""
    try:
        v = vendor()
        if v == "nvidia":
            out = _run(["nvidia-smi", f"--id={index}", "--format=csv,noheader,nounits",
                        "--query-gpu=name,memory.total,driver_version"])
            name, mem, driver = (x.strip() for x in out.strip().split(","))
            count = len(_run(["nvidia-smi", "-L"]).strip().splitlines())
            return {"vendor": v, "name": name, "memory_gib": round(float(mem) / 1024, 1),
                    "driver": driver, "count": count}
        if v == "amd":
            prod = _rocm_card(json.loads(_run(["rocm-smi", "-d", str(index), "--showproductname", "--json"])), index)
            mem = _rocm_card(json.loads(_run(["rocm-smi", "-d", str(index), "--showmeminfo", "vram", "--json"])),
                             index)
            name = prod.get("Card Series") or prod.get("Card SKU") or prod.get("Card model") or "AMD GPU"
            return {"vendor": v, "name": name, "memory_gib": round(int(mem["VRAM Total Memory (B)"]) / 1024**3, 1),
                    "driver": prod.get("Driver version")}
    except Exception:  # noqa: BLE001
        pass
    return {"vendor": None, "name": "unknown"}


def gpu_slug(index: int = 0) -> str:
    i = info(index)
    name = (i.get("name") or "unknown").lower()
    for junk in ("nvidia ", "amd ", "instinct ", "geforce ", "tesla ", "radeon "):
        name = name.replace(junk, "")
    return "-".join(name.replace("/", " ").split()) or "unknown"


class GpuSampler(threading.Thread):
    def __init__(self, index: int = 0, interval: float = 1.0):
        super().__init__(daemon=True)
        self.index, self.interval = index, interval
        self.samples: list[tuple[float, dict]] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        if vendor() is None:
            return
        while not self._stop_event.is_set():
            s = sample(self.index)
            if s:
                self.samples.append((time.perf_counter(), s))
            self._stop_event.wait(self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=15)
