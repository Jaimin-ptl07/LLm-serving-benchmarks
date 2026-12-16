"""Start, health-check and stop a vLLM server for one experiment point.

Runtimes:
  docker-cuda   vllm/vllm-openai image, NVIDIA GPUs
  docker-rocm   rocm/vllm image, AMD Instinct GPUs
  local         `vllm serve` from the current Python environment (Colab, RunPod, no Docker)
  external      a server you started yourself; nothing is launched (flags are recorded as given)
  mock          an in-process simulator (no GPU) to try the pipeline; results are NOT real
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import httpx

DEFAULT_IMAGES = {
    "docker-cuda": "vllm/vllm-openai:v0.19.1",
    "docker-rocm": "rocm/vllm:rocm7.13.0_gfx94X-dcgpu_ubuntu24.04_py3.13_pytorch_2.10.0_vllm_0.19.1",
}
CONTAINER = "llmbench-vllm"


def flags_to_args(flags: dict) -> list[str]:
    args: list[str] = []
    for k, v in flags.items():
        opt = "--" + k.replace("_", "-")
        if v is None:
            continue
        if v is True:
            args.append(opt)
        elif v is False:
            args.append("--no-" + k.replace("_", "-"))
        elif isinstance(v, (dict, list)):
            args += [opt, json.dumps(v, separators=(",", ":"))]
        else:
            args += [opt, str(v)]
    return args


def serve_command(model: str, flags: dict, port: int = 8000, host: str = "0.0.0.0") -> list[str]:
    return ["vllm", "serve", model, "--host", host, "--port", str(port), *flags_to_args(flags)]


def parse_startup_log(text: str) -> dict:
    """KV-cache capacity and memory figures that vLLM logs at startup (best effort across versions)."""

    def last(pattern: str) -> str | None:
        m = re.findall(pattern, text)
        return m[-1] if m else None

    out: dict = {}
    if v := last(r"KV cache size: ([\d,]+) tokens"):
        out["kv_cache_tokens"] = int(v.replace(",", ""))
    if m := re.findall(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x", text):
        out["max_concurrency_len"] = int(m[-1][0].replace(",", ""))
        out["max_concurrency_x"] = float(m[-1][1])
    if v := last(r"Available KV cache memory: ([\d.]+) GiB"):
        out["kv_cache_gib"] = float(v)
    if v := last(r"Model loading took ([\d.]+) GiB"):
        out["weights_gib"] = float(v)
    if v := last(r"init engine \(profile, create kv cache, warmup model\) took ([\d.]+)"):
        out["engine_init_s"] = float(v)
    return out


class Server:
    runtime = "external"
    managed = False

    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")
        self.startup_s: float | None = None

    def start(self) -> None:  # noqa: B027 - external servers need no start
        pass

    def stop(self) -> None:  # noqa: B027
        pass

    def logs(self) -> str:
        return ""

    def alive(self) -> bool:
        return True

    def wait_healthy(self, timeout: float) -> None:
        t0 = time.monotonic()
        last_err = ""
        while time.monotonic() - t0 < timeout:
            if not self.alive():
                tail = "\n".join(self.logs().splitlines()[-40:])
                raise RuntimeError(f"vLLM exited during startup. Last log lines:\n{tail}")
            try:
                if httpx.get(f"{self.base_url}/health", timeout=5).status_code == 200:
                    self.startup_s = time.monotonic() - t0
                    return
            except httpx.HTTPError as exc:
                last_err = str(exc)
            time.sleep(3)
        raise TimeoutError(f"server not healthy after {timeout:.0f}s ({last_err})")


class DockerServer(Server):
    managed = True

    def __init__(self, runtime: str, image: str | None, model: str, flags: dict, port: int, gpu: str,
                 env: dict | None = None):
        super().__init__(f"http://127.0.0.1:{port}")
        if not shutil.which("docker"):
            raise RuntimeError("docker not found; use --runtime local or external")
        self.runtime, self.model, self.flags, self.port, self.gpu = runtime, model, flags, port, gpu
        self.image = image or DEFAULT_IMAGES[runtime]
        self.env = env or {}

    def command(self) -> list[str]:
        cache = Path(os.environ.get("LLMBENCH_CACHE", Path.home() / ".cache" / "llmbench"))
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        cache.mkdir(parents=True, exist_ok=True)
        hf_home.mkdir(parents=True, exist_ok=True)
        cmd = ["docker", "run", "-d", "--name", CONTAINER, "-p", f"127.0.0.1:{self.port}:8000",
               "--ipc", "host", "--shm-size", "16g",
               # compile caches (torch.compile, Triton) survive restarts: a sweep restarts vLLM many times
               "-v", f"{cache}:/root/.cache", "-v", f"{hf_home}:/root/.cache/huggingface",
               "-e", "HF_TOKEN"]  # passed through by name, never written into the command line
        if self.runtime == "docker-cuda":
            cmd += ["--gpus", f'"device={self.gpu}"' if "," in self.gpu else f"device={self.gpu}"]
        else:
            cmd += ["--device", "/dev/kfd", "--device", "/dev/dri", "--group-add", "video",
                    "--cap-add", "SYS_PTRACE", "--security-opt", "seccomp=unconfined",
                    "-e", f"HIP_VISIBLE_DEVICES={self.gpu}"]
        for k, v in self.env.items():
            cmd += ["-e", f"{k}={v}"]
        cmd += ["--entrypoint", "vllm", self.image]
        cmd += serve_command(self.model, self.flags)[1:]  # drop "vllm": it is the entrypoint
        return cmd

    def start(self) -> None:
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)
        subprocess.run(self.command(), check=True, capture_output=True, text=True)

    def alive(self) -> bool:
        out = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", CONTAINER],
                             capture_output=True, text=True).stdout.strip()
        return out == "true"

    def logs(self) -> str:
        p = subprocess.run(["docker", "logs", CONTAINER], capture_output=True, text=True, errors="replace")
        return p.stdout + p.stderr

    def image_digest(self) -> str | None:
        out = subprocess.run(["docker", "image", "inspect", "-f", "{{index .RepoDigests 0}}", self.image],
                             capture_output=True, text=True).stdout.strip()
        return out or None

    def stop(self) -> None:
        subprocess.run(["docker", "rm", "-f", CONTAINER], capture_output=True)


class LocalServer(Server):
    runtime = "local"
    managed = True

    def __init__(self, model: str, flags: dict, port: int, gpu: str, log_path: Path, env: dict | None = None):
        super().__init__(f"http://127.0.0.1:{port}")
        if not shutil.which("vllm"):
            raise RuntimeError("`vllm` not on PATH; pip install vllm, or use a docker runtime")
        self.model, self.flags, self.port, self.gpu, self.log_path = model, flags, port, gpu, log_path
        self.env = env or {}
        self.proc: subprocess.Popen | None = None

    def start(self) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": self.gpu, **{k: str(v) for k, v in self.env.items()}}
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(self.log_path, "w", encoding="utf-8")  # noqa: SIM115 - closed in stop()
        self.proc = subprocess.Popen(serve_command(self.model, self.flags, self.port, "127.0.0.1"),
                                     stdout=self._log, stderr=subprocess.STDOUT, env=env)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def logs(self) -> str:
        try:
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if getattr(self, "_log", None):
            self._log.close()


class MockServerHandle(Server):
    runtime = "mock"
    managed = True

    def __init__(self, flags: dict, port: int):
        super().__init__(f"http://127.0.0.1:{port}")
        self.flags, self.port = flags, port
        self._srv = None

    def start(self) -> None:
        from .mock_server import start_in_thread

        self._srv = start_in_thread(self.port, self.flags)

    def logs(self) -> str:
        return self._srv.state.startup_log if self._srv else ""

    def stop(self) -> None:
        if self._srv:
            self._srv.shutdown()
            self._srv.server_close()
