"""Run untrusted, model-written Python with no network, no host files and resource limits.

Docker or bubblewrap only: a plain subprocess could read this user's files and reach the network, so there is
no such mode. This is containment for honest mistakes and ordinary mischief, not a guarantee against code that
attacks the kernel; run evaluations on a machine where that risk is acceptable.
"""

import json
import secrets
import shutil
import subprocess
from pathlib import Path

GRADER = Path(__file__).parent / "grader.py"
# python:3.12-slim, pinned by digest
IMAGE = "python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"
MEMORY = 1 << 30
PROBE = ("import socket, os\n"
         "names = [n for _, n in socket.if_nameindex()]\n"
         "print('ISOLATED' if set(names) <= {'lo'} else 'NETWORK ' + ','.join(names))\n")


class SandboxError(RuntimeError):
    pass


def argv(kind, name, image=IMAGE):
    if kind == "docker":
        return ["docker", "run", "--rm", "-i", "--name", name, "--network", "none", "--memory", "1g",
                "--memory-swap", "1g", "--pids-limit", "64", "--cpus", "1", "--read-only", "--tmpfs",
                "/tmp:size=64m", "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user",
                "65534:65534", "--workdir", "/tmp", image, "python", "-I", "-"]
    if kind == "bwrap":
        links = []
        for path in ("/bin", "/lib", "/lib64"):
            if Path(path).is_symlink():
                links += ["--symlink", str(Path(path).readlink()), path]
            elif Path(path).is_dir():
                links += ["--ro-bind", path, path]
        return ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--ro-bind", "/usr",
                "/usr", *links, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--chdir", "/tmp",
                "/usr/bin/python3", "-I", "-"]
    raise SandboxError(f"unknown sandbox {kind!r}")


class Sandbox:
    def __init__(self, kind, image=IMAGE):
        self.kind, self.image = kind, image

    def run(self, script, timeout):
        """-> stdout text, or None on timeout."""
        name = "llmmon-eval-" + secrets.token_hex(8)
        try:
            proc = subprocess.run(argv(self.kind, name, self.image), input=script, capture_output=True, text=True,
                                  errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired:
            if self.kind == "docker":  # killing the client leaves the container running
                subprocess.run(["docker", "rm", "-f", name], capture_output=True)
            return None
        except OSError as e:
            raise SandboxError(f"{self.kind}: {e}") from e
        # 125-127: docker itself failed; bwrap reports its own errors on stderr with no output
        if self.kind == "docker" and proc.returncode in (125, 126, 127):
            raise SandboxError("docker: " + proc.stderr.strip()[-300:])
        if self.kind == "bwrap" and proc.stderr.startswith("bwrap:"):
            raise SandboxError(proc.stderr.strip()[-300:])
        return proc.stdout

    def check(self):
        """Fail before any model code runs if the sandbox does not work or has a network."""
        out = self.run(PROBE, timeout=600)  # the first docker run pulls the image
        if out is None or out.strip() != "ISOLATED":
            raise SandboxError(f"{self.kind}: network isolation check failed: {out!r}")
        return self

    def grade(self, task, candidate, timeout=60.0):
        nonce = secrets.token_hex(16)
        job = {"task": task, "candidate": candidate, "nonce": nonce, "memory_bytes": MEMORY,
               "cpu_seconds": int(timeout) + 1}
        script = GRADER.read_text(encoding="utf-8") + f"\nimport json\nmain(json.loads({json.dumps(job)!r}))\n"
        out = self.run(script, timeout + 30)  # the margin covers container start-up
        return out is not None and f"\n{nonce} PASS\n" in out


def pick(kind="auto", image=IMAGE):
    """-> a checked Sandbox."""
    kinds = ("docker", "bwrap") if kind == "auto" else (kind,)
    errors = []
    for k in kinds:
        if not shutil.which(k):
            errors.append(f"{k}: not installed")
            continue
        try:
            return Sandbox(k, image).check()
        except SandboxError as e:
            errors.append(str(e))
    raise SandboxError("no usable sandbox (" + "; ".join(errors) + ")")
