"""GPU (nvidia-smi), CPU and memory (/proc) readings."""

import os
import subprocess

GPU_FIELDS = ("index", "name", "utilization.gpu", "memory.used", "memory.total", "power.draw", "power.limit",
              "temperature.gpu", "clocks.sm", "clocks.mem", "pcie.link.gen.current", "pcie.link.gen.max",
              "pcie.link.width.current", "pcie.link.width.max")
GPU_KEYS = ("index", "name", "util", "mem_used_mib", "mem_total_mib", "power_w", "power_limit_w", "temp_c",
            "clock_sm_mhz", "clock_mem_mhz", "pcie_gen", "pcie_gen_max", "pcie_width", "pcie_width_max")
# the newer name first; the last attempt goes without throttle reasons
THROTTLE_FIELDS = ("clocks_event_reasons.active", "clocks_throttle_reasons.active", None)
# NVML clock-event bits. Bit 0 (idle) is left out: it is why clocks are low, not a limit.
THROTTLE_BITS = ((0x2, "app_clocks"), (0x4, "sw_power_cap"), (0x8, "hw_slowdown"), (0x10, "sync_boost"),
                 (0x20, "sw_thermal"), (0x40, "hw_thermal"), (0x80, "hw_power_brake"), (0x100, "display_clocks"))


def _number(text):
    try:
        value = float(text)
    except ValueError:
        return None  # "[N/A]" and friends
    return int(value) if value.is_integer() else value


def parse_gpus(csv, with_throttle=True):
    gpus = []
    for line in csv.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != len(GPU_KEYS) + with_throttle:
            continue
        # parts may end with the throttle mask, which GPU_KEYS does not name
        gpu = {k: (v if k == "name" else _number(v)) for k, v in zip(GPU_KEYS, parts, strict=False)}
        gpu["throttle"] = []
        if with_throttle:
            try:
                mask = int(parts[-1], 16)
                gpu["throttle"] = [name for bit, name in THROTTLE_BITS if mask & bit]
            except ValueError:
                gpu["throttle"] = None
        gpus.append(gpu)
    return gpus


def parse_dmon(text):
    """`nvidia-smi dmon -s t` -> {gpu index: (rx MB/s, tx MB/s)}."""
    columns, out = [], {}
    for line in text.splitlines():
        parts = line.lstrip("#").split()
        if line.startswith("#"):
            if "rxpci" in parts:
                columns = parts
        elif columns and len(parts) == len(columns):
            row = dict(zip(columns, parts, strict=True))
            out[_number(row.get("gpu", ""))] = (_number(row.get("rxpci", "")), _number(row.get("txpci", "")))
    return out


class Gpu:
    def __init__(self, command="nvidia-smi"):
        self.command = command
        self._throttle = 0  # index into THROTTLE_FIELDS that this driver accepts

    def _run(self, *args):
        try:
            r = subprocess.run([self.command, *args], capture_output=True, text=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return r.stdout if r.returncode == 0 else None

    def read(self):
        for i in range(self._throttle, len(THROTTLE_FIELDS)):
            extra = THROTTLE_FIELDS[i]
            fields = GPU_FIELDS + ((extra,) if extra else ())
            out = self._run("--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits")
            if out is not None:
                self._throttle = i
                gpus = parse_gpus(out, bool(extra))
                break
        else:
            return []
        traffic = parse_dmon(self._run("dmon", "-s", "t", "-c", "1") or "")
        for gpu in gpus:
            gpu["pcie_rx_mbs"], gpu["pcie_tx_mbs"] = traffic.get(gpu["index"], (None, None))
        return gpus


class Host:
    def __init__(self, proc="/proc"):
        self.proc = proc
        self._cpu = None
        self._faults = None

    def _read(self, name):
        try:
            with open(os.path.join(self.proc, name), encoding="ascii", errors="replace") as f:
                return f.read()
        except OSError:
            return ""

    def read(self, now):
        mem = {}
        for line in self._read("meminfo").splitlines():
            key, _, rest = line.partition(":")
            if rest.split():
                mem[key] = int(rest.split()[0]) * 1024
        cpu_pct = None
        stat = self._read("stat").split("\n", 1)[0].split()[1:9]
        if len(stat) >= 5:
            ticks = [int(x) for x in stat]
            total, idle = sum(ticks), ticks[3] + ticks[4]
            if self._cpu and total > self._cpu[0]:
                cpu_pct = round(100 * (1 - (idle - self._cpu[1]) / (total - self._cpu[0])), 1)
            self._cpu = (total, idle)
        faults_s = None
        for line in self._read("vmstat").splitlines():
            if line.startswith("pgmajfault "):
                count = int(line.split()[1])
                if self._faults and now > self._faults[1]:
                    faults_s = round(max(0, count - self._faults[0]) / (now - self._faults[1]), 1)
                self._faults = (count, now)
        pressure = None
        for line in self._read("pressure/memory").splitlines():
            if line.startswith("some "):
                pressure = float(dict(p.split("=") for p in line.split()[1:])["avg10"])
        load = self._read("loadavg").split()
        total, available = mem.get("MemTotal"), mem.get("MemAvailable")
        swap = mem.get("SwapTotal"), mem.get("SwapFree")
        return {
            "cpu_pct": cpu_pct, "load1": float(load[0]) if load else None, "cpus": os.cpu_count(),
            "ram_total": total, "ram_used": total - available if total and available is not None else None,
            "swap_used": swap[0] - swap[1] if None not in swap else None,
            "major_faults_s": faults_s, "mem_pressure_pct": pressure,
        }
