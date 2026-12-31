from conftest import fixture

from llm_monitor import litellm, promtext, system


def test_gpu_csv_and_throttle():
    (gpu,) = system.parse_gpus(fixture("nvidia_smi.csv"))
    assert (gpu["name"], gpu["util"], gpu["power_w"], gpu["power_limit_w"]) == ("Demo GPU 16GB", 96, 69.42, 70)
    assert (gpu["pcie_gen"], gpu["pcie_width"], gpu["pcie_width_max"]) == (4, 8, 16)
    assert gpu["throttle"] == ["sw_power_cap"]


def test_gpu_unsupported_values():
    line = fixture("nvidia_smi.csv").replace("69.42", "[N/A]").replace("0x0000000000000004", "[N/A]")
    (gpu,) = system.parse_gpus(line)
    assert gpu["power_w"] is None and gpu["throttle"] is None


def test_dmon():
    assert system.parse_dmon(fixture("nvidia_dmon.txt")) == {0: (5120, 310)}


def test_gpu_falls_back_to_old_throttle_field(monkeypatch):
    gpu = system.Gpu()

    def run(*args):
        if args[0] == "dmon":
            return None
        return None if "clocks_event_reasons" in args[0] else fixture("nvidia_smi.csv")

    monkeypatch.setattr(gpu, "_run", run)
    assert gpu.read()[0]["throttle"] == ["sw_power_cap"]


def test_missing_nvidia_smi():
    assert system.Gpu("/nonexistent/nvidia-smi").read() == []


def test_host(tmp_path):
    (tmp_path / "meminfo").write_text("MemTotal: 1000 kB\nMemAvailable: 400 kB\nSwapTotal: 100 kB\nSwapFree: 90 kB\n")
    (tmp_path / "stat").write_text("cpu 100 0 100 700 100 0 0 0\n")
    (tmp_path / "loadavg").write_text("1.50 1 1 1/1 1\n")
    (tmp_path / "vmstat").write_text("pgmajfault 10\n")
    host = system.Host(str(tmp_path))
    host.read(0)
    (tmp_path / "stat").write_text("cpu 200 0 100 800 100 0 0 0\n")
    (tmp_path / "vmstat").write_text("pgmajfault 30\n")
    data = host.read(2)
    assert (data["cpu_pct"], data["major_faults_s"], data["load1"]) == (50.0, 10.0, 1.5)
    assert (data["ram_used"], data["swap_used"]) == (600 * 1024, 10 * 1024)


def test_litellm_per_model():
    rows = litellm.per_model(promtext.parse(fixture("litellm_metrics.txt")))
    assert rows[0] == {"model": "coder", "requests": 143, "errors": 3,
                       "error_types": {"Timeout": 2, "InternalServerError": 1}}
    assert rows[1]["model"] == "small"
