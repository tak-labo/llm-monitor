"""Follow Strata's server log (journal, docker logs or a file) for the stage and speed lines."""

import logging
import re
import subprocess
import threading
import time

log = logging.getLogger(__name__)

_GEN = re.compile(r"\[strata\] (thinking|answering|writing a tool call|tool call complete)\b.*?"
                  r"([\d,]+) of .*?tokens, ([\d.]+) tok/s")
_READ = re.compile(r"\[strata\] reading the prompt: ([\d,]+)(?: of ([\d,]+))? tokens")
_DONE = re.compile(r"\[strata\] done: ")
_STAGES = {"writing a tool call": "tool_call", "tool call complete": "tool_call"}
FRESH_S = 5.0


def parse_line(line):
    """-> {stage, ...} for a progress line, else None."""
    m = _GEN.search(line)
    if m:
        return {"stage": _STAGES.get(m.group(1), m.group(1)), "generated": int(m.group(2).replace(",", "")),
                "tok_s": float(m.group(3))}
    if _READ.search(line):
        return {"stage": "prefill"}
    if _DONE.search(line):
        return {"stage": "idle"}
    return None


def command(source):
    """'journal:strata.service' | 'docker:strata' | 'file:/path' -> argv."""
    kind, _, target = source.partition(":")
    if not target or target.startswith("-"):
        raise ValueError(f"bad log source: {source!r}")
    if kind == "journal":
        return ["journalctl", "-u", target, "-f", "-n", "0", "-o", "cat"]
    if kind == "docker":
        return ["docker", "logs", "-f", "--tail", "0", target]
    if kind == "file":
        return ["tail", "-n", "0", "-F", target]
    raise ValueError(f"bad log source: {source!r}")


class LogTail:
    def __init__(self, source):
        self.argv = command(source)
        self._event = None

    def feed(self, line, now=None):
        event = parse_line(line)
        if event:
            self._event = (event, time.monotonic() if now is None else now)

    def latest(self, now=None):
        """The last event if it is recent enough to describe what happens now."""
        now = time.monotonic() if now is None else now
        if self._event and now - self._event[1] <= FRESH_S:
            return self._event[0]
        return None

    def stage(self):
        event = self.latest()
        return event and event["stage"]

    def start(self):
        threading.Thread(target=self._run, name="logtail", daemon=True).start()

    def _run(self):
        while True:
            try:
                proc = subprocess.Popen(self.argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, errors="replace")
                for line in proc.stdout:
                    self.feed(line)
                proc.wait()
                log.warning("log follower %s ended (%s); retrying", self.argv[0], proc.returncode)
            except OSError as e:
                log.warning("cannot run %s: %s", self.argv[0], e)
            time.sleep(10)
