"""Just enough of the Prometheus text format to read and write it."""

import math
import re

_LINE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(.*)\})?\s+(\S+)")
_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\]|\\.)*)"')


def parse(text):
    """-> {name: [(labels, value), ...]}; comments, NaN and infinities are dropped."""
    out = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        try:
            value = float(m.group(3))
        except ValueError:
            continue
        if math.isfinite(value):
            out.setdefault(m.group(1), []).append((dict(_LABEL.findall(m.group(2) or "")), value))
    return out


def total(metrics, *names):
    """Sum over all label sets of the first of `names` that exists, else None."""
    for name in names:
        if name in metrics:
            return sum(v for _, v in metrics[name])
    return None


def peak(metrics, *names):
    for name in names:
        if name in metrics:
            return max(v for _, v in metrics[name])
    return None


def _escape(value):
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render(families):
    """families: [(name, type, help, [(labels, value), ...])]; None values are skipped."""
    out = []
    for name, kind, help_text, samples in families:
        rows = [(labels, v) for labels, v in samples if v is not None]
        if not rows:
            continue
        out += [f"# HELP {name} {help_text}", f"# TYPE {name} {kind}"]
        for labels, value in rows:
            body = ",".join(f'{k}="{_escape(v)}"' for k, v in labels.items())
            number = int(value) if float(value).is_integer() else float(value)
            out.append(f"{name}{{{body}}} {number}" if body else f"{name} {number}")
    return "\n".join(out) + "\n"
