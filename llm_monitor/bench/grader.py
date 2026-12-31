"""Runs inside the sandbox: check one model answer against HumanEval+ by differential testing.

The comparison follows EvalPlus (https://github.com/evalplus/evalplus, Apache-2.0): run the reference solution
and the candidate on the original and the extra inputs and compare the outputs, with its special case for
find_zero (see grade). Written for this project; the source of this file is sent to the sandbox as it is.
"""

import contextlib
import copy
import io
import math
import sys


def is_floats(x):
    if isinstance(x, float):
        return True
    return isinstance(x, (list, tuple)) and bool(x) and all(isinstance(i, float) for i in x)


def close(a, b, atol):
    if isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(close(x, y, atol) for x, y in zip(a, b, strict=True))
    if isinstance(b, (int, float)) and isinstance(a, (int, float)):
        return math.isclose(a, b, rel_tol=0, abs_tol=atol + 1e-7 * abs(b))
    return a == b


def matches(out, expected, atol):
    if out == expected:
        return True
    if atol == 0 and is_floats(expected):
        atol = 1e-6
    return atol != 0 and type(out) is type(expected) and close(out, expected, atol)


def load(source, entry_point, base=None):
    namespace = dict(base or {"__name__": "candidate"})
    exec(source, namespace)
    return namespace, namespace.get(entry_point)


def is_zero(coefficients, x, atol):
    return abs(sum(c * math.pow(x, i) for i, c in enumerate(coefficients))) <= atol


def grade(task, candidate):
    entry = task["entry_point"]
    inputs = task["base_input"] + task["plus_input"]
    _, reference = load(task["prompt"] + task["canonical_solution"], entry)
    expected = [reference(*copy.deepcopy(args)) for args in inputs]
    if entry == "find_zero":
        # Any root is right. Some extra inputs have such large coefficients that not even the reference gets
        # within the tolerance in floating point; those cannot judge anyone and are left out (EvalPlus keeps
        # them, so there HumanEval/32 is all but unpassable).
        judged = [is_zero(args[0], out, task["atol"]) for args, out in zip(inputs, expected, strict=True)]
    # The prompt defines the imports and helpers (and a stub the answer must replace).
    namespace, stub = load(task["prompt"], entry)
    try:
        namespace, function = load(candidate, entry, namespace)
    except SyntaxError:
        namespace, function = load(task["prompt"] + candidate, entry)  # only the body was returned
    if function is None or function is stub:
        return False
    for index, args in enumerate(inputs):
        if entry == "find_zero":
            if judged[index] and not is_zero(args[0], function(*copy.deepcopy(args)), task["atol"]):
                return False
        elif not matches(function(*copy.deepcopy(args)), expected[index], task["atol"]):
            return False
    return True


def limit(memory_bytes, cpu_seconds):
    import resource

    for name, value in (("RLIMIT_AS", memory_bytes), ("RLIMIT_CPU", cpu_seconds), ("RLIMIT_FSIZE", 1 << 20),
                        ("RLIMIT_CORE", 0)):
        resource.setrlimit(getattr(resource, name), (value, value))


def main(job):
    limit(job["memory_bytes"], job["cpu_seconds"])
    real = sys.stdout
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            sys.stdin = io.StringIO()
            passed = grade(job["task"], job["candidate"])
    except BaseException:  # SystemExit and friends from the candidate are failures too
        passed = False
    real.write(f"\n{job['nonce']} {'PASS' if passed else 'FAIL'}\n")
    real.flush()
