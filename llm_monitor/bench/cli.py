"""llm-monitor bench import | render | eval"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from . import evalrun, render, sandbox, schema

META = ("model", "quant", "file", "engine", "engine_version", "config", "hardware", "flags")


def _manifest(path):
    return json.loads(Path(path).read_text(encoding="utf-8")) if path else None


def _load(args):
    manifest = _manifest(args.manifest)
    records, problems = schema.load(args.results, manifest)
    for problem in problems:
        print("warning: " + problem, file=sys.stderr)
    for label in schema.unmatched_labels(list(schema.files_in(args.results)), manifest):
        print(f"warning: label {label!r} is not in the manifest (model and engine are guessed)", file=sys.stderr)
    if not records:
        raise ValueError("no usable records")
    return records, problems


def cmd_import(args):
    records, problems = _load(args)
    Path(args.output).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
                                 encoding="utf-8")
    print(f"{args.output}: {len(records)} records, {len(problems)} problems")
    return 1 if problems and args.strict else 0


def cmd_render(args):
    records, problems = _load(args)
    if problems and args.strict:
        return 1
    data = {"records": records, "problems": len(problems),
            "generated": datetime.now(UTC).isoformat(timespec="seconds")}
    Path(args.output).write_text(render.page(data), encoding="utf-8")
    print(f"{args.output}: {len(records)} records")
    return 0


def cmd_eval(args):
    extra = json.loads(args.extra_body) if args.extra_body else {}
    if not isinstance(extra, dict):
        raise ValueError("--extra-body must be a JSON object")
    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    meta = {name: getattr(args, name) for name in META}
    meta["model"] = args.name or args.model
    tasks, subset = evalrun.select(evalrun.load_dataset(args.dataset), args.limit, args.seed)
    box = sandbox.pick(args.sandbox)
    print(f"sandbox: {box.kind}; {len(tasks)} tasks ({subset})", file=sys.stderr)

    def ask(prompt):
        return evalrun.complete(args.url, args.model, key, prompt, args.seed, args.max_tokens, extra)

    counts = evalrun.run(tasks, ask, box, args.parallel, args.timeout, args.samples,
                         progress=lambda line: print(line, file=sys.stderr, flush=True))
    result = evalrun.record(meta, counts, subset, args.seed, args.max_tokens, box.kind, extra)
    with open(args.output, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False))
    if counts["errors"]:
        print(f"warning: {counts['errors']} requests failed and count as not passed", file=sys.stderr)
        return 1
    return 0


def parser():
    p = argparse.ArgumentParser(prog="llm-monitor bench", description="benchmark results")
    sub = p.add_subparsers(dest="command", required=True)
    for name, func, text in (("import", cmd_import, "convert results (incl. bench.py output) to the schema"),
                             ("render", cmd_render, "write one self-contained HTML page")):
        s = sub.add_parser(name, help=text)
        s.add_argument("results", nargs="+", help=".jsonl files or directories")
        s.add_argument("--manifest", help="JSON describing the labels of bench.py output")
        s.add_argument("--strict", action="store_true", help="fail on any bad line")
        s.add_argument("-o", "--output", required=True)
        s.set_defaults(func=func)

    e = sub.add_parser("eval", help="HumanEval+ pass@1; runs model-written code in a sandbox")
    e.add_argument("--url", required=True, help="OpenAI-compatible base URL")
    e.add_argument("--model", required=True, help="model name sent to the endpoint")
    e.add_argument("--name", help="model name to record, if it differs (match the speed results)")
    e.add_argument("--api-key-env", default="BENCH_API_KEY", help="environment variable holding the key")
    for name in META[1:]:
        e.add_argument("--" + name.replace("_", "-"), required=name == "engine")
    e.add_argument("--limit", type=int, default=0, help="a fixed random subset of this size (default: all 164)")
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--max-tokens", type=int, default=4096)
    e.add_argument("--extra-body", help="JSON merged into each request, e.g. to switch thinking off")
    e.add_argument("--parallel", type=int, default=1)
    e.add_argument("--timeout", type=float, default=60, help="seconds per task for running the code")
    e.add_argument("--sandbox", choices=("auto", "docker", "bwrap"), default="auto")
    e.add_argument("--dataset", help="a local copy of the pinned dataset file")
    e.add_argument("--samples", help="write every answer and verdict to this .jsonl")
    e.add_argument("-o", "--output", default="quality.jsonl", help="the record is appended here")
    e.set_defaults(func=cmd_eval)
    return p


def main(argv):
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except (OSError, ValueError, sandbox.SandboxError) as e:
        print(f"llm-monitor bench: {e}", file=sys.stderr)
        return 2
