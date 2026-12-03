#!/usr/bin/env python3
import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys

ROUNDS = 7
CONFIRM_ROUNDS = 6
THRESHOLD = 0.10
WCSS_TOLERANCE = 0.01
OVERRIDE_LABEL = "perf-regression-accepted"


class BenchmarkError(Exception):
    pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare the runtimes of two regression_benchmarks builds (base vs PR)"
    )
    parser.add_argument("--base", help="base build; omit when it does not build (no baseline)")
    parser.add_argument("--pr", required=True, help="PR build")
    parser.add_argument("--data", required=True, help="directory with the dataset files")
    parser.add_argument("--threads", type=int, default=os.cpu_count())
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    parser.add_argument("--confirm-rounds", type=int, default=CONFIRM_ROUNDS)
    parser.add_argument("--threshold", type=float, default=THRESHOLD)
    parser.add_argument("--summary", help="append the Markdown report to this file")
    parser.add_argument("--json", help="write all samples to this file")
    parser.add_argument("--no-fail", action="store_true", help="report regressions as warnings")
    return parser.parse_args()


def annotate(level, message):
    if os.environ.get("GITHUB_ACTIONS"):
        print(f"::{level}::{message}", flush=True)
    else:
        print(f"{level.upper()}: {message}", flush=True)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as cpuinfo:
            for line in cpuinfo:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def list_benchmarks(binary):
    proc = subprocess.run([binary, "list"], capture_output=True, text=True, check=True)
    return proc.stdout.split()


def run_once(binary, benchmark, args):
    proc = subprocess.run(
        [binary, "run", benchmark, args.data, str(args.threads)], capture_output=True, text=True
    )
    if proc.returncode != 0:
        raise BenchmarkError(
            f"{binary} run {benchmark} exited with {proc.returncode}: {proc.stderr.strip()}"
        )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def measure(names, n_rounds, first_round, binaries, results, args):
    for round_index in range(first_round, first_round + n_rounds):
        print(f"── Round {round_index + 1} ──", flush=True)
        for i, name in enumerate(names):
            order = ["base", "pr"] if (round_index + i) % 2 == 0 else ["pr", "base"]
            pair = {side: run_once(binaries[side], name, args) for side in order}
            results[name]["pairs"].append(pair)
            change = pair["pr"]["seconds"] / pair["base"]["seconds"] - 1
            print(
                f"{name:<45} base {pair['base']['seconds']:8.3f}s"
                f"  pr {pair['pr']['seconds']:8.3f}s  {change:+7.1%}",
                flush=True,
            )


def summarize(result):
    pairs = result["pairs"]
    base_wcss = statistics.median(pair["base"]["wcss"] for pair in pairs)
    pr_wcss = statistics.median(pair["pr"]["wcss"] for pair in pairs)
    result["base_seconds"] = statistics.median(pair["base"]["seconds"] for pair in pairs)
    result["pr_seconds"] = statistics.median(pair["pr"]["seconds"] for pair in pairs)
    result["ratio"] = statistics.median(
        pair["pr"]["seconds"] / pair["base"]["seconds"] for pair in pairs
    )
    result["wcss_change"] = pr_wcss / base_wcss - 1


def geomean(ratios):
    return math.exp(statistics.fmean(math.log(ratio) for ratio in ratios))


def build_report(results, compared, errors, geomean_ratio, verdict, args):
    lines = [
        f"## Performance regression: {verdict}",
        "",
        f"{cpu_model()} · {args.threads} threads · {args.rounds} rounds"
        f" · fails above a {args.threshold:+.0%} geomean",
        "",
    ]
    if geomean_ratio is not None:
        lines += [f"**Geomean change: {geomean_ratio - 1:+.1%}**", ""]
    if compared:
        lines += [
            "| Benchmark | Base (s) | PR (s) | Change | WCSS change | |",
            "|---|---:|---:|---:|---:|:-:|",
        ]
        for name in compared:
            result = results[name]
            change = result["ratio"] - 1
            mark = "🔴" if change > args.threshold else "🟢" if change < -args.threshold else ""
            wcss = f"{result['wcss_change']:+.2%}"
            if abs(result["wcss_change"]) > WCSS_TOLERANCE:
                wcss += " ⚠"
            lines.append(
                f"| `{name}` | {result['base_seconds']:.3f} | {result['pr_seconds']:.3f}"
                f" | {change:+.1%} | {wcss} | {mark} |"
            )
        lines.append("")
    for error in errors:
        lines.append(f"- ❌ {error}")
    return "\n".join(lines) + "\n"


def main():
    args = parse_args()
    names = list_benchmarks(args.pr)
    binaries = {"base": args.base, "pr": args.pr}
    results = {name: {"pairs": []} for name in names}
    errors = []
    pr_failed = False
    compared = []

    print("── Warm-up ──", flush=True)
    for name in names:
        try:
            run_once(args.pr, name, args)
        except BenchmarkError as error:
            errors.append(str(error))
            pr_failed = True
            continue
        if args.base is None:
            continue
        try:
            run_once(args.base, name, args)
            compared.append(name)
        except BenchmarkError as error:
            errors.append(f"no baseline for `{name}`: {error}")

    geomean_ratio = None
    if compared and not pr_failed:
        measure(compared, args.rounds, 0, binaries, results, args)
        for name in compared:
            summarize(results[name])
        geomean_ratio = geomean(results[name]["ratio"] for name in compared)
        if geomean_ratio > 1 + args.threshold:
            confirm = compared
        else:
            confirm = [name for name in compared if results[name]["ratio"] > 1 + args.threshold]
        if confirm and args.confirm_rounds > 0:
            print(f"── Confirming {len(confirm)} benchmark(s) ──", flush=True)
            measure(confirm, args.confirm_rounds, args.rounds, binaries, results, args)
            for name in confirm:
                summarize(results[name])
            geomean_ratio = geomean(results[name]["ratio"] for name in compared)

    if pr_failed:
        verdict = "FAIL (benchmark error)"
    elif geomean_ratio is None:
        verdict = "NO BASELINE"
    elif geomean_ratio > 1 + args.threshold:
        verdict = f"FAIL ({geomean_ratio - 1:+.1%})"
    else:
        verdict = f"PASS ({geomean_ratio - 1:+.1%})"

    report = build_report(results, compared, errors, geomean_ratio, verdict, args)
    print("\n" + report, flush=True)
    if args.summary:
        with open(args.summary, "a") as summary:
            summary.write(report)
    if args.json:
        with open(args.json, "w") as output:
            json.dump(
                {
                    "cpu": cpu_model(),
                    "threads": args.threads,
                    "threshold": args.threshold,
                    "geomean_ratio": geomean_ratio,
                    "verdict": verdict,
                    "errors": errors,
                    "benchmarks": results,
                },
                output,
                indent=2,
            )

    for name in compared:
        change = results[name]["ratio"] - 1
        if change > args.threshold:
            annotate("warning", f"{name} is {change:+.1%} slower")

    if pr_failed:
        annotate("error", "A benchmark failed on the PR build")
        return 1
    if geomean_ratio is None:
        message = (
            "The regression benchmarks have no baseline (they do not build or run against the"
            f" base). If the PR changes the API they use, add the '{OVERRIDE_LABEL}' label"
        )
    elif geomean_ratio > 1 + args.threshold:
        message = (
            f"Geomean slowdown of {geomean_ratio - 1:+.1%} exceeds {args.threshold:.0%}."
            f" If it is intended, add the '{OVERRIDE_LABEL}' label and re-run this job"
        )
    else:
        return 0
    if args.no_fail:
        annotate("warning", message)
        return 0
    annotate("error", message)
    return 1


if __name__ == "__main__":
    sys.exit(main())
