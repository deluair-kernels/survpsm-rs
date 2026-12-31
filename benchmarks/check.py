"""Independent SciPy distribution checks and same-input PSA timings."""

import csv
import hashlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import scipy
from scipy import stats


def output(*args):
    return subprocess.check_output(args, text=True).strip()


def parity():
    count = 0
    errors = []
    for t in (0.01, 0.7, 1.0, 3.0, 10.0):
        cases = [
            ("exp", [-1.0], stats.expon.sf(t, scale=math.e)),
            (
                "weibull",
                [0.2, 0.3],
                stats.weibull_min.sf(t, np.exp(0.3), scale=np.exp(0.2)),
            ),
            (
                "gompertz",
                [-1.0, 0.1],
                stats.gompertz.sf(t, np.exp(-1.0) / 0.1, scale=10),
            ),
            ("lnorm", [0.2, 0.3], stats.lognorm.sf(t, np.exp(0.3), scale=np.exp(0.2))),
            ("llogis", [0.2, 0.3], stats.fisk.sf(t, np.exp(0.3), scale=np.exp(0.2))),
        ]
        z = (np.log(t) - 0.2) / np.exp(0.3)
        for q in (-1.2, -0.3, -0.001, 0.001, 0.3, 1.2):
            tail = stats.gamma.sf if q > 0 else stats.gamma.cdf
            cases.append(("gg", [0.2, 0.3, q], tail(np.exp(q * z) / q**2, 1 / q**2)))
        for a, b in ((0.25, 0.8), (3.0, 4.0), (10.0, 2.0)):
            cases.append(
                (
                    "gf",
                    [0.2, 0.3, np.log(a), np.log(b)],
                    stats.f.sf(np.exp(z), 2 * a, 2 * b),
                )
            )
        for name, p, expected in cases:
            actual = float(
                output("target/release/survpsm", "survival", name, str(t), *map(str, p))
            )
            math_close(actual, expected)
            errors.append(abs(actual - expected))
            count += 1
    return {"comparisons": count, "max_abs_error": max(errors)}


def math_close(a, b):
    if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-13):
        raise ValueError((a, b))


N = 100_000
WORKERS = min(4, 2 ** int(math.log2(os.cpu_count() or 1)))
SEED = 2026


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    with open("data/colon.csv") as f:
        trial = list(csv.DictReader(f))
    with open("data/cms_hcris_fy2024_sth.csv") as f:
        cms = list(csv.DictReader(f))
    summaries = {}
    for group in ("Obs", "Lev", "Lev+5FU", "All"):
        rows = [r for r in trial if group == "All" or group == r["arm"]]
        pairs = np.array(
            [
                [int(r[k]) for k in ("dfs_days", "dfs_event", "time", "event")]
                for r in rows
            ],
            dtype="<u4",
        )
        t, d = pairs[:, ::2] / 365.25, pairs[:, 1::2]
        failures = d.sum(axis=0)
        rates = failures / t.sum(axis=0)
        influence = (d - t * rates) / failures
        cov = influence.T @ influence
        summaries[group] = {
            "patients": len(rows),
            "events": failures.tolist(),
            "years": t.sum(axis=0).tolist(),
            "hazards": rates.tolist(),
            "qaly": float(output("target/release/survpsm", "qaly", *map(str, rates))),
        }
    weeks = int(((pairs[:, 2] + 6) // 7).sum())
    if len(cms) != 2977 or len(trial) != 929 or weeks != 222012:
        raise ValueError("unexpected cohort dimensions")
    factor = np.linalg.cholesky(cov)
    params = np.r_[np.log(rates), factor[np.tril_indices(2)]]
    params.astype("<f8").tofile("target/param.bin")
    pairs.tofile("target/pairs.bin")
    rng = np.random.default_rng(SEED)
    z = rng.standard_normal((N, 2))
    z.astype("<f8").tofile("target/draws.bin")
    idx = rng.integers(len(pairs), size=(N, len(pairs)), dtype="<u2")
    idx.tofile("target/index.bin")
    bits = (len(pairs) * int(pairs.max())).bit_length()
    if bits + len(pairs).bit_length() > 32:
        raise ValueError("bootstrap totals overflow")
    a, b, c, d = pairs.astype(np.uint64).T
    packed = a | (b << bits) | (c << 32) | (d << (32 + bits))
    return (
        {
            "patient_weeks": weeks,
            "bootstrap_patient_lookups": N * len(pairs),
            "arms": summaries,
            "log_hazard_covariance": cov.tolist(),
            "cms_reports": len(cms),
            "median_alos": statistics.median(float(r["alos"]) for r in cms),
            "median_cost": statistics.median(float(r["total_costs"]) for r in cms),
        },
        packed,
        params,
        z,
        idx,
        bits,
    )


def numpy_kernel(mode, packed, params, z, idx, bits):
    if mode == "bootstrap":
        # Sum the four integer sufficient statistics for each paired sample.
        x, y = np.empty(N), np.empty(N)
        for start in range(0, N, 1024):
            part = slice(start, start + 1024)
            total = packed[idx[part]].sum(axis=1)
            low, high = total.astype(np.uint32), total >> 32
            mask = (1 << bits) - 1
            x[part] = 365.25 * (low >> bits) / (low & mask)
            y[part] = 365.25 * (high >> bits) / (high & mask)
    else:
        u, v, diag, m, h = params
        x, y = np.exp(u + diag * z[:, 0]), np.exp(v + m * z[:, 0] + h * z[:, 1])
    a = np.exp(-(np.maximum(x, y) + np.log1p(0.035)) * (1.0 / 12))
    b = np.exp(-(y + np.log1p(0.035)) * (1.0 / 12))
    p, o, s = np.full(N, 0.82 - 0.54), np.full(N, 0.54), np.full(N, 0.41)
    tmp = np.empty_like(p)
    for j in range(1, 241):
        p *= a
        o *= b
        np.add(p, o, out=tmp)
        if j == 240:
            tmp *= 0.5
        s += tmp
    return s * (1.0 / 12)


def measure(name, mode, data):
    rows = []
    if name == "numpy":
        for _ in range(10):
            start = time.perf_counter()
            values = numpy_kernel(mode, *data)
            rows.append((time.perf_counter() - start, float(values.sum())))
    else:
        cmd = {
            "rust": ["target/release/kernel", str(WORKERS), mode],
            "clang": ["target/reference", str(WORKERS), mode, str(len(data[0]))],
            "r": ["Rscript", "--vanilla", "benchmarks/reference.R", mode],
        }[name]
        rows = [tuple(map(float, line.split())) for line in output(*cmd).splitlines()]
        values = np.fromfile(f"target/{name}.bin", dtype="<f8")
    times, sums = zip(*rows)
    if (
        len(times) != 10
        or min(times) <= 0
        or len(set(sums)) != 1
        or values.shape != (N,)
        or not np.isfinite(values).all()
    ):
        raise ValueError((name, rows))
    ms = [s * 1000 for s in times[1:]]
    return {
        "ms": ms,
        "median_ms": statistics.median(ms),
        "sum_qaly": math.fsum(values),
    }, values


def projections():
    exe = "target/release/survpsm"
    families = [
        "exp",
        "weibull",
        "gompertz",
        "lnorm",
        "llogis",
        "gg",
        "gf",
        "hazard,3,6,8",
        "odds,3,6,8",
        "probit,3,6,8",
        "mix:weibull",
        "nonmix:weibull",
    ]
    results = {}
    for family in families:
        fit = output(exe, "fit", family, "data/colon.csv", "5")
        params = json.loads(re.search(r"coefficients=(\[.*?\])", fit)[1])
        values = [
            float(output(exe, "survival", family, str(365.25 * y), *map(str, params)))
            for y in [5, 10, 20]
        ]
        if not 1 >= values[0] >= values[1] >= values[2] >= 0:
            raise ValueError((family, values))
        results[family] = {
            "parameters": params,
            "survival": values,
            **{
                key: float(re.search(key + r"=(\S+)", fit)[1])
                for key in ("log_likelihood", "aic", "bic", "max_score")
            },
        }
    return results


def clinical_parity():
    refs = output("Rscript", "--vanilla", "benchmarks/validate.R").split()
    km = output("target/release/survpsm", "km", "data/colon.csv", "1826.25")
    fit = output("target/release/survpsm", "fit", "weibull", "data/colon.csv", "5")
    values = [float(field.split("=")[1]) for field in km.split()[:3]]
    values.extend(json.loads(re.search(r"coefficients=(\[.*?\])", fit)[1]))
    values.append(float(re.search(r"log_likelihood=(\S+)", fit)[1]))
    names = [
        "km_5y",
        "greenwood_se",
        "at_risk",
        "log_scale",
        "log_shape",
        "log_likelihood",
    ]
    errors = np.abs(np.array(values) - np.array(refs[1:], dtype=float))
    if not np.all(errors <= 1e-10):
        raise ValueError(("survival validation", errors))
    return {
        "survival_version": refs[0],
        "rust": dict(zip(names, values)),
        "abs_errors": dict(zip(names, errors.tolist())),
    }


def main():
    paths = sorted(Path("data").glob("*.csv"))
    hashes = {str(p): digest(p) for p in paths}
    manifest = Path("data/MANIFEST.md").read_text()
    if len(paths) != 2 or any(h not in manifest for h in hashes.values()):
        raise ValueError("unrecognized dataset")
    empirical, *data = prepare()
    empirical["os_models"] = projections()
    cpu = (
        output("sysctl", "-n", "machdep.cpu.brand_string")
        if sys.platform == "darwin"
        else platform.processor() or output("uname", "-m")
    )
    report = {
        "host": platform.platform(),
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "rustc": output("rustc", "-V"),
        "clang_version": output("clang", "--version").splitlines()[0],
        "clang_flags": "-std=c11 -O3 "
        + (
            "-march=native"
            if platform.machine() in ("x86_64", "amd64")
            else "-mcpu=native"
        )
        + " -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -pthread",
        "rust_flags": "--release -C target-cpu=native",
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scipy_checks": parity(),
        "draws": N,
        "cycles": 240,
        "seed": SEED,
        "warmups": 1,
        "runs": 9,
        "native_workers": WORKERS,
        "data_sha256": hashes,
        "empirical": empirical,
        "inputs_sha256": {
            k: digest("target/" + k + ".bin")
            for k in ["draws", "pairs", "index", "param"]
        },
    }
    engines = ["rust", "clang", "numpy"]
    if shutil.which("Rscript"):
        engines.append("r")
        report["r_version"] = output("Rscript", "--version")
        if (
            output(
                "Rscript",
                "--vanilla",
                "-e",
                'cat(requireNamespace("survival",quietly=TRUE))',
            )
            == "TRUE"
        ):
            report["survival_validation"] = clinical_parity()
    for mode in ["cholesky", "bootstrap"]:
        results = report[mode] = {}
        for name in engines:
            record, values = measure(name, mode, data)
            results[name] = record
            if name == "rust":
                baseline = values
            record["speedup_rust"] = record["median_ms"] / results["rust"]["median_ms"]
            record["max_abs_error"] = float(np.abs(values - baseline).max())
            record["sum_abs_error"] = abs(
                record["sum_qaly"] - results["rust"]["sum_qaly"]
            )
            print(mode, name, record, flush=True)
            if max(record["max_abs_error"], record["sum_abs_error"]) > 1e-10:
                raise ValueError("QALY parity failure")
        results["rust"]["quantiles"] = np.quantile(
            baseline, [0.025, 0.5, 0.975]
        ).tolist()
    Path("benchmarks/results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
