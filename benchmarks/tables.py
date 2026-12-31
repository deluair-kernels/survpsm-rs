"""Refresh the delimited README tables from the measured JSON file."""

import json
from pathlib import Path

report = json.loads(Path("benchmarks/results.json").read_text())
data = report["empirical"]
trial = [
    "| Trial arm | Patients | DFS events | Deaths | Annual DFS hazard | Annual OS hazard | Modeled QALYs |",
    "|---|---:|---:|---:|---:|---:|---:|",
]
for arm, row in data["arms"].items():
    a, b = row["events"]
    x, y = row["hazards"]
    trial.append(
        f"| {arm} | {row['patients']} | {a} | {b} | {x:.6f} | {y:.6f} | {row['qaly']:.4f} |"
    )
trial.extend(
    [
        "",
        (
            f"The separate FY 2024 CMS extract has {data['cms_reports']:,} hospital reports. "
            f"The median reported average length of stay was {data['median_alos']:.3f} days "
            f"and median total costs were USD {data['median_cost']:,.0f}."
        ),
    ]
)
names = {"rust": "Rust", "clang": "Clang C", "numpy": "Python / NumPy", "r": "R"}
perf = [
    (
        f"{report['cpu']} · {report['host']} · {report['native_workers']} native workers · "
        f"{report['runs']} timed runs per engine after {report['warmups']} warmup"
    ),
    "",
    "| Workload | Engine | Median ms | Engine time / Rust | QALY sum | Absolute sum difference | Max draw difference |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for key, label in [("cholesky", "Cholesky"), ("bootstrap", "Paired bootstrap")]:
    for engine, rec in report[key].items():
        perf.append(
            f"| {label} | {names[engine]} | {rec['median_ms']:.4f} | "
            f"{rec['speedup_rust']:.4f}× | {rec['sum_qaly']} | "
            f"{rec['sum_abs_error']} | {rec['max_abs_error']} |"
        )
    lower, median, upper = report[key]["rust"]["quantiles"]
    trial.extend(
        [
            "",
            f"{label} QALYs had a median of {median:.4f} and a central 95% draw range of {lower:.4f} to {upper:.4f}.",
        ]
    )
if "survival_validation" in report:
    check = report["survival_validation"]
    trial.extend(
        [
            "",
            (
                f"Pooled five-year Kaplan–Meier OS was {check['rust']['km_5y']:.2%} "
                f"(Greenwood SE {check['rust']['greenwood_se']:.5f}, {int(check['rust']['at_risk'])} at risk). "
                f"The largest absolute difference across six checks against R survival {check['survival_version']} "
                f"was {max(check['abs_errors'].values()):.3g}."
            ),
        ]
    )
trial.extend(
    [
        "",
        "### Sensitivity to extrapolation",
        "",
        "These fits use the same pooled OS observations in days. Spline knots are log days. The ten- and twenty-year columns extend beyond the observed follow-up. AIC measures in-sample fit with a complexity penalty and cannot validate these tails. No population mortality floor is applied in this table.",
        "",
        "| Model | AIC | OS at 5 years | OS at 10 years | OS at 20 years |",
        "|---|---:|---:|---:|---:|",
    ]
)
for family, fit in data["os_models"].items():
    a, b, c = fit["survival"]
    trial.append(f"| `{family}` | {fit['aic']:.2f} | {a:.2%} | {b:.2%} | {c:.2%} |")
path = Path("README.md")
text = path.read_text()
for name, table in [("trial", trial), ("timings", perf)]:
    start = text.index(f"<!-- {name} -->") + len(f"<!-- {name} -->")
    end = text.index(f"<!-- /{name} -->", start)
    text = text[:start] + "\n\n" + "\n".join(table) + "\n\n" + text[end:]
path.write_text(text)
