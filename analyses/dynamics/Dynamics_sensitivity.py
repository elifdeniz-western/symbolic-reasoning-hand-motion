"""Parameter and single-sample control sensitivity of the existing dynamics bridge.

Run:     .venv/bin/python -B -m analyses.dynamics.Dynamics_sensitivity
Audit:   .venv/bin/python -B -m analyses.dynamics.Dynamics_sensitivity --replay RESULTS_DIRECTORY

The original trajectory, truncation allowance, and Z3 encoding are imported,
not rewritten. This script does not run the landmark analysis or HOL Light.
All parameter choices below are computational test settings, not physiological
reference ranges. Results are saved in a new timestamped directory on each run.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import csv
import statistics

from analyses.neutral_to_target import Neutral_target_activation_final as bridge


# 1. Prespecified experiment: independent damping and nonlinear torque coefficient

from project_paths import ROOT, DATA_DIR, source_path, source_matches
FPS_VALUES = (60, 120, 240, 480)
INERTIA = 0.0042
DAMPING_VALUES = (0.05, 0.075, 0.10, 0.15, 0.20)
K_FACTORS = (0.5, 0.75, 1.0, 1.5, 2.0)
DURATION_SECONDS = 0.10
CONTROL_TIME_SECONDS = 0.05
AMPLITUDES_DEG = tuple(float(f"{m}e{e}") for e in range(-9, 0)
                       for m in (1, 2, 5)) + (1.0,)
SOURCE_NAMES = (Path(__file__).name, "Neutral_target_activation_final.py",
                "Angle_calculation.py")


def make_cases():
    """Freeze k's reference value once, then vary mu and k independently."""
    reference_k = bridge.synthetic_k(math.radians(10), INERTIA, 0.10)
    cases = []
    for m, damping in enumerate(DAMPING_VALUES):
        for j, factor in enumerate(K_FACTORS):
            cases.append({"case": f"grid_m{m + 1}_k{j + 1}", "group": "parameter_grid",
                          "inertia": INERTIA, "damping": damping,
                          "k": reference_k * factor, "k_factor": factor})
    for name, inertia, damping in (("P1", 0.0042, 0.10), ("P2", 0.0050, 0.08),
                                   ("P3", 0.0035, 0.12)):
        cases.append({"case": name, "group": "original_reference",
                      "inertia": inertia, "damping": damping,
                      "k": bridge.synthetic_k(math.radians(10), inertia, damping),
                      "k_factor": None})
    return cases


def sample_trajectory(case, fps):
    """Use a common physical window for the new grid; reproduce old timing separately."""
    dt = 1.0 / fps
    if case["group"] == "original_reference":
        n = max(5, int(round(0.075 * fps)) + 1)
        control_index = n // 2
    else:
        n = int(round(DURATION_SECONDS * fps)) + 1
        control_index = int(round(CONTROL_TIME_SECONDS * fps))
        if not math.isclose(control_index * dt, CONTROL_TIME_SECONDS, abs_tol=1e-14):
            raise ValueError("The control time must lie on the sampling grid.")
    if not 0 < control_index < n - 1:
        raise ValueError("The control must alter an interior sample.")
    samples = [bridge.closed_form_theta(i * dt, case["inertia"], case["damping"],
                                        case["k"]) for i in range(n)]
    if not all(math.isfinite(v) for v in samples):
        raise ValueError("Nonfinite reference trajectory.")
    return dt, samples, control_index


# 2. Independent rational audit of the actual decimal constants sent to Z3

def encoded_residual_audit(samples, dt, inertia, damping, k, allowance):
    """Evaluate the fixed-sample formula exactly over its encoded rational constants.

    This checks agreement with Z3, not rounding of the real closed-form solution
    or physiological validity. The original encoding fixes every theta_i.
    """
    rational = lambda x: Fraction(bridge._decimal(x))
    values = [rational(x) for x in samples]
    I, mu, neg_k = rational(inertia), rational(damping), rational(-k)
    linear = rational(6 * damping**2 / (25 * inertia))
    velocity_denominator, acceleration_denominator = rational(2 * dt), rational(dt * dt)
    residuals = []
    for i in range(1, len(values) - 1):
        velocity = (values[i + 1] - values[i - 1]) / velocity_denominator
        acceleration = (values[i + 1] - 2 * values[i] + values[i - 1]) / acceleration_denominator
        residuals.append(I * acceleration + mu * velocity + neg_k * values[i]**2
                         + linear * values[i])
    maximum = max(abs(r) for r in residuals)
    expected_status = "SAT" if maximum <= rational(allowance) else "UNSAT"
    return expected_status, float(maximum)


def evaluate_samples(samples, dt, case, allowance):
    """Call the unmodified bridge solver and check it using separate exact arithmetic."""
    I, mu, k = case["inertia"], case["damping"], case["k"]
    status = bridge.z3_discrete_ode(samples, dt, I, mu, k, allowance)
    expected, encoded_max = encoded_residual_audit(samples, dt, I, mu, k, allowance)
    numerical_max = max(abs(bridge.ode_residual(samples, i, dt, I, mu, k))
                        for i in range(1, len(samples) - 1))
    return {"z3_status": status, "rational_expected_status": expected,
            "solver_audit_mismatch": status != "UNKNOWN" and status != expected,
            "max_residual": numerical_max, "max_encoded_residual": encoded_max,
            "residual_to_allowance": numerical_max / allowance}


def run_case(case, amplitudes):
    references, controls, inputs = [], [], []
    previous = None
    for fps in FPS_VALUES:
        dt, samples, index = sample_trajectory(case, fps)
        allowance = bridge.truncation_bound(dt, case["inertia"], case["damping"], case["k"])
        if not math.isfinite(allowance) or allowance <= 0:
            raise ValueError("Invalid truncation allowance.")
        context = {**case, "fps": fps, "dt_seconds": dt, "sample_count": len(samples),
                   "actual_duration_seconds": (len(samples) - 1) * dt,
                   "control_index": index, "control_time_seconds": index * dt,
                   "initial_angle_deg": math.degrees(samples[0]), "allowance": allowance}
        inputs.append({**context, "samples_rad": samples})
        reference = {**context, **evaluate_samples(samples, dt, case, allowance)}
        reference["observed_order"] = None
        if previous is not None and min(previous["max_residual"], reference["max_residual"]) > 0:
            reference["observed_order"] = math.log(previous["max_residual"] / reference["max_residual"]) / math.log(fps / previous["fps"])
        references.append(reference)
        previous = reference
        for sign in (-1, 1):
            for magnitude in amplitudes:
                perturbed = list(samples)
                delta_rad = math.radians(sign * magnitude)
                perturbed[index] += delta_rad
                controls.append({**context, "sign": sign, "amplitude_deg": magnitude,
                                 "requested_delta_rad": delta_rad,
                                 "altered_sample_rad": perturbed[index],
                                 "realized_delta_rad": perturbed[index] - samples[index],
                                 **evaluate_samples(perturbed, dt, case, allowance)})
    return references, controls, inputs


# 3. Summaries: never interpret UNKNOWN as acceptance or rejection

def transition_summary(rows):
    ordered = sorted(rows, key=lambda row: row["amplitude_deg"])
    rejected = [row["amplitude_deg"] for row in ordered if row["z3_status"] == "UNSAT"]
    accepted = [row["amplitude_deg"] for row in ordered if row["z3_status"] == "SAT"]
    first = min(rejected, default=None)
    below = [a for a in accepted if first is not None and a < first]
    return {"smallest_tested_rejected_deg": first,
            "largest_tested_accepted_deg": max(accepted, default=None),
            "largest_accepted_below_first_rejection_deg": max(below, default=None),
            "rejected_at_grid_minimum": first == ordered[0]["amplitude_deg"] if first is not None else False,
            "acceptance_after_rejection": any(a > first for a in accepted) if first is not None else False,
            "unknown_controls": sum(row["z3_status"] == "UNKNOWN" for row in ordered)}


def summarize(references, controls):
    transitions = []
    for ref in references:
        for sign in (-1, 1):
            selected = [c for c in controls if (c["case"], c["fps"], c["sign"]) ==
                        (ref["case"], ref["fps"], sign)]
            transitions.append({key: ref[key] for key in ("case", "group", "inertia", "damping", "k", "fps")} |
                               {"sign": sign, "reference_z3_status": ref["z3_status"],
                                **transition_summary(selected)})
    rate_rows, rejection_rows = [], []
    for group in ("parameter_grid", "original_reference"):
        for fps in FPS_VALUES:
            refs = [r for r in references if r["group"] == group and r["fps"] == fps]
            if not refs:
                continue
            ctrls = [r for r in controls if r["group"] == group and r["fps"] == fps]
            one_degree = [r for r in ctrls if r["amplitude_deg"] == 1.0]
            trans = [r for r in transitions if r["group"] == group and r["fps"] == fps]
            minima = [r["smallest_tested_rejected_deg"] for r in trans if r["smallest_tested_rejected_deg"] is not None]
            rate_rows.append({"group": group, "fps": fps, "reference_checks": len(refs),
                              "reference_sat": sum(r["z3_status"] == "SAT" for r in refs),
                              "reference_unsat": sum(r["z3_status"] == "UNSAT" for r in refs),
                              "reference_unknown": sum(r["z3_status"] == "UNKNOWN" for r in refs),
                              "min_residual_to_allowance": min(r["residual_to_allowance"] for r in refs),
                              "max_residual_to_allowance": max(r["residual_to_allowance"] for r in refs),
                              "one_degree_controls": len(one_degree),
                              "one_degree_rejected": sum(r["z3_status"] == "UNSAT" for r in one_degree),
                              "min_smallest_tested_rejected_deg": min(minima, default=None),
                              "max_smallest_tested_rejected_deg": max(minima, default=None),
                              "sign_case_series_without_rejection": len(trans) - len(minima),
                              "control_unknown": sum(r["z3_status"] == "UNKNOWN" for r in ctrls)})
            for amplitude in sorted({r["amplitude_deg"] for r in ctrls}):
                selected = [r for r in ctrls if r["amplitude_deg"] == amplitude]
                rejection_rows.append({"group": group, "fps": fps, "amplitude_deg": amplitude,
                                       "checks": len(selected),
                                       "sat": sum(r["z3_status"] == "SAT" for r in selected),
                                       "unsat": sum(r["z3_status"] == "UNSAT" for r in selected),
                                       "unknown": sum(r["z3_status"] == "UNKNOWN" for r in selected)})
    return transitions, rate_rows, rejection_rows


# 4. Reproducible outputs and two readable figures

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_figures(output, references, rejection_rows):
    os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib-cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 300})
    grid = [r for r in references if r["group"] == "parameter_grid"]
    if not grid:
        return
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    groups = [[r["residual_to_allowance"] for r in grid if r["fps"] == fps] for fps in FPS_VALUES]
    x = list(range(len(FPS_VALUES)))
    ax.fill_between(x, [min(g) for g in groups], [max(g) for g in groups], alpha=.20, color="#2166ac", label="Range across parameter combinations")
    ax.plot(x, [statistics.median(g) for g in groups], "o-", color="#2166ac", label="Median across parameter combinations")
    ax.axhline(1, color="#b2182b", linestyle="--", label="Truncation allowance")
    ax.set(xticks=x, xticklabels=FPS_VALUES, xlabel="Sampling rate (fps)",
           ylabel="Maximum residual / truncation allowance", yscale="log",
           title="Reference trajectory consistency")
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=9, loc="best")
    for extension in ("png", "svg"):
        fig.savefig(output / "figures" / f"reference_consistency.{extension}")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 4.5), layout="constrained")
    for fps, color in zip(FPS_VALUES, ("#2166ac", "#d95f02", "#1b9e77", "#7570b3")):
        rows = [r for r in rejection_rows if r["group"] == "parameter_grid" and r["fps"] == fps]
        ax.plot([r["amplitude_deg"] for r in rows], [100 * r["unsat"] / r["checks"] for r in rows], "o-", color=color, markersize=3, label=f"{fps} fps")
    ax.set(xscale="log", ylim=(-3, 103), xlabel="Single-sample alteration magnitude (degrees)",
           ylabel="Test cases rejected by Z3 (%)", title="Control rejection across tested parameters")
    ax.grid(alpha=.2)
    ax.legend(title="Sampling rate", fontsize=9)
    for extension in ("png", "svg"):
        fig.savefig(output / "figures" / f"control_rejection.{extension}")
    plt.close(fig)


def write_latex_table(path, rows):
    def scientific(value):
        coefficient, exponent = f"{value:.1e}".split("e")
        return rf"{float(coefficient):g}\times10^{{{int(exponent)}}}"

    lines = [r"\begin{table}[t]", r"\centering", r"\small",
             r"\caption{Dynamic consistency and single-sample control sensitivity.}",
             r"\label{tab:dynamic_sensitivity}", r"\begin{tabular}{rrrr}", r"\hline",
             r"fps & Reference SAT & $1^{\circ}$ rejected & Smallest tested rejection ($^{\circ}$) \\", r"\hline"]
    for row in rows:
        if row["group"] != "parameter_grid":
            continue
        lo, hi = row["min_smallest_tested_rejected_deg"], row["max_smallest_tested_rejected_deg"]
        span = "--" if lo is None else (f"${scientific(lo)}$" if lo == hi
                                       else f"${scientific(lo)}$--${scientific(hi)}$")
        lines.append(f"{row['fps']} & {row['reference_sat']}/{row['reference_checks']} & "
                     f"{row['one_degree_rejected']}/{row['one_degree_controls']} & {span} " + r"\\")
    lines += [r"\hline", r"\end{tabular}", r"\par\smallskip",
              r"\footnotesize Ranges summarize the smallest tested rejected magnitude across parameter combinations and both perturbation signs. They are not universal detection thresholds.",
              r"\end{table}"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_experiment(args):
    cases = make_cases()
    if args.smoke:
        cases = [c for c in cases if c["case"] in ("grid_m3_k3", "P1")]
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    output = args.output_dir.resolve() / stamp
    output.mkdir(parents=True, exist_ok=False)
    for folder in ("data", "tables", "figures"):
        (output / folder).mkdir()
    source_hashes = {name: sha256(source_path(name)) for name in SOURCE_NAMES}
    protocol = {"created_utc": stamp, "mode": "smoke" if args.smoke else "full",
                "python": platform.python_version(), "z3_backend": bridge.angle.Z3_BACKEND,
                "source_sha256": source_hashes, "cases": cases, "fps": FPS_VALUES,
                "amplitudes_deg": AMPLITUDES_DEG, "signs": [-1, 1],
                "grid_duration_seconds": DURATION_SECONDS, "grid_control_time_seconds": CONTROL_TIME_SECONDS,
                "reference_timing": "Original n=max(5, round(0.075*fps)+1), control index=n//2",
                "solver_timeout_ms": bridge.Z3_TIMEOUT_MS, "solver_retry_timeout_ms": bridge.Z3_RETRY_TIMEOUT_MS,
                "workers": args.workers, "initial_angle_fixed_in_parameter_grid": False,
                "k_reference": bridge.synthetic_k(math.radians(10), INERTIA, .1),
                "scope": "Computational parameter grid, not physiological ranges. Controls alter one interior sample. Rejection percentages are fractions of deterministic tests, not detection probabilities. HOL Light is not invoked."}
    try:
        import z3
        protocol["z3_version"] = z3.get_version_string()
    except ImportError:
        protocol["z3_version"] = "libz3 backend"
    write_json(output / "protocol.json", protocol)
    print(f"Output: {output}", flush=True)
    references, controls, inputs, errors = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        pending = {executor.submit(run_case, case, AMPLITUDES_DEG): case for case in cases}
        for completed, future in enumerate(as_completed(pending), 1):
            case = pending[future]
            try:
                refs, ctrls, records = future.result()
                references.extend(refs)
                controls.extend(ctrls)
                inputs.extend(records)
            except Exception as error:
                errors.append({"case": case["case"], "error": repr(error)})
            print(f"Completed {completed}/{len(cases)}: {case['case']}", flush=True)
    references.sort(key=lambda r: (r["group"], r["case"], r["fps"]))
    controls.sort(key=lambda r: (r["group"], r["case"], r["fps"], r["sign"], r["amplitude_deg"]))
    inputs.sort(key=lambda r: (r["group"], r["case"], r["fps"]))
    transitions, rate_rows, rejection_rows = summarize(references, controls)
    write_json(output / "data" / "input_trajectories.json", inputs)
    write_json(output / "data" / "reference_checks.json", references)
    write_json(output / "data" / "control_checks.json", controls)
    for name, rows in (("reference_checks", references), ("control_checks", controls)):
        write_csv(output / "data" / f"{name}.csv", rows)
    for name, rows in (("sampling_rate_summary", rate_rows), ("control_transitions", transitions),
                       ("rejection_by_amplitude", rejection_rows)):
        write_csv(output / "tables" / f"{name}.csv", rows)
    mismatches = sum(r["solver_audit_mismatch"] for r in references + controls)
    unknowns = sum(r["z3_status"] == "UNKNOWN" for r in references + controls)
    sources_unchanged = all(sha256(source_path(name)) == digest for name, digest in source_hashes.items())
    summary = {"mode": protocol["mode"], "parameter_cases": len(cases),
               "reference_checks": len(references), "reference_sat": sum(r["z3_status"] == "SAT" for r in references),
               "control_checks": len(controls), "unknown_queries": unknowns,
               "rational_audit_mismatches": mismatches, "sources_unchanged": sources_unchanged,
               "incomplete": bool(errors) or len(references) != 4 * len(cases),
               "nonmonotone_control_series": sum(r["acceptance_after_rejection"] for r in transitions),
               "left_censored_control_series": sum(r["rejected_at_grid_minimum"] for r in transitions),
               "sampling_rate_summary": rate_rows, "errors": errors}
    try:
        make_figures(output, references, rejection_rows)
        write_latex_table(output / "tables" / "dynamic_sensitivity.tex", rate_rows)
    except Exception as error:
        summary["report_error"] = repr(error)
    summary["run_valid"] = not (summary["incomplete"] or mismatches or not sources_unchanged or summary.get("report_error"))
    write_json(output / "summary.json", summary)
    report = ["DYNAMIC PARAMETER AND CONTROL SENSITIVITY", f"Run complete and internally consistent: {summary['run_valid']}",
              f"Parameter cases: {len(cases)} (including original references)",
              f"Reference SAT: {summary['reference_sat']}/{len(references)}",
              f"Altered-trajectory checks: {len(controls)}", f"Solver UNKNOWN: {unknowns}",
              f"Exact rational audit mismatches: {mismatches}", "",
              "New parameter grid (original reference cases are reported separately):"]
    for row in rate_rows:
        if row["group"] == "parameter_grid":
            report.append(f"{row['fps']} fps: reference SAT {row['reference_sat']}/{row['reference_checks']}; "
                          f"1-degree controls rejected {row['one_degree_rejected']}/{row['one_degree_controls']}; "
                          f"smallest tested rejected magnitude range {row['min_smallest_tested_rejected_deg']} to {row['max_smallest_tested_rejected_deg']} deg")
    report += ["", "Rejection ranges apply to the tested single-sample controls, not general motion-detection thresholds.",
               f"Results: {output}"]
    (output / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    manifest = {str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*"))
                if p.is_file() and "plot_cache" not in p.parts}
    write_json(output / "artifact_manifest.json", manifest)
    print("\n".join(report), flush=True)
    return 0 if summary["run_valid"] and unknowns == 0 and summary["reference_sat"] == len(references) else 1


# 5. Replay saved inputs without repeating unrelated hand analyses

def replay(directory, rerun_z3=False):
    directory = directory.resolve()
    manifest = json.loads((directory / "artifact_manifest.json").read_text())
    for name, digest in manifest.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or sha256(path) != digest:
            raise ValueError(f"Artifact hash mismatch: {name}")
    protocol = json.loads((directory / "protocol.json").read_text())
    if any(not source_matches(name, digest) for name, digest in protocol["source_sha256"].items()):
        raise ValueError("Source files differ from the saved experiment.")
    inputs = {(r["case"], r["fps"]): r for r in json.loads((directory / "data/input_trajectories.json").read_text())}
    references = json.loads((directory / "data/reference_checks.json").read_text())
    controls = json.loads((directory / "data/control_checks.json").read_text())
    for row in references + controls:
        data = inputs[row["case"], row["fps"]]
        samples = list(data["samples_rad"])
        if "altered_sample_rad" in row:
            samples[data["control_index"]] = row["altered_sample_rad"]
        expected, maximum = encoded_residual_audit(samples, data["dt_seconds"], data["inertia"],
                                                  data["damping"], data["k"], data["allowance"])
        if expected != row["rational_expected_status"] or maximum != row["max_encoded_residual"]:
            raise ValueError("Saved rational residual audit differs on replay.")
        if row["z3_status"] != "UNKNOWN" and row["z3_status"] != expected:
            raise ValueError("Saved Z3 result disagrees with the encoded rational constraints.")
        if rerun_z3:
            actual = bridge.z3_discrete_ode(samples, data["dt_seconds"], data["inertia"],
                                            data["damping"], data["k"], data["allowance"])
            if actual != row["z3_status"]:
                raise ValueError(f"Z3 replay differs: {actual} versus {row['z3_status']}")
    print(f"Replay passed: {len(references) + len(controls)} exact rational checks; "
          f"Z3 rerun: {rerun_z3}.")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/analyses/dynamics")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke", action="store_true", help="Only the central grid case and original P1.")
    parser.add_argument("--replay", type=Path, help="Audit a saved run and its artifact hashes.")
    parser.add_argument("--replay-z3", action="store_true", help="Also rerun every saved Z3 query during replay.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.replay_z3 and args.replay is None:
        parser.error("--replay-z3 requires --replay")
    return replay(args.replay, args.replay_z3) if args.replay else run_experiment(args)


if __name__ == "__main__":
    raise SystemExit(main())
