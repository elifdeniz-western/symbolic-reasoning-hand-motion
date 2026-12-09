"""Z3-free sampling baseline for comparison with Angle_calculation.py.

This script reuses the same pose, nonlinear angle calculations, uncertainty
constraints, and proposed-method configuration.  The baseline itself uses no
Z3: it draws random landmark perturbations, projects them toward the geometry
constraints, validates them against the original nonlinear constraints, and
checks the resulting joint angles directly.

A failure to find a witness is reported only as a sampling result.  It is not
interpreted as a robustness certificate.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from hand_kinematics import Angle_calculation as ac


DEFAULT_SAMPLE_BUDGETS = (100,250,500,1000)
DEFAULT_NUMBER_OF_SEEDS = 3


@dataclass(frozen=True)
class PythonBaselineDofResult:
    key: ac.AngleKey
    local_radius_mm: Optional[float]
    local_successful_seeds: int
    full_successful_seeds: int
    best_local_witness_angle: Optional[float]
    best_local_witness_radius_mm: Optional[float]
    best_full_witness_angle: Optional[float]
    best_full_witness_radius_mm: Optional[float]


@dataclass(frozen=True)
class SamplingBudgetResult:
    samples_per_radius_per_seed: int
    local_witness_counts_by_seed: Tuple[int,...]
    full_domain_witness_counts_by_seed: Tuple[int,...]
    common_local_max_counts_by_seed: Tuple[int,...]
    full_domain_max_counts_by_seed: Tuple[int,...]
    local_witness_union: Tuple[str,...]
    full_domain_witness_union: Tuple[str,...]


@dataclass(frozen=True)
class PythonBaselineResult:
    sample_budgets: Tuple[int,...]
    seeds: Tuple[int,...]
    attempted_by_radius: Mapping[float,int]
    feasible_by_radius: Mapping[float,int]
    median_actual_radius_by_radius: Mapping[float,float]
    max_actual_radius_by_radius: Mapping[float,float]
    dof_results: Tuple[PythonBaselineDofResult,...]
    common_local_radius_mm: Optional[float]
    common_local_max_counts: Tuple[int,...]
    common_local_best_keys: Tuple[str,...]
    full_radius_mm: float
    full_radius_max_counts: Tuple[int,...]
    full_radius_best_keys: Tuple[str,...]
    budget_results: Tuple[SamplingBudgetResult,...]


def random_landmark_ball_delta(rng: np.random.Generator, radius: float) -> np.ndarray:
    """Draw one independent, volume-uniform 3-D ball sample per landmark."""
    directions=rng.normal(size=(21,3))
    norms=np.linalg.norm(directions,axis=1,keepdims=True)
    directions/=np.maximum(norms,ac.EPS)
    magnitudes=float(radius)*np.cbrt(rng.random((21,1)))
    return directions*magnitudes


def backoff_to_exact_geometry(
    points: np.ndarray,
    delta: np.ndarray,
    radius: float,
    segment_tolerance: float,
) -> Optional[np.ndarray]:
    """Scale a projected candidate down until the exact constraints hold."""
    candidate=np.asarray(delta,dtype=float)
    if ac._valid_global(points,candidate,radius,segment_tolerance):
        return candidate
    scale=1.0
    for _ in range(80):
        scale*=0.95
        reduced=candidate*scale
        if ac._valid_global(points,reduced,radius,segment_tolerance):
            return reduced
    return None


def run_python_sampling_baseline(
    points: np.ndarray,
    handedness: str,
    nominal: Mapping[ac.AngleKey,float],
    selected_radii: Mapping[ac.AngleKey,Optional[float]],
    full_radius: float,
    segment_tolerance: float,
    sample_budgets: Sequence[int],
    seeds: Sequence[int],
    common_local_radius: Optional[float],
) -> PythonBaselineResult:
    """Run a cumulative constrained-sampling budget sweep without Z3."""
    budgets=tuple(sorted(set(int(budget) for budget in sample_budgets)))
    if not budgets or budgets[0]<=0:
        raise ValueError("Python baseline budgets must be positive")
    seed_values=tuple(int(seed) for seed in seeds)
    if not seed_values:
        raise ValueError("Python baseline requires at least one seed")
    maximum_budget=budgets[-1]

    keys=tuple(nominal)
    radii={float(full_radius)}
    radii.update(float(radius) for radius in selected_radii.values() if radius is not None)
    if common_local_radius is not None:
        radii.add(float(common_local_radius))
    ordered_radii=tuple(sorted(radii))
    geometry=ac.geometry_matrix(points)

    local_success={key:0 for key in keys}
    full_success={key:0 for key in keys}
    best_local: Dict[ac.AngleKey,Tuple[float,float]]={}
    best_full: Dict[ac.AngleKey,Tuple[float,float]]={}
    attempted={radius:0 for radius in ordered_radii}
    feasible={radius:0 for radius in ordered_radii}
    actual_radii: Dict[float,List[float]]={radius:[] for radius in ordered_radii}
    common_counts=[]
    full_counts=[]
    best_common_keys: Tuple[str,...]=tuple()
    best_full_keys: Tuple[str,...]=tuple()
    budget_local_counts={budget:[] for budget in budgets}
    budget_full_counts={budget:[] for budget in budgets}
    budget_common_counts={budget:[] for budget in budgets}
    budget_full_max_counts={budget:[] for budget in budgets}
    budget_local_union={budget:set() for budget in budgets}
    budget_full_union={budget:set() for budget in budgets}

    for seed_index,seed in enumerate(seed_values):
        local_seen=set()
        full_seen=set()
        seed_common_count=0
        seed_full_count=0
        generators={
            radius:np.random.default_rng(
                seed+1000003*(seed_index+1)+1009*int(round(1000*radius))
            )
            for radius in ordered_radii
        }
        local_keys_by_radius={
            radius:tuple(
                key for key in keys
                if selected_radii.get(key) is not None
                and abs(float(selected_radii[key])-radius)<=1e-12
            )
            for radius in ordered_radii
        }

        for sample_number in range(1,maximum_budget+1):
            for radius in ordered_radii:
                attempted[radius]+=1
                delta=random_landmark_ball_delta(generators[radius],radius)
                delta=ac.project_delta_to_geometry(
                    delta,geometry,segment_tolerance,radius
                )
                delta=backoff_to_exact_geometry(
                    points,delta,radius,segment_tolerance
                )
                if delta is None:
                    continue
                if not ac._valid_global(points,delta,radius,segment_tolerance):
                    continue
                try:
                    raw_angles=ac.calculate_raw_angles(points+delta,handedness)
                except ValueError:
                    continue

                feasible[radius]+=1
                actual_radius=float(np.max(np.linalg.norm(delta,axis=1)))
                actual_radii[radius].append(actual_radius)
                outside=[]
                changed=[]

                for key in keys:
                    value=raw_angles.get(key)
                    if value is None:
                        continue
                    angle=ac._wrap_deg(float(value))
                    lower,upper=ac.rom_interval(*key)
                    nominal_inside=ac._inside(float(nominal[key]),lower,upper)
                    current_inside=ac._inside(angle,lower,upper)
                    if not current_inside:
                        outside.append(f"{key[0]}:{key[1]}")
                    if current_inside!=nominal_inside:
                        changed.append((key,angle))

                for key,angle in changed:
                    if key in local_keys_by_radius[radius]:
                        local_seen.add(key)
                        previous=best_local.get(key)
                        if previous is None or actual_radius<previous[1]:
                            best_local[key]=(angle,actual_radius)
                    full_seen.add(key)
                    previous=best_full.get(key)
                    if previous is None or actual_radius<previous[1]:
                        best_full[key]=(angle,actual_radius)

                if common_local_radius is not None and abs(
                    radius-float(common_local_radius)
                )<=1e-12:
                    seed_common_count=max(seed_common_count,len(outside))
                    if len(outside)>len(best_common_keys):
                        best_common_keys=tuple(outside)
                seed_full_count=max(seed_full_count,len(outside))
                if len(outside)>len(best_full_keys):
                    best_full_keys=tuple(outside)

            if sample_number in budget_local_counts:
                budget_local_counts[sample_number].append(len(local_seen))
                budget_full_counts[sample_number].append(len(full_seen))
                budget_common_counts[sample_number].append(seed_common_count)
                budget_full_max_counts[sample_number].append(seed_full_count)
                budget_local_union[sample_number].update(local_seen)
                budget_full_union[sample_number].update(full_seen)

        for key in local_seen:
            local_success[key]+=1
        for key in full_seen:
            full_success[key]+=1
        if common_local_radius is not None:
            common_counts.append(seed_common_count)
        full_counts.append(seed_full_count)

    dof_results=[]
    for key in keys:
        local=best_local.get(key)
        full=best_full.get(key)
        dof_results.append(PythonBaselineDofResult(
            key=key,
            local_radius_mm=selected_radii.get(key),
            local_successful_seeds=local_success[key],
            full_successful_seeds=full_success[key],
            best_local_witness_angle=None if local is None else local[0],
            best_local_witness_radius_mm=None if local is None else local[1],
            best_full_witness_angle=None if full is None else full[0],
            best_full_witness_radius_mm=None if full is None else full[1],
        ))

    median_actual={
        radius:(float(np.median(values)) if values else float("nan"))
        for radius,values in actual_radii.items()
    }
    max_actual={
        radius:(float(np.max(values)) if values else float("nan"))
        for radius,values in actual_radii.items()
    }
    budget_results=tuple(
        SamplingBudgetResult(
            samples_per_radius_per_seed=budget,
            local_witness_counts_by_seed=tuple(budget_local_counts[budget]),
            full_domain_witness_counts_by_seed=tuple(budget_full_counts[budget]),
            common_local_max_counts_by_seed=tuple(budget_common_counts[budget]),
            full_domain_max_counts_by_seed=tuple(budget_full_max_counts[budget]),
            local_witness_union=tuple(
                f"{key[0]}:{key[1]}" for key in keys
                if key in budget_local_union[budget]
            ),
            full_domain_witness_union=tuple(
                f"{key[0]}:{key[1]}" for key in keys
                if key in budget_full_union[budget]
            ),
        )
        for budget in budgets
    )
    return PythonBaselineResult(
        sample_budgets=budgets,
        seeds=seed_values,
        attempted_by_radius=attempted,
        feasible_by_radius=feasible,
        median_actual_radius_by_radius=median_actual,
        max_actual_radius_by_radius=max_actual,
        dof_results=tuple(dof_results),
        common_local_radius_mm=None if common_local_radius is None else float(common_local_radius),
        common_local_max_counts=tuple(common_counts),
        common_local_best_keys=best_common_keys,
        full_radius_mm=float(full_radius),
        full_radius_max_counts=tuple(full_counts),
        full_radius_best_keys=best_full_keys,
        budget_results=budget_results,
    )


def comparison_table(
    baseline: PythonBaselineResult,
    proposed_rows: Sequence[ac.VerificationRow],
) -> str:
    proposed={(row.joint,row.movement):row for row in proposed_rows}
    number_of_seeds=len(baseline.seeds)
    body=[]
    for result in baseline.dof_results:
        proposed_row=proposed[result.key]
        finger,joint=ac.joint_parts(result.key[0])
        body.append([
            f"{finger} {joint} {ac.movement_label(result.key[1])}",
            "--" if result.local_radius_mm is None else f"{result.local_radius_mm:.2f}",
            f"{result.local_successful_seeds}/{number_of_seeds}",
            f"{result.full_successful_seeds}/{number_of_seeds}",
            ac._label(proposed_row.outer_solver_result),
            ac._label(proposed_row.inner_solver_result),
            ac._label(proposed_row.uncertainty_result),
        ])
    return ac.render_table(
        [
            "DOF","Local r","Python local witness seeds",
            "Python full-domain witness seeds","Outer Z3","Inner Z3",
            "Proposed final result",
        ],
        body,
    )


def budget_sweep_table(baseline: PythonBaselineResult) -> str:
    number_of_radii=len(baseline.attempted_by_radius)
    body=[]
    for result in baseline.budget_results:
        body.append([
            result.samples_per_radius_per_seed,
            result.samples_per_radius_per_seed*number_of_radii,
            "/".join(map(str,result.local_witness_counts_by_seed)),
            "/".join(map(str,result.full_domain_witness_counts_by_seed)),
            "/".join(map(str,result.common_local_max_counts_by_seed)),
            "/".join(map(str,result.full_domain_max_counts_by_seed)),
        ])
    return ac.render_table(
        [
            "N/radius/seed","Total/seed","Local witness DOFs by seed",
            "Full-domain witness DOFs by seed","Common-local max by seed",
            "Full-domain max by seed",
        ],
        body,
    )


def print_comparison(
    baseline: PythonBaselineResult,
    proposed_rows: Sequence[ac.VerificationRow],
    global_result: ac.GlobalResult,
) -> None:
    print("\nPYTHON SAMPLING AND Z3 COMPARISON")
    print("Baseline method: constrained nonlinear random sampling without Z3.")
    print(f"Cumulative sample budgets per radius per seed: {', '.join(map(str,baseline.sample_budgets))}")
    print(f"Seeds: {', '.join(map(str,baseline.seeds))}")
    print("All tested radii are included when reporting full-domain witnesses.")
    for radius in sorted(baseline.attempted_by_radius):
        rejected=baseline.attempted_by_radius[radius]-baseline.feasible_by_radius[radius]
        print(
            f"  r={radius:g} mm: attempted={baseline.attempted_by_radius[radius]}, "
            f"exact-feasible={baseline.feasible_by_radius[radius]}, "
            f"rejected={rejected}, "
            f"achieved-r median/max="
            f"{baseline.median_actual_radius_by_radius[radius]:.3f}/"
            f"{baseline.max_actual_radius_by_radius[radius]:.3f} mm"
        )

    print("\nSAMPLING-BUDGET SWEEP")
    print(budget_sweep_table(baseline))
    print("\n"+comparison_table(baseline,proposed_rows))
    nominal_count=sum(
        row.nominal_result=="EXCEEDS_ROM_MAXIMA" for row in proposed_rows
    )
    print("\nWHOLE-HAND COMPARISON")
    print(f"Nominal Python pointwise ROM violations: {nominal_count}")
    if baseline.common_local_radius_mm is not None:
        print(
            f"Python sampled maximum simultaneous violations at common local "
            f"r={baseline.common_local_radius_mm:g} mm by seed: "
            +", ".join(map(str,baseline.common_local_max_counts))
        )
        print(
            "Python best common-local violation keys: "
            +(', '.join(baseline.common_local_best_keys) or 'none')
        )
    print(
        f"Python sampled maximum simultaneous violations within full "
        f"r<={baseline.full_radius_mm:g} mm domain by seed: "
        +", ".join(map(str,baseline.full_radius_max_counts))
    )
    print(
        "Python best full-domain violation keys: "
        +(', '.join(baseline.full_radius_best_keys) or 'none')
    )
    exact_maximum=global_result.local_surrogate_exact_maximum
    print(
        "Z3 local outer-surrogate exact maximum: "
        +(str(exact_maximum) if exact_maximum is not None else "unresolved")
    )
    print(
        f"Z3-seeded nonlinear local lower bound: "
        f"{global_result.z3_seeded_exact_lower_bound}"
    )
    print(
        f"Proposed full-radius nonlinear lower bound: "
        f"{global_result.full_radius_exact_lower_bound}"
    )
    print(
        "Interpretation: a sampled Python witness proves existence after exact "
        "validation. Failure to find a counterexample within the sampling "
        "budget is reported as NOT FOUND and is not a robustness result. "
        "Outer-Z3 UNSAT is an exclusion result for the encoded local surrogate, "
        "conditional on the empirical remainder model."
    )
    print(
        "Seed frequencies measure search repeatability under this sampling "
        "budget; they are not probabilities of ROM violation."
    )


def proposed_reference_results():
    """Recompute the proposed-method results used as the comparison reference."""
    pose=ac.POSE_242499_2324
    points=ac.validate_points(np.asarray(pose["points"],dtype=float))
    handedness=str(pose["handedness"])
    angle_rows=ac.build_angle_rows(points,handedness)
    nominal={
        (row.joint,row.movement):float(row.angle_deg)
        for row in angle_rows
        if row.z3_eligible and row.angle_deg is not None
    }
    if set(nominal)!=set(ac.VERIFIED_DOF_KEYS):
        raise RuntimeError("Verified DOF set does not match Angle_calculation.py")

    jacobian=ac.numerical_angle_jacobian(
        points,handedness,list(nominal),ac.DEFAULT_FD_STEP_MM
    )
    selected_radii,selected_remainders,audit=ac.adaptive_local_remainder_analysis(
        points,
        handedness,
        nominal,
        jacobian,
        ac.DEFAULT_LANDMARK_RADIUS_MM,
        ac.DEFAULT_ADAPTIVE_SURROGATE_RADII_MM,
        ac.FULL_ANALYSIS_REMAINDER_STAGES,
        ac.DEFAULT_REMAINDER_SEEDS,
        ac.FULL_ANALYSIS_HELDOUT_REMAINDER_SAMPLES,
        ac.DEFAULT_HELDOUT_SEEDS,
        ac.DEFAULT_REMAINDER_SAFETY_FACTOR,
        ac.DEFAULT_REMAINDER_FLOOR_DEG,
        ac.DEFAULT_REMAINDER_STABILITY_REL,
        ac.DEFAULT_REMAINDER_STABILITY_ABS_DEG,
    )
    proposed_rows=ac.verify_all_dofs(
        points,
        handedness,
        angle_rows,
        nominal,
        jacobian,
        selected_radii,
        selected_remainders,
        ac.DEFAULT_LANDMARK_RADIUS_MM,
        ac.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
        ac.FULL_ANALYSIS_TIMEOUT_MS,
        32,
        ac.DEFAULT_RANDOM_SEED,
        ac.DEFAULT_INNER_WITNESS_MARGIN_SCALE,
    )
    global_result=ac.run_global_cardinality_analysis(
        points,
        handedness,
        nominal,
        jacobian,
        audit,
        ac.DEFAULT_LANDMARK_RADIUS_MM,
        ac.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
        ac.FULL_ANALYSIS_GLOBAL_TIMEOUT_MS,
        ac.FULL_ANALYSIS_GLOBAL_BOUNDARY_TIMEOUT_MS,
        ac.FULL_ANALYSIS_GLOBAL_MAX_QUERIES,
        ac.DEFAULT_GLOBAL_REFINEMENT_SAMPLES,
        ac.DEFAULT_RANDOM_SEED,
    )
    return (
        points,handedness,nominal,selected_radii,audit,
        proposed_rows,global_result,
    )


def parse_args(argv: Optional[Sequence[str]]=None) -> argparse.Namespace:
    parser=argparse.ArgumentParser(
        description="Compare Z3 verification with constrained Python sampling"
    )
    parser.add_argument(
        "--budgets",type=int,nargs="+",default=list(DEFAULT_SAMPLE_BUDGETS),
        help="cumulative samples per radius per seed (default: 100 250 500 1000)",
    )
    parser.add_argument(
        "--seeds",type=int,default=DEFAULT_NUMBER_OF_SEEDS,
        help="number of deterministic sampling seeds (default: %(default)s)",
    )
    args=parser.parse_args(argv)
    if not args.budgets or any(budget<=0 for budget in args.budgets):
        parser.error("--budgets must contain positive integers")
    if args.seeds<=0:
        parser.error("--seeds must be positive")
    return args


def main(argv: Optional[Sequence[str]]=None) -> None:
    args=parse_args(argv)
    if not ac.HAVE_Z3:
        raise RuntimeError("Install z3-solver to generate the Z3 reference results")

    print("Preparing the proposed-method reference results...")
    (
        points,handedness,nominal,selected_radii,audit,
        proposed_rows,global_result,
    )=proposed_reference_results()

    seeds=tuple(ac.DEFAULT_RANDOM_SEED+7919*i for i in range(args.seeds))
    baseline=run_python_sampling_baseline(
        points,
        handedness,
        nominal,
        selected_radii,
        ac.DEFAULT_LANDMARK_RADIUS_MM,
        ac.DEFAULT_SEGMENT_LENGTH_TOLERANCE_MM,
        args.budgets,
        seeds,
        audit.get("common_stable_local_radius_mm"),
    )
    print_comparison(baseline,proposed_rows,global_result)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nComparison cancelled.")
        raise SystemExit(130)
