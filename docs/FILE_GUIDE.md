# Code organisation

Start with the small `handmotion` interface or the command-line workflows in
`run.py`. These entry points call the same numerical implementation used by the
larger analyses.

## Find an operation

| Operation | File |
| --- | --- |
| Load a pose | `handmotion/poses.py` |
| Calculate nominal angles | `handmotion/angles.py` |
| Certify one joint | `handmotion/joint.py` |
| Bound simultaneous violations | `handmotion/whole_hand.py` |
| Check activation or co-movement | `handmotion/paired.py` |
| Save, replay and display results | `handmotion/results.py` |
| Run a complete small example | `examples/*.py` |
| Select a command-line workflow | `run.py`; [command guide](WORKFLOWS.md) |
| Reproduce the saved count summaries | `scripts/summarize_results.py` |
| Repeat a certification stage | `scripts/reproduce_certification.py` |

## Certificate data flow

```text
Pose + settings
  → input_builders.py       Construct an exact-valued task
  → records.py             Assemble the request and provenance
  → input_validation.py    Check the task
  → runners.py             Select the proof-search engine
  → refined.py             Bound one joint and subdivide if needed
     or extensions.py / focused.py for whole-hand and paired quantities
  → rom_checker.py         Check single-joint tree coverage
     or extension_checker.py for extension tasks
  → results.py             Display and save the record
```

Replay recomputes the task and compares its result, coverage and source hashes.
See [scope and limits](../README.md#scope-and-limits) for its interpretation.

## Mathematical implementation

| File | Responsibility |
| --- | --- |
| `hand_kinematics/Angle_calculation.py` | Landmark convention, joint angles, ROM, observability, numerical Jacobians, empirical remainders, Z3 queries and nonlinear validation |
| `certification/affine.py` | Shared uncertainty symbols and rigorous residual bounds |
| `certification/interval_engine.py` | Angle enclosures, geometric validity and angular-branch checks |
| `certification/constrained.py` | Coordinate boxes, geometric contraction and subdivision |
| `certification/refined.py` | Tighter geometric identities for single-joint certification |
| `certification/ball_bounds.py` | Linear-term bounds under Euclidean landmark displacement limits |
| `certification/extensions.py` | Whole-hand and paired bounds over shared configurations |
| `certification/focused.py` | Alternative subdivision priorities for paired scores |
| `validation/remainder/Certified_interval_arithmetic.py` | Outward-rounded arithmetic, including transcendental functions |
| `validation/remainder/Certified_remainder_pilot.py` | Exact basis construction, moving-palm bounds and error certification |
| `formal/finger_motion.ml` | HOL Light dynamic-model definitions and proofs |

Some internal filenames retain their original names to preserve compatibility
with analysis entry points and source provenance. Use `run.py` or `handmotion`
when starting a new calculation.

## Analysis directories

| Directory | Analysis |
| --- | --- |
| `analyses/representative_pose/` | Full single-pose uncertainty workflow |
| `analyses/dataset_102/` | Nominal and batch dataset analysis |
| `analyses/neutral_to_target/` | Paired movement scores and associated dynamic checks |
| `analyses/sampling_comparison/` | Constrained nonlinear sampling |
| `analyses/dynamics/` | Sampled dynamic-model consistency sensitivity |
| `analyses/extension_reassessment/` | Whole-hand and paired empirical allowance reassessment |
| `validation/remainder/` | Empirical calibration and bound diagnostics |
| `validation/observability/` | Sensitivity to geometric observability settings |
| `validation/rom_limits/` | Alternative ROM settings |
| `validation/activation_cancellation/` | Signed and absolute movement contributions |

## Data, results and provenance

| Location | Contents |
| --- | --- |
| `data/poses/` | 102 numerical input poses |
| `data/reference/` | Frozen tasks and recorded sensitivity inputs |
| `examples/` | Small poses, paired inputs and ready-made tasks |
| `results/` | Output created by commands; excluded from version control |
| `reproducibility/` | Frozen per-instance outcomes and 560 positive records |
| `tests/` | Numerical, geometric, invalid-input and replay tests |
| `verification/` | Release checks, timings and source hashes |
| `verification/provenance/` | Historical packaging and source-mapping records |

Historical transformation receipts are distinct from current certificate
fingerprints. New certificates compute their own current source hashes.
