# Symbolic Reasoning for Hand Motion

Given **21 tracked hand landmarks**, this framework computes finger joint angles
and assesses whether each angle's classification—inside or outside its configured
**range of motion (ROM)**—can change when the landmarks move within bounded
measurement uncertainty. Results distinguish confirmed changes, certified
stability, conditional stability and unresolved cases.

**Elif Deniz · Mohamed H. Zaki**  
Department of Civil and Environmental Engineering, Western University, London, Ontario, Canada

[Project website](https://elifdeniz-western.github.io/symbolic-reasoning-hand-motion/) ·
[Download the code](https://github.com/elifdeniz-western/symbolic-reasoning-hand-motion/releases/latest)

<p align="center"><img src="docs/assets/landmark-indices.png" width="420" alt="Three-dimensional hand landmark diagram with indices 0–20 and coloured finger chains."></p>

*Landmark numbering and finger chains, illustrated in the manuscript. Input files
store three coordinates per landmark in millimetres.*

## Choose a starting point

| What you want to do | Start here | Approximate time |
| --- | --- | --- |
| Reproduce one certificate | [Replay guide](docs/REPRODUCE.md) | About 1 second after installation |
| Check the reported totals | [Results guide](docs/REPRODUCING_RESULTS.md) | Under 1 second for the saved-record audit |
| Use your own landmarks | [Input formats](docs/INPUTS.md) | Depends on the requested calculation |
| Run whole-hand, paired or other analyses | [Command guide](docs/WORKFLOWS.md) | Depends on the workflow and budget |
| Understand the implementation | [File guide](docs/FILE_GUIDE.md) | — |
| Load the dynamic-model proofs | [HOL Light guide](formal/README.md) | Includes mathematical-library loading |

The quick-command timings were measured on Apple Silicon macOS with Python
3.12.7; [recorded measurements](verification/command_timings.json) include process
startup. A reader reported roughly **35 minutes on two CPU cores** for the full
certification rerun. That is an indicative report, not a benchmark measured here.

## Install

Use Python 3.12:

```sh
git clone https://github.com/elifdeniz-western/symbolic-reasoning-hand-motion.git
cd symbolic-reasoning-hand-motion
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
```

On Windows, activate with `.venv\Scripts\activate`. The tested dependency versions
are pinned; `requirements.txt` gives broader development ranges. Run commands
without Python's `-O` or `-OO` options because the checker requires assertions.

## Reproduce one certificate

```sh
python scripts/reproduce.py
```

Expected final line, exactly:

```text
PASS: certificate regenerated, replayed, and matched the saved exact result.
```

The example certifies **index-knuckle flexion–extension** (index MCP) for the
supplied pose. Every landmark may move by up to **1 mm**, subject to a **1 mm
segment-length tolerance**. The configured ROM is **[−40°, 90°]**.

The computed **enclosure**, an interval containing every possible nonlinear angle
under these constraints, is approximately **[−3.980°, 34.995°]**. It lies entirely
inside ROM. Exact bounds and geometric-validity checks are stored in the record.
This direct calculation uses interval and affine arithmetic with an 80-bit
precision setting and a 31-node budget; it finishes after one node.

The command regenerates the record, replays it and compares exact inputs, bounds,
coverage and source hashes. Use a new output directory to repeat it:

```sh
python scripts/reproduce.py --output-dir results/reproduction-2
```

See the [replay guide](docs/REPRODUCE.md) for individual commands and the
[scope and limits](#scope-and-limits) for interpretation.

## What the four outcomes mean

The dataset contains **102 poses** and **1,491 observable instances**: one instance
is one joint-angle quantity in one pose for which the geometric observability
criterion is satisfied. The other 39 pose–angle instances are unobservable.

| Outcome | Count | Meaning |
| --- | ---: | --- |
| **Validated reversal** | 578 | An admissible landmark perturbation changes the classification, confirmed using the original nonlinear model. |
| **Certified robustness** | 560 | Interval and affine arithmetic establish that no admissible perturbation at the selected radius changes the classification. |
| **Conditional robustness** | 177 | Z3 excludes a change in the local model; transfer to the nonlinear model depends on empirical approximation-error allowances estimated from samples. |
| **Inconclusive** | 176 | Neither a validated reversal nor certified or conditional robustness was established. |

Check these saved results and export the Table 13/14 and Figure 7 numerical summaries:

```sh
python scripts/summarize_results.py --output-dir results/summary
```

This command audits records and certificate checksums. For new proof-search runs,
the [full reproduction guide](docs/REPRODUCING_RESULTS.md) gives the **31-, 127- and
511-node stages**, fixed pilot and retained interval proofs. Their union gives
497 baseline certificates plus 63 unique additions. The
[per-instance results](reproducibility/instance_outcomes.csv) and all 560 selected
positive certificate records are included.

## Run the whole-hand example

```sh
python run.py certify-extensions --input examples/extension_tasks.json --id WHOLE_HAND_UPPER_3 --bits 80 --max-nodes 31 --output-dir results/whole-hand
python run.py replay --input results/whole-hand/case_0001.json
```

Expected: `status` is `CERTIFIED`, `certified_whole_hand_upper` is `3`, and replay
reports `exact_replay_passed: true`. One shared perturbation of all 21 landmarks
is evaluated on 15 selected **degrees of freedom (DOFs)**, meaning individual
joint-motion quantities. The bound is three simultaneous ROM violations at
**0.5 mm for this pose**. See [scope and limits](#scope-and-limits).

## More examples

```sh
python -m examples.joint_angles
python -m examples.joint_certificate
python run.py dataset --no-plots --output-dir results/nominal
python -m unittest discover -s tests -p 'Test_*.py'
```

The small API certificate example uses **0.25 mm**, whereas `scripts/reproduce.py`
uses **1 mm**. Its expected output is:

```text
Status: CERTIFIED
Subdivision nodes: 1 / 31
Joint: index_mcp (fe)
Per-landmark radius: 1/4 mm
The requested property holds throughout the stated model region.
Exact replay passed: True
Saved: results/joint-example/joint.json
```

## Terms used in the code

| Term | Meaning |
| --- | --- |
| ROM | Range of motion: the configured interval used to classify an angle. |
| DOF | Degree of freedom: one joint-motion quantity, such as flexion–extension. |
| MCP | Metacarpophalangeal joint: the knuckle where a finger meets the hand. |
| PIP / DIP | Proximal / distal interphalangeal joints: the middle joint of a long finger / the joint nearest its tip. |
| IP | Interphalangeal joint: the thumb joint between its two phalanges. |
| Observable instance | A pose–angle pair whose geometry meets the angle-construction observability criterion. |
| Enclosure | A computed interval guaranteed to contain all values of a quantity over the region being checked. |
| Node budget | The maximum number of subdivision-tree nodes processed by a certification search; it is not a sampling count. |
| Z3 / HOL Light | A constraint solver / a theorem prover, used for different parts of the framework. |

## Scope and limits

- Results apply to the specified geometric model, pose, constraints and radius.
  The dataset is from one participant; these results do not establish tracking
  accuracy, participant-specific physiological limits or population-wide reliability.
- Direct certificate replay shares the Python numerical implementation with
  certificate generation. It checks reproducibility and coverage, not independent
  correctness of that implementation, and is separate from HOL Light verification.
  A successful replay of an unresolved result does not turn it into a certificate.
- The whole-hand bound covers the selected 15 DOFs at 0.5 mm for the supplied pose;
  it neither establishes that three violations are attainable nor covers every
  anatomical movement. Activation and co-movement are endpoint angle-change scores,
  not muscle activity or evidence of temporal coordination.
- Dynamic consistency checks use the same analytical solution as the formalization,
  rather than recorded human trajectories. Physical agreement with measured motion
  remains an experimental validation question.
- Z3 may return different valid witnesses across versions or settings. Use the
  pinned dependencies and validate every new witness nonlinearly. Windows execution
  and a complete rerun of all dataset certification stages were not tested for the
  release; consult the [validation record](verification/release_validation.json)
  for the current HOL Light replay status and completed checks.

## Repository layout

```text
handmotion/       Small Python interface for poses, angles and certificates
hand_kinematics/  Angle definitions, observability, local models and Z3 queries
certification/    Interval/affine bounds, subdivision and certificate replay
analyses/         Dataset, paired, sampling and dynamic consistency analyses
validation/       Error-allowance and threshold sensitivity calculations
formal/           HOL Light definitions, proof script and loading guide
data/poses/       102 numerical landmark configurations
data/reference/   Frozen verification tasks and sensitivity inputs
examples/         Representative inputs and saved certification outputs
scripts/          Replay, batch certification and result summaries
reproducibility/   Per-instance outcomes, stage records and selected certificates
tests/            Numerical, geometric and certificate checks
docs/             Website and rendered technical guides
verification/     Recorded checks, timings and source provenance
```
