# Symbolic Reasoning for Hand Motion

Landmark-based hand kinematics, bounded-uncertainty reasoning in Z3, nonlinear
interval/affine certification, and HOL Light proofs for a finger-motion model.

**Elif Deniz · Mohamed H. Zaki**  
Department of Civil and Environmental Engineering, Western University, London, Ontario, Canada

[Project website](https://elifdeniz-western.github.io/symbolic-reasoning-hand-motion/) · [Citation](CITATION.cff)

Release: **v0.1.1**. [Download the code](https://github.com/elifdeniz-western/symbolic-reasoning-hand-motion/releases/tag/v0.1.1).

**Start with [one reproducible certificate](docs/REPRODUCE.txt).** It includes
the exact landmarks, numerical settings, saved result, and replay command.

| Task | Start here |
| --- | --- |
| Browse the project website | [Symbolic Reasoning for Hand Motion](https://elifdeniz-western.github.io/symbolic-reasoning-hand-motion/) |
| Reproduce the reported totals | [Full reproduction guide](docs/REPRODUCING_RESULTS.md) |
| Reproduce a ROM certificate | [Replay guide](docs/REPRODUCE.txt) |
| Understand or use the dataset | [Dataset guide](data/README.txt) |
| Load the formal proof | [HOL Light guide](formal/README.txt) |
| Find a calculation in the code | [File guide](docs/FILE_GUIDE.txt) |
| Run other analyses | [Workflows](docs/WORKFLOWS.txt) |
| Inspect release checks | [Validation receipt](verification/release_validation.json) |

## Installation

Use Python 3.12. From this directory:

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt
```

On Windows, activate with `.venv\Scripts\activate`. Windows execution has not
been tested. The tested dependency versions are pinned; `requirements.txt`
contains broader ranges for development. Run commands without Python's `-O`
or `-OO` options: the checker requires assertions.

## Reproduce one certificate

```sh
python scripts/reproduce.py
```

Expected final line:

```text
PASS: certificate regenerated, replayed, and matched the saved exact result.
```

This certifies index MCP flexion–extension for the supplied representative pose
at a **1 mm per-landmark radius**, with **1 mm segment-length tolerance** and
ROM limits **[−40°, 90°]**. The recorded nonlinear enclosure is approximately
**[−3.980°, 34.995°]**; exact rational bounds are stored in the certificate.
All angles and validity conditions are checked over the stated region.

The example uses direct certification; there is no outer Z3 query or empirical
remainder allowance in this proof. Reproduction compares inputs, enclosures,
coverage, settings, and source hashes. Replay uses the same trusted numerical
implementation, not an independent checker or a HOL Light proof.

The output directory must be new. To repeat the run:

```sh
python scripts/reproduce.py --output-dir results/reproduction-2
```

## Reproducing the reported results

```sh
python scripts/summarize_results.py --output-dir results/summary
```

Expected: **578 validated reversals, 560 certified robustness results,
177 conditional robustness results and 176 inconclusive results** among 1,491
observable instances. The command checks the saved records and certificate
checksums and exports the Table 13/14 and Figure 7 summaries; it does not rerun
proof search.

The [full reproduction guide](docs/REPRODUCING_RESULTS.md) explains the
**31-, 127- and 511-node budgets**, the fixed pilot, the four retained interval
proofs, and the union of overlapping success sets. It includes commands for
regenerating each stage. The [per-instance results](reproducibility/instance_outcomes.csv)
and all 560 selected positive certificates are included.

## A small Python API example

```sh
python -m examples.joint_certificate
```

Expected output (the saved path reflects the chosen output directory):

```text
Status: CERTIFIED
Subdivision nodes: 1 / 31
Joint: index_mcp (fe)
Per-landmark radius: 1/4 mm
The requested property holds throughout the stated model region.
Exact replay passed: True
Saved: results/joint-example/joint.json
```

This introductory example uses **0.25 mm**. The frozen replay above uses **1 mm**;
their bounds should not be interchanged.

## More examples

```sh
python -m examples.joint_angles
python run.py dataset --no-plots --output-dir results/nominal
python run.py certify-extensions --input examples/extension_tasks.json --id WHOLE_HAND_UPPER_3 --bits 80 --max-nodes 31 --output-dir results/whole-hand
python run.py replay --input results/whole-hand/case_0001.json
python -m unittest discover -s tests -p 'Test_*.py'
```

The whole-hand example requests an upper bound of three simultaneous ROM
violations at 0.5 mm for one pose and the selected 15 DOFs. It does not establish
that three violations are attainable or provide a bound for all anatomical
movements. Larger empirical and certification runs are documented separately;
the quick examples do not regenerate every aggregate result.

## Repository layout

```text
handmotion/       Small Python interface for poses, angles and certificates
hand_kinematics/  Angle definitions, observability, local models and Z3 queries
certification/    Interval/affine bounds, subdivision and certificate replay
analyses/         Dataset, paired, sampling and dynamic consistency analyses
validation/       Error-allowance and threshold sensitivity calculations
formal/           HOL Light definitions and proof script
data/poses/       102 landmark configurations; no photographs
data/reference/   Frozen verification tasks and recorded sensitivity inputs
examples/        Representative inputs and saved certification outputs
scripts/         Single-case replay, batch certification and result summaries
reproducibility/  Per-instance outcomes, stage records and selected certificates
tests/           Numerical, geometric and certificate checks
docs/            Website and technical instructions
verification/    Recorded validation results
```

## Scope and reuse

The dataset comprises configurations from one participant. Certification
establishes model-based stability within a specified region, not tracking
accuracy or population-wide reliability. Conditional Z3 exclusions retain
their empirical remainder assumptions. A failed certificate is inconclusive.

The Python dynamic checks use analytical trajectories. HOL Light verifies the
continuous solution separately; neither component establishes agreement with
recorded human motion.

Software and data licences have not yet been selected. See [RIGHTS.txt](RIGHTS.txt).


Related manuscript: *A Symbolic Reasoning Framework for Hand-Motion Analysis
under Bounded Uncertainty*. No publication status or DOI is asserted here.

## Solver outputs

Z3 can find different valid witnesses for the same satisfiable query. Dependency
versions, settings and search paths can change the reported angle. Use the pinned
requirements and validate each witness against the original nonlinear model;
do not expect a unique witness angle. See the [reproducibility notes](docs/REPRODUCING_RESULTS.md#solver-witnesses-and-numerical-reproducibility).

## Citation

Please cite the repository with its commit identifier or release version. GitHub's
“Cite this repository” action reads [CITATION.cff](CITATION.cff). The related work is
*A Symbolic Reasoning Framework for Hand-Motion Analysis under Bounded Uncertainty*,
by Elif Deniz and Mohamed H. Zaki. Manuscript files are not distributed here.
