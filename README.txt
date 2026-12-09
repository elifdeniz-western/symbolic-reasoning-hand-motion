SYMBOLIC REASONING FOR HAND MOTION
=====================================

Given 21 tracked hand landmarks, this framework computes finger joint angles
and assesses whether their range-of-motion classifications can change under
bounded landmark uncertainty. Read README.md for outcome definitions, examples
and the scope of the results.

START HERE
----------
Read README.md for the release overview and docs/REPRODUCE.md for a complete
certificate example. START_HERE.txt gives the recommended code reading order.
The handmotion/ package is the small Python interface; the numerical algorithms
remain in separate implementation modules. You do not need to edit proof inputs
or arithmetic internals to load a new pose or run the examples.

Use Python 3.12. From this directory:

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements-tested.txt
    python run.py --help

On Windows, activate with .venv\Scripts\activate instead. The portable parts
use pathlib and standard Python subprocesses. Windows execution is not tested.
requirements-tested.txt records the versions used to check this distribution.

Quick checks (no calibration or long solver search):

    python -m examples.joint_angles
    python -m examples.joint_certificate
    python -m examples.shared_certificates
    python run.py angles --pose examples/representative.json
    python run.py dataset --no-plots --output-dir results/nominal
    python -m unittest discover -s tests -p 'Test_*.py'

One direct ROM certificate:

    python run.py certify-rom --input examples/rom_case.json --max-nodes 31 --output-dir results/rom-example
    python run.py replay --input results/rom-example/case_0001.json

A shared whole-hand bound:

    python run.py certify-extensions --input examples/extension_tasks.json --id WHOLE_HAND_UPPER_3 --max-nodes 31 --output-dir results/whole-hand
    python run.py replay --input results/whole-hand/case_0001.json

Use a NEW output directory for each certification run. Existing outputs are
not overwritten. Relative command-line paths are relative to your terminal's
current directory. The program's built-in input locations are relative to this
folder, not to any particular computer.

FOLDER MAP
----------
handmotion/             Small Python interface: poses, angles and certificates.
run.py                  Common command-line entry point.
project_paths.py        Local paths and strict source-hash checks.
hand_kinematics/        Angle definitions, observability, local models, Z3,
                        nonlinear validation and shared perturbations.
certification/          Exact interval arithmetic consumers, affine bounds,
                        constrained subdivision, acceptance and replay.
analyses/               Dataset, paired, sampling, dynamics and reassessment.
validation/            Remainder, ROM-limit, observability and score checks.
tests/                  Arithmetic, geometry, solver and certificate tests.
examples/               Three runnable scripts, pose inputs and frozen tasks.
data/poses/             102 numerical landmark configurations in JSON.
data/reference/         Frozen ROM task inputs and recorded angle pairs.
docs/                   Input formats, workflow and implementation notes.
results/                Created by commands; not bundled with this source set.

Read docs/WORKFLOWS.txt for all commands and their input dependencies.
Read docs/INPUTS.txt before using a different landmark convention or unit.
Read docs/ARCHITECTURE.txt before modifying numerical or proof code.
Read docs/FILE_GUIDE.txt to locate the implementation of a particular task.
Read docs/MAINTENANCE.txt before changing code or moving saved certificates.

INTERPRETATION
--------------
* SAT in a surrogate is a candidate, not a validated nonlinear reversal.
* UNSAT with an empirical remainder gives a conditional conclusion.
* CERTIFIED means the nonlinear acceptance obligations were established over
  the stated region. It does not mean the tracking system is accurate.
* UNRESOLVED means the chosen enclosure strategy/budget did not establish the
  requested property. It does not demonstrate a reversal.
* Sampling without a counterexample is not a certificate.
* A whole-hand upper bound need not be attainable. Paired certificates concern
  independent neutral/target perturbation regions with shared joints per pose.

Do not invoke Python with -O/-OO or set PYTHONOPTIMIZE: the numerical checkers
use assertions. The entry point refuses execution with optimization enabled.
Certificate replay checks source hashes and reruns the trusted arithmetic.
It is not an independent arithmetic implementation or a proof-assistant proof.

DATA AND DISTRIBUTION
---------------------
The included examples are numerical configurations, not photographs. No raw
images, document drafts, private environment, historical run folders,
or generated reports are needed to execute the examples. The 102 configurations
come from one participant; this is not a population-level validation dataset.
Software and data licences remain undecided. No new redistribution licence
is asserted by this package; see RIGHTS.txt.

The Python dynamics code checks sampled analytical trajectories. HOL Light
proof sources are included separately in formal/. See formal/README.txt and
verification/release_validation.json for loading instructions and verification status.
