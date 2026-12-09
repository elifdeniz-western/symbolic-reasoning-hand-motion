# Command reference


Append --help to any command to inspect its options. Start with the small examples
before launching calibration, full Z3 searches or large subdivision budgets.

## Basic analyses


```sh
python run.py representative-pose
python run.py dataset --data-dir data/poses --full-z3 --workers 4 --output-dir results/dataset
python run.py neutral-to-target --export-witness-registry results/paired-witnesses.json
python run.py sampling
python run.py dynamics --workers 4 --output-dir results/dynamics
python run.py activation-cancellation --output-dir results/cancellation
```


representative-pose runs the embedded input with fixed settings, including shared
perturbations. neutral-to-target uses the six embedded configurations; the exact
same landmarks are also available under examples/paired/. These full analyses can
take substantially longer than a nominal angle report.

The sampling command compares finite constrained samples to fixed reference
counts; it does not rerun certification. The dynamics command checks reference
trajectories, a parameter grid and single-sample alterations. It does not read
recorded human motion or execute a theorem prover.

## Empirical reassessment (dataset)

These commands depend on outputs from preceding stages. Use the directories
printed by each successful stage, not a directory from an unrelated source version.
All upstream/source hash checks remain enabled. No historical cache is bundled.

1. Run dataset with --full-z3 as above, producing results/dataset.
2. Run:

```sh
python run.py empirical-remainder --reference-dir results/dataset --data-dir data/poses --output-dir results/error-audit
```

3. Substitute its timestamped output directory for AUDIT_RUN:

```sh
python run.py remainder-allowance --audit-dir AUDIT_RUN
python run.py strengthened-pilot --audit-dir AUDIT_RUN --output-dir results/error-pilot
```

4. Substitute the timestamped pilot directory for PILOT_RUN:

```sh
python run.py strengthened-dataset --reference-dir results/dataset --data-dir data/poses --audit-dir AUDIT_RUN --pilot-dir PILOT_RUN --output-dir results/error-dataset
```


Calibration and independent validation are finite checks. These stages must not
be interpreted as region-wide certificates even when all checks pass.

## Empirical reassessment (whole-hand and paired)


```sh
python run.py reassess-extensions prepare --workers 4
python run.py reassess-extensions components --run-dir RUN --workers 4
python run.py reassess-extensions finish --run-dir RUN --workers 4
python run.py check-reassessment RUN
```


RUN is the directory printed by prepare under results/validation/extensions/runs.
This workflow creates local pickle checkpoints. Load only checkpoints generated
by your own trusted execution; pickle files are executable serialization, not a
safe exchange format. The standalone certificate commands use JSON instead.

## Sensitivity checks


```sh
python run.py observability --data-dir data/poses --reference-dir results/dataset
python run.py rom-limits --data-dir data/poses --reference-dir results/dataset --strengthened-dir STRENGTHENED_RUN
python run.py limit-sensitivity --input data/reference/thumb_extension_pairs.json --output results/thumb-extension.json
```


The first two require a compatible full dataset run; rom-limits additionally
uses the output of strengthened-dataset. limit-sensitivity is self-contained.
Its default lower limits are 0, -2.5 and -5 degrees with upper limit 80 degrees.
These are configurable comparison settings, not individual physiological limits.

## Certificates


```sh
python run.py certified-error --radius-mm 0.25
```


This runs the selected index-MCP error-enclosure route and an outer Z3 query.
It has separate outputs and a module-specific --replay option; use --help.

For direct ROM and whole-hand/paired certification, see ../README.md and INPUTS.md.
Use --max-nodes to bound subdivision work and --bits to set arithmetic precision.
Subdivisions split the domain; they never shrink the requested uncertainty radius.
Certified-error replay and direct-certificate replay have different JSON schemas.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing input directory | Supply the explicit upstream run required by the command. |
| Source hash mismatch | Rerun upstream steps with the current source or use the matching preserved version; do not edit digests. |
| `UNRESOLVED` | Inspect the failed geometric, angular or classification obligations. |
| Output already exists | Choose a fresh output name. |
| Slow run | Start with one case or `--limit`; larger budgets cost more. |
| Unobservable angle | Keep it unobservable; do not substitute zero. |
