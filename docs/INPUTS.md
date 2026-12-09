# Input formats


## 1. Pose JSON

Each pose has the following keys:


```text
{"handedness": "right", "points_mm": [[x0,y0,z0], ..., [x20,y20,z20]]}
```


points_mm must contain exactly 21 finite three-dimensional coordinates.
Units: millimetres for coordinates/displacements; degrees for kinematic angles.
handedness is explicitly "left" or "right". Optional frame and hand_id fields
are retained by the dataset loader. Use examples/representative.json as a
complete example. Do not paste an ellipsis into a JSON input.

Indices:

```text
0          wrist
1,2,3,4    thumb base, MCP, IP, tip
5,6,7,8    index MCP, PIP, DIP, tip
9,10,11,12 middle MCP, PIP, DIP, tip
13..16     ring MCP, PIP, DIP, tip
17..20     little MCP, PIP, DIP, tip
```


Do not silently convert a different landmark convention. The palm frame uses
indices 0,5,9,13,17; it is recomputed from perturbed landmarks. Signs depend on
the recorded handedness. Observability is a geometric condition, not a missing
value to replace with zero.

The dataset loader also accepts legacy coordinate text and numeric .npy arrays.
Pickled object arrays are not accepted; use explicit JSON for metadata.

## 2. Make your own ROM certification input


```sh
python run.py make-rom-input --pose examples/representative.json --joint index_mcp --movement fe --radius-mm 0.25 --output results/custom-rom.json
python run.py certify-rom --input results/custom-rom.json --output-dir results/custom-rom-proof
```


Optional: --edge-tolerance-mm 1 and --rom -40 90.
Supported keys: thumb_mcp fe/aa; thumb_ip fe; index/middle/ring/little MCP,
PIP and DIP fe. The key names are lower-case, for example ring_dip.

The exported task freezes binary64 landmark values as exact rational strings.
The rational basis is checked for exact orthogonality. Numerical gradients
guide the subdivision ordering but do not supply error allowances to the proof.
The observability threshold (0.20) and geometric epsilon are fixed by the
implementation and checked by the engine.

## 3. Make your own whole-hand or paired input


```sh
python run.py make-extension-input --kind whole-hand --pose examples/representative.json --radius-mm 0.5 --upper-bound 3 --output results/custom-whole.json
python run.py make-extension-input --kind activation --neutral examples/paired/N.json --pose examples/paired/I.json --finger I --radius-mm 0.25 --output results/custom-pair.json
```


Use --kind co-movement for the sum of absolute circular angle changes; use
activation for their signed sum. Finger codes: T, I, M, R, L. Default threshold:
5 degrees, strictly exceeded for the positive class. The caller selects an
appropriate off-target finger for a co-movement query; the command does not infer
intent from an image. These are endpoint scores, not temporal coordination.


```sh
python run.py certify-extensions --input results/custom-pair.json --output-dir results/custom-pair-proof
```


Use --strategy focused to change the subdivision ranking for paired excursion
scores. Acceptance conditions are unchanged. Both strategies retain the original
radius. A budget increase may help but does not guarantee certification.

## 4. Frozen inputs

data/reference/rom_inputs.json contains 737 independent ROM tasks with their
selected radii. examples/extension_tasks.json contains seven paired tasks and
one whole-hand task. Each task can be selected with --id, or a prefix of a list
can be run with --limit N. They are inputs, not precomputed certificates.


```sh
python run.py certify-rom --input data/reference/rom_inputs.json --limit 5 --max-nodes 31 --output-dir results/rom-small-batch
```


A fresh run uses one engine and one budget. Its total is NOT automatically the
union of successful certificates from earlier engines, budgets or strategies.
No historical aggregate count is hardcoded as a successful result.

## 5. Certificate outputs

protocol.json: input digest, source digests, budget and precision.
case_NNNN.json: exact task inputs, complete tree, result and coverage check.
summary.json: attempted case IDs, statuses and filenames.

A positive ROM certificate has only safe or infeasible terminal cells, at least
one safe cell, and a complete cover. For paired scores the lower score bound must
exceed the threshold for a positive nominal class; otherwise the upper bound
must not exceed it. Whole-hand bounds require validity of all selected angles.
An unresolved requested bound can still have a weaker certified upper bound;
read certified_whole_hand_upper separately from status.

## 6. Limit-sensitivity inputs

The recorded-pair JSON has nominal_angle_deg and optional exact_witness_angle_deg
fields for each instance. The supplied thumb example also retains pose and radius.
Changing the limit only reclassifies these fixed values; witness displacements
are not included and are not replayed by this command.
