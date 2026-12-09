# Reproduce a direct ROM certificate

This example starts from the supplied numerical landmarks. Install Python 3.12
and the versions in `requirements-tested.txt`, then run from the repository root.

## One command

```sh
python scripts/reproduce.py
```

Expected final line, exactly:

```text
PASS: certificate regenerated, replayed, and matched the saved exact result.
```

The command regenerates the certificate, replays it, and compares the exact result
with `examples/expected/rom/case_0001.json`. It exits with an error on a mismatch.
Local timing checks took about one second after installation.

Use a new output directory to run it again:

```sh
python scripts/reproduce.py --output-dir results/reproduction-2
```

## Inputs and settings

| Setting | Value |
| --- | --- |
| Case | `frame_242499__index_mcp__fe` |
| Exact task | [`examples/rom_case.json`](../examples/rom_case.json) |
| Readable landmarks | [`examples/representative.json`](../examples/representative.json) |
| Hand | Right |
| Landmarks | 21 points, each with three coordinates in millimetres |
| Movement | Index-knuckle flexion–extension (index MCP) |
| Nominal angle | Approximately 12.991904747245684° |
| Configured ROM | [−40°, 90°] |
| Per-landmark displacement | Euclidean radius of 1 mm |
| Segment-length tolerance | 1 mm |
| Observability threshold | 0.20 |
| Interval precision | 80 bits |
| Subdivision-node budget | 31 |
| Random seed | None: this direct calculation does not sample perturbations |
| Z3 settings | Not applicable to this direct-certification example |

The task also freezes exact nominal edge lengths, a checked rational basis,
geometric epsilon and affine data. Rational strings preserve the numerical
values used by the calculation. The 80-bit argument sets active precision and
supersedes legacy precision metadata in the frozen input; the output records it.

## Expected result

| Field | Value |
| --- | --- |
| `status` | `CERTIFIED` |
| `nodes_visited` | `1` |
| `safe_leaves` | `1` |
| `unresolved_leaves` | `0` |
| `coverage_check.passed` | `true` |
| `exact_replay_passed` | `true` |

The nonlinear angle enclosure is approximately **[−3.979964263281728°,
34.994540547357275°]**, entirely inside ROM. Display values are rounded;
replay compares exact bounds. This example uses the constrained nonlinear
engine at **1 mm**. Its enclosure is specific to that radius and method.

## Run the steps individually

```sh
python run.py certify-rom --input examples/rom_case.json --bits 80 --max-nodes 31 --output-dir results/rom
python run.py replay --input results/rom/case_0001.json
```

To replay the bundled record:

```sh
python run.py replay --input examples/expected/rom/case_0001.json
```

## Output files

| File | Contents |
| --- | --- |
| `protocol.json` | Input/source hashes, precision, budget and strategy |
| `case_0001.json` | Exact inputs, bounds, validity checks and coverage tree |
| `summary.json` | Case identifier, status and visited-node count |

Replay requires matching source hashes. If the source changes, use the matching
version or generate a new record; do not edit hashes to bypass the check.

The certificate includes palm-frame changes and covers the full admissible region
under the implemented geometric model. See [scope and limits](../README.md#scope-and-limits)
for the distinction between numerical replay, HOL Light verification and physical
validation. For aggregate results, use the [full results guide](REPRODUCING_RESULTS.md).
