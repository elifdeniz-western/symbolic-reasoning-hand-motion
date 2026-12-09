# Numerical landmark data

`poses/` contains **102 configurations from one participant**: 55 left-hand and
47 right-hand poses. Each JSON file contains 21 three-dimensional landmarks in
millimetres, handedness and a recorded frame identifier. Photographs are not included.

The coordinate key is `points_mm`; `handedness` is `left` or `right`.

| Indices | Landmarks, in order |
| --- | --- |
| 0 | Wrist reference |
| 1–4 | Thumb base, MCP, IP, tip |
| 5–8 | Index MCP, PIP, DIP, tip |
| 9–12 | Middle MCP, PIP, DIP, tip |
| 13–16 | Ring MCP, PIP, DIP, tip |
| 17–20 | Little MCP, PIP, DIP, tip |

See the [terminology guide](../README.md#terms-used-in-the-code) for joint names.
Hand-relative axes are derived by the code; the input coordinates are not already
expressed in the palm frame. Preserve handedness. The angle calculation reports
missing observability rather than filling an unsupported angle with zero.

`reference/` contains frozen ROM tasks and nominal/witness angle pairs used for
limit sensitivity. These are derived inputs, not additional participants.

Run all nominal poses:

```sh
python run.py dataset --no-plots --output-dir results/nominal
```

Read the [input guide](../docs/INPUTS.md) for exact-input certification formats,
the [scope and limits](../README.md#scope-and-limits) for interpretation, and
[RIGHTS.txt](../RIGHTS.txt) for the current reuse status.
