NUMERICAL LANDMARK DATA
======================

poses/ contains 102 configurations from one participant: 55 left-hand and 47
right-hand poses. Each JSON file contains 21 three-dimensional landmarks in
millimetres, handedness, and the recorded frame identifier. Photographs are
not included and are not needed by the landmark-based calculations.

Coordinate key: points_mm
Handedness key: handedness, with value left or right

Landmark ordering
-----------------
0          wrist
1,2,3,4    thumb base, MCP, IP, tip
5,6,7,8    index MCP, PIP, DIP, tip
9,10,11,12 middle MCP, PIP, DIP, tip
13..16     ring MCP, PIP, DIP, tip
17..20     little MCP, PIP, DIP, tip

Hand-relative axes are derived by the code; do not reinterpret the raw
coordinates as already expressed in the palm frame. Preserve handedness.
Missing observability is reported by the angle calculation, not filled with zero.
This dataset does not establish population-wide reliability or angle accuracy
against an independent motion-capture reference.

reference/ contains frozen ROM verification tasks and nominal/witness angle
pairs used for limit sensitivity. These are derived inputs, not additional
participants or a collection of already-certified outcomes.

Run all nominal poses:
    python run.py dataset --no-plots --output-dir results/nominal

See docs/INPUTS.txt for exact-input certification formats and additional commands.
Data reuse terms remain undecided; see RIGHTS.txt at the repository root.
