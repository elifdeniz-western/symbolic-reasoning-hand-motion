HOL LIGHT: CONTINUOUS FINGER-MOTION MODEL
========================================

finger_motion.ml contains the supplied definitions, derivative lemmas,
solution-verification theorem (VERIF_SOL), and convergence theorem
(CONVERGENCE_SOL). The proof is separate from Python kinematic certificates.

Release verification status is recorded in verification/release_validation.json.
Both main theorem proofs completed using the standard fresh-session command
below and in a separate native-compiled HOL Light process.
See verification/hol_light_replay.md for the completion output and source hash.

Verified replay environment
-----------------------------------------------
HOL Light: opam package hol_light 3.0.0
Compiled core: hol_light_module 1.0
OCaml: 5.2.1
Camlp5: 8.03.02
Zarith: 1.14

HOL Light installation instructions:
    https://github.com/jrh13/hol-light

The Python requirements files do not install HOL Light or OCaml.
The proof loads Multivariate/realanalysis.ml. Loading this library in a fresh
session can take substantial time; a library-load log is not a completed proof.

Loading
-------
From the repository root in a shell:
    export HAND_MOTION_ROOT="$PWD"
    hol.sh

Then enter in the fresh HOL Light session:
    loadt (Filename.concat (Sys.getenv "HAND_MOTION_ROOT") "formal/check.ml");;

Required completion marker:
    HAND_MOTION_HOL_CHECK_PASSED

The check also displays VERIF_SOL and CONVERGENCE_SOL. Confirm that there were
no loading errors and inspect their assumptions. Use a fresh session; do not
reuse theorem bindings from an earlier run to judge a failed load successful.

Source provenance
-----------------
finger_motion.ml is the final supplied proof file, preserved byte-for-byte.
No theorem statement, definition or tactic has been changed for packaging.

Scope
-----
The formal parameters are real numerical values. Their unit convention must
be supplied by the model interpretation; the prover does not type-check units.
The verified analytical trajectory is not an experimental reference for human
motion. The Python/Z3 dynamics workflow tests samples of the same solution.
