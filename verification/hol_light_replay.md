# HOL Light replay record

**Passed on 9 December 2026.** The documented `formal/check.ml` command completed
in a fresh HOL Light session. Both `VERIF_SOL` and `CONVERGENCE_SOL` were
constructed, their lists of undischarged hypotheses were empty, and the session
printed the required completion marker. The session subsequently exited with
code 0. A separate fresh native-compiled execution also passed.

The final supplied `formal/finger_motion.ml` was used unchanged. No theorem
statement, definition or proof tactic was altered. The assumptions within each
theorem are visible in its printed statement below.

## Replay command

Use the [HOL Light setup and loading guide](../formal/README.md#loading), then
enter this command in a fresh session:

```ocaml
loadt (Filename.concat (Sys.getenv "HAND_MOTION_ROOT") "formal/check.ml");;
```

## Actual completion output

```text
HAND_MOTION_HOL_CHECK_PASSED

- : thm =
|- forall k II t m theta.
       k > &0 /\ II > &0
       ==> (forall t. theta t = finger_movement_solution k II t m)
       ==> finger_movement_eq theta m t II k

- : thm =
|- forall k m (t:?1772730) II.
       II > &0 /\ k > &0 /\ m > &0
       ==> ((\t. finger_movement_solution k II t m) ---> &0) at_posinfinity
```

## Environment

| Component | Version |
| --- | --- |
| HOL Light (`hol_light`) | 3.0.0 |
| Compiled core (`hol_light_module`) | 1.0 |
| OCaml | 5.2.1 |
| Camlp5 | 8.03.02 |
| Zarith | 1.14 |

The runs used Apple Silicon macOS. The additional native run took
447.087 seconds to compile and 676.702 seconds to execute the proofs, including
dependencies. These are recorded run times, not cross-platform benchmarks.

The native check used HOL Light's dependency inliner (`inline_load.ml`) and
OCaml native compilation. The expanded code was divided at complete OCaml
phrases into 37 units to limit compiler memory use, with preceding units opened
in order. Concatenating their bodies was checked to reconstruct the inlined
input exactly. Proof execution then printed
`HAND_MOTION_NATIVE_HOL_CHECK_PASSED` and the same two theorem statements.

## Evidence

- [Machine-readable receipt](hol_light_replay.json)
- [Complete interactive log, gzip compressed](hol_light_interactive.log.gz)
- [Complete native execution log, gzip compressed](hol_light_replay.log.gz)
- [Unchanged proof source](../formal/finger_motion.ml)
- [Overall release validation](release_validation.json)

Only local repository and installation path prefixes were normalized in the
published interactive log. The receipt records hashes of both the original and
normalized logs. The native log is unchanged.

Proof-source SHA-256:

```text
29b5300ed8b0d15882de4e3d698861aed97c689592078241319f572b6e7c946d
```

These checks concern the dynamic-model proofs. Python interval/affine
certificates and sampled Z3 consistency checks are separate workflows; see
[scope and limits](../README.md#scope-and-limits).
