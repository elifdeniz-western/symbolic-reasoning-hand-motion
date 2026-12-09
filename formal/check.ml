(* Set HAND_MOTION_ROOT to the repository directory before starting HOL Light. *)
let hand_motion_root = Sys.getenv "HAND_MOTION_ROOT";;
loadt (Filename.concat hand_motion_root "formal/finger_motion.ml");;

(* This marker is printed only if the named theorems are available and closed.
   Run in a fresh session so previously bound theorem names cannot hide errors. *)
let () =
  if hyp VERIF_SOL <> [] || hyp CONVERGENCE_SOL <> [] then
    failwith "Unexpected undischarged theorem hypotheses"
  else print_endline "HAND_MOTION_HOL_CHECK_PASSED";;

VERIF_SOL;;
CONVERGENCE_SOL;;
