
(* ============================================================== *)
(*                                                                *)
(*                  Formal Model of Finger Motion                 *)
(*                                                                *)
(* ============================================================== *)


let print_typed_var fmt tm =
      let s,ty = dest_var tm in
      pp_print_string fmt ("("^s^":"^string_of_type ty^")") in
    install_user_printer("print_typed_var",print_typed_var);;

    
(*---- For deleting type ----*)
delete_user_printer "print_typed_var";;



(*===================== Theories to load ==========================*)

needs "Multivariate/realanalysis.ml";;


(*---------------------------------------------------------------------------*)
(*                Definition of Higher Order Derivative                      *)
(*---------------------------------------------------------------------------*)


let higher_real_derivative_new =
   new_recursive_definition num_RECURSION `higher_real_derivative_new 0 (f:real->real)(x:real) =
     f x /\ (!n. higher_real_derivative_new (SUC n) (f:real-> real) (x:real) =
       (real_derivative (\x. higher_real_derivative_new n f x ) (x)))`;;



(*---------------------------------------------------------------------------*)
(*                         Some Useful Theorems                              *)
(*---------------------------------------------------------------------------*)


let REAL_INV_1OVER = prove(
  `!x. inv x = &1 / x`,
  GEN_TAC THEN REWRITE_TAC[real_div; REAL_MUL_LID]);;



let REAL_DIV_LZERO = prove(
  `!x. &0 / x = &0`,
  REPEAT GEN_TAC THEN REWRITE_TAC[real_div; REAL_MUL_LZERO]);;

  

let HIGHER_REAL_DERIVATIVE_EQ_ITER = prove
 (`!n. higher_real_derivative n = ITER n real_derivative`,
  INDUCT_TAC THEN
  ASM_REWRITE_TAC [FUN_EQ_THM; ITER; higher_real_derivative]);;

  

let higher_real_derivative_alt = prove
 (`(!f. higher_real_derivative 0 f = f) /\
   (!f n. higher_real_derivative (SUC n) f =
          higher_real_derivative n (real_derivative f))`,
  REWRITE_TAC [HIGHER_REAL_DERIVATIVE_EQ_ITER; ITER_ALT]);;

  

let higher_real_derivative_1 = prove
 (`!f z. higher_real_derivative 1 f z = real_derivative f z`,
  REWRITE_TAC[num_CONV `1`; higher_real_derivative]);;



let REAL_DERIVATIVE_ID = prove
 (`real_derivative (\w.w) = \x.(&1)`,
  REWRITE_TAC [FUN_EQ_THM] THEN
  MESON_TAC [HAS_REAL_DERIVATIVE_DERIVATIVE; HAS_REAL_DERIVATIVE_ID]);;



let REAL_DERIVATIVE_CHAIN = prove
 (`!f g x. f real_differentiable atreal x /\ g real_differentiable atreal (f x)
           ==> real_derivative (g o f) x =
               real_derivative g (f x) * real_derivative f x`,
  MESON_TAC [HAS_REAL_DERIVATIVE_DERIVATIVE; REAL_DIFF_CHAIN_ATREAL;
             HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;


 
let REAL_DERIVATIVE_MUL = prove
 (`!f g a. f real_differentiable atreal a /\ g real_differentiable atreal a
           ==> real_derivative (\t. f t * g t) a =
               f a * real_derivative g a + real_derivative f a * g a`,
  REPEAT STRIP_TAC THEN MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE THEN
  ASM_SIMP_TAC [HAS_REAL_DERIVATIVE_MUL_ATREAL;
                HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;

		

let REAL_DERIVATIVE_ADD = prove
 (`!f g z. f real_differentiable atreal z /\ g real_differentiable atreal z
           ==> real_derivative (\w. f w + g w) z =
               real_derivative f z + real_derivative g z`,
  REPEAT STRIP_TAC THEN MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE THEN
  ASM_SIMP_TAC [HAS_REAL_DERIVATIVE_ADD;
                HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;

		

let REAL_DERIVATIVE_SUB = prove
 (`!f g z. f real_differentiable atreal z /\ g real_differentiable atreal z
           ==> real_derivative (\w. f w - g w) z =
               real_derivative f z - real_derivative g z`,
  REPEAT STRIP_TAC THEN MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE THEN
  ASM_SIMP_TAC [HAS_REAL_DERIVATIVE_SUB;
                HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;

		

let REAL_DERIVATIVE_LMUL = prove
 (`!f c a. f real_differentiable atreal a
             ==> real_derivative (\t. c * f t) a =
                 c * real_derivative f a`,
  REPEAT STRIP_TAC THEN MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE
THEN ASM_SIMP_TAC [HAS_REAL_DERIVATIVE_LMUL_ATREAL; HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;



let REAL_DERIVATIVE_RMUL = prove
 (`!f c a. f real_differentiable atreal a
             ==> real_derivative (\t. f t * c) a =
                 real_derivative f a * c`,
  REPEAT STRIP_TAC THEN MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE THEN
  ASM_SIMP_TAC [HAS_REAL_DERIVATIVE_RMUL_ATREAL; HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;

  
		
let REAL_DERIVATIVE_CONST = prove
 (`!c. real_derivative (\w.c) = \z. (&0)`,
  REWRITE_TAC [FUN_EQ_THM] THEN
  MESON_TAC [HAS_REAL_DERIVATIVE_DERIVATIVE;
             HAS_REAL_DERIVATIVE_CONST]);;



let REALLIM_CONTINUOUS = prove
 (`!net f:A->real l.
        f real_continuous net /\ f(netlimit net) = l ==> (f ---> l) net`,
  MESON_TAC[real_continuous]);;

  

let HIGHER_REAL_DERIVATIVE_EQ_ITER_NEW = prove(
`!n. higher_real_derivative_new n = ITER n real_derivative`,

INDUCT_TAC THEN
  ASM_REWRITE_TAC [FUN_EQ_THM; ITER; higher_real_derivative_new] THEN
   ASM_REWRITE_TAC [FUN_EQ_THM; ITER; higher_real_derivative_new] THEN
  REPEAT GEN_TAC THEN REWRITE_TAC [FUN_EQ_THM] THEN BINOP_TAC THEN
   ASM_REWRITE_TAC [FUN_EQ_THM] THEN REAL_ARITH_TAC);;

   
 
let HIGHER_REAL_DERIVATIVE_NEW_ALT = prove( `(!f x. higher_real_derivative_new 0 f x = f x) /\
   (!f n x. higher_real_derivative_new (SUC n) f x=
          higher_real_derivative_new n (\x. real_derivative f x) x)`,

  REWRITE_TAC [HIGHER_REAL_DERIVATIVE_EQ_ITER_NEW] THEN REWRITE_TAC [ITER_ALT] THEN
   REWRITE_TAC [ITER_ALT] THEN REPEAT GEN_TAC THEN BINOP_TAC THEN REWRITE_TAC[FUN_EQ_THM] THEN
    MESON_TAC[]);;

    
 
let HIGHER_REAL_DERIVATIVE_1 =
prove(`!f x. higher_real_derivative_new 1 f x = real_derivative f x`,

REWRITE_TAC[num_CONV `1`] THEN
REWRITE_TAC[higher_real_derivative_new] THEN
REPEAT GEN_TAC THEN BINOP_TAC THEN MESON_TAC[FUN_EQ_THM] THEN MESON_TAC[]);;



let REAL_SERIES_POS_NEW = prove(
  `!f y. (f real_sums y) (from 1) /\ (!i. i IN (from 1) ==> &0 <= f(i))
        ==> &0 <= y`,

REWRITE_TAC[REAL_SUMS] THEN REPEAT STRIP_TAC THEN
  GEN_REWRITE_TAC RAND_CONV [GSYM LIFT_DROP] THEN
  MATCH_MP_TAC SERIES_DROP_POS THEN
  EXISTS_TAC `lift o (f:num->real)` THEN
  ASM_SIMP_TAC[o_THM; LIFT_DROP] THEN ASM_MESON_TAC[]);;



let REAL_DIFF_ATREAL = prove (
 `!psi x y. (\y. psi (x,y)) real_differentiable atreal y ==> ((\y. psi (x,y)) has_real_derivative
 real_derivative (\y. psi (x,y)) y)(atreal y)`,
 
 REPEAT STRIP_TAC THEN
 ASM_SIMP_TAC[HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;

 
 
let REAL_DIFF_ATREAL2 =
prove (`!psi x y. (\x. psi (x,y)) real_differentiable atreal x
  ==> ((\x. psi (x,y)) has_real_derivative real_derivative (\x. psi (x,y)) x)(atreal x)`,
 
REPEAT STRIP_TAC THEN
 ASM_SIMP_TAC[HAS_REAL_DERIVATIVE_DIFFERENTIABLE]);;


let NONZERO_MUL = prove
 (`!x y. ~(x * y = &0) <=> ~(x = &0) /\ ~(y = &0)`,
  REWRITE_TAC[REAL_ENTIRE] THEN ITAUT_TAC);;


(*---------------------------------------------------------------------------*)
(*      Formalization of the Equation for the Finger Movement                *)
(*---------------------------------------------------------------------------*)


 let finger_movement_eq = new_definition `
  finger_movement_eq (theta:real->real) (m:real) (t:real) (II:real) (k:real) <=>
    II * (higher_real_derivative_new 2 (\t. theta t) t) +
    m * (higher_real_derivative_new 1 (\t. theta t) t) -
    k * ((\t. theta t) t pow 2) +
    ((&6 * (m pow 2) * (\t. theta t) t) / (&25 * II)) = &0`;;



(*---------------------------------------------------------------------------*)
(*               Formalization of Solution of the Equation                   *)
(*---------------------------------------------------------------------------*)

let finger_movement_solution = new_definition 
`finger_movement_solution (k:real)(II:real)(t:real) (m:real)
 = (&6 * (m pow 2)) / (&25 * (k * II) * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2)`;;


(*---------------------------------------------------------------------------*)
(*           Lemma: First-Order Derivative of the Exact Solution             *)
(*---------------------------------------------------------------------------*)

let DERIV_FIRST_SOL = prove
 (`!(k:real)(II:real) (m:real).  k > &0 /\ II > &0 
    ==>  real_derivative (\t.finger_movement_solution k II t m) t =
            --(&2) * ((&6 * (m pow 2)) / (&25 * (k * II))) * m * (exp ((m * t) / (&5 * II))) *
                   &1 / ((&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 3)`,
  REPEAT STRIP_TAC THEN
  MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE THEN
  REWRITE_TAC [finger_movement_solution] THEN
  REAL_DIFF_TAC THEN
  SIMP_TAC[REAL_MUL_LZERO] THEN
  STRIP_TAC THENL
  [SUBGOAL_THEN `&0 < exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
   [SIMP_TAC[REAL_EXP_POS_LT];
    ALL_TAC] THEN
   SUBGOAL_THEN `&0 < &1 + &5 * II * exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
   [MATCH_MP_TAC REAL_LT_ADD THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    ALL_TAC] THEN
   ASSERT_TAC `&0 < (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2` THENL
   [MATCH_MP_TAC REAL_POW_LT THEN
    ASM_REAL_ARITH_TAC;
    ALL_TAC] THEN
   ASSERT_TAC `&0 < &25 * (k * II) *
       ((&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2)` THENL
   [MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [MATCH_MP_TAC REAL_LT_MUL THEN
     ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    ASM_REAL_ARITH_TAC];
   ALL_TAC] THEN
  REWRITE_TAC[REAL_POW_ONE; REAL_MUL_ASSOC; REAL_INV_MUL; REAL_MUL_LID; REAL_MUL_RID] THEN
  SIMP_TAC[REAL_ADD_LID] THEN
  SIMP_TAC[REAL_SUB_LZERO] THEN
  REWRITE_TAC[REAL_FIELD `--(((((((&6 * m pow 2) * &25) * k) * II) * &2) *
      (&1 + (&5 * II) * exp ((m * t) / (&5 * II))) pow (2 - 1)) *  ((&5 * II) * m / (&5 * II)) *
        exp ((m * t) / (&5 * II))) / (((&25 * k) * II) * (&1 + (&5 * II) * exp ((m * t) / (&5 * II))) pow 2) pow 2 =
        --(((((&6 * m pow 2) * &25) * k) * II) * &2 * (&1 + (&5 * II) * exp ((m * t) / (&5 * II))) *
            ((&5 * II) * m / (&5 * II)) *   exp ((m * t) / (&5 * II))) / (((&25 * k) * II) * (&1 +
         (&5 * II) * exp ((m * t) / (&5 * II))) pow 2) pow 2 `] THEN
  REWRITE_TAC[ GSYM REAL_MUL_ASSOC] THEN
  REWRITE_TAC[REAL_FIELD `--(&6 *  m pow 2 * &25 * k * II * &2 *
         (&1 + &5 * II * exp ((m * t) / (&5 * II))) * &5 * II *  m / (&5 * II) * exp ((m * t) / (&5 * II))) /
      (&25 * k * II * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2) pow 2 =
           --(&6 * m pow 2 * &25 * k * II * &2 * (&1 + &5 * II * exp ((m * t) / (&5 * II))) *
           ((&5 *  II) * m / (&5 * II)) *  exp ((m * t) / (&5 * II))) /
      (&25 * k * II * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2) pow 2`] THEN
  ASSERT_TAC `(&5 * II) * m / (&5 * II) = m` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_FIELD `--(&6 * m pow 2 *  &25 * k * II * &2 * (&1 + &5 * II * exp ((m * t) / (&5 * II))) *
      m *   exp ((m * t) / (&5 * II))) / (&25 * k * II * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2) pow 2 =           --(&6 * m pow 2 *  m * exp ((m * t) / (&5 * II))) * ((&25 * k * II) * &1 / (&25 * k * II)) *
      &1 / (&25 * k * II) *  &2 *  ((&1 + &5 * II * exp ((m * t) / (&5 * II))) *
       &1 / (&1 + &5 * II * exp ((m * t) / (&5 * II)))) *
        &1 /(&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 3`] THEN
  SUBGOAL_THEN `(&25 * k * II) * &1 / (&25 * k * II) = &1` ASSUME_TAC THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REWRITE_TAC[REAL_ENTIRE] THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  SUBGOAL_THEN `(&1 + &5 * II * exp ((m * t) / (&5 * II))) *
      &1 / (&1 + &5 * II * exp ((m * t) / (&5 * II))) = &1` ASSUME_TAC THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   SUBGOAL_THEN `&0 < exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
   [SIMP_TAC[REAL_EXP_POS_LT];
    ALL_TAC] THEN
   SUBGOAL_THEN `&0 < &1 + &5 * II * exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
   [MATCH_MP_TAC REAL_LT_ADD THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    ASM_REAL_ARITH_TAC];
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  CONV_TAC REAL_FIELD);;



(*---------------------------------------------------------------------------*)
(*           Lemma: Second-Order Derivative of the Exact Solution            *)
(*---------------------------------------------------------------------------*)


let DERIV_SECOND_SOL = prove
 (`!(k:real)(II:real)(t:real) (m:real). k > &0 /\ II > &0  
             ==>  higher_real_derivative_new 2 (\t. finger_movement_solution k II t m) t =

 -- &2 * (&6 * m pow 2) / (II * k * &25) * (m pow 2) * exp ((m * t) / (II * &5)) *
     ((&1 / (&5 * II)) * &1 / ((&1 + II * exp ((m * t) / (II * &5)) * &5) pow 3) -
       &3 *  exp ((m * t) / (II * &5)) * &1 / ((&1 + II * exp ((m * t) / (II * &5)) * &5) pow 4))`,
  REPEAT STRIP_TAC THEN
  SIMP_TAC [ARITH_RULE `2 = SUC 1`] THEN
  REWRITE_TAC [HIGHER_REAL_DERIVATIVE_NEW_ALT; HIGHER_REAL_DERIVATIVE_1] THEN
  ASSERT_TAC `real_derivative (\x. real_derivative (\t. finger_movement_solution k II t m) x)
      t = real_derivative (\t. real_derivative (\t. finger_movement_solution k II t m) t) t ` THENL
  [SIMP_TAC[FUN_EQ_THM];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  POP_ASSUM (K ALL_TAC) THEN
  SIMP_TAC [ARITH_RULE `SUC 1 = 2`] THEN
  SUBGOAL_THEN `!t. real_derivative (\t. finger_movement_solution k II t m) t = --(&2) * ((&6 * (m pow 2)) / (&25 * (k * II))) * m * (exp ((m * t) / (&5 * II))) *
      &1 / ((&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 3)` ASSUME_TAC THENL
  [GEN_TAC THEN
   ASM_SIMP_TAC[DERIV_FIRST_SOL];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  MATCH_MP_TAC HAS_REAL_DERIVATIVE_DERIVATIVE THEN
  REAL_DIFF_TAC THEN
  STRIP_TAC THENL
  [SUBGOAL_THEN `&0 < exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
   [SIMP_TAC[REAL_EXP_POS_LT];
    ALL_TAC] THEN
   SUBGOAL_THEN `&0 < &1 + &5 * II * exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
   [MATCH_MP_TAC REAL_LT_ADD THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    ALL_TAC] THEN
   ASSERT_TAC `&0 < (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2` THENL
   [MATCH_MP_TAC REAL_POW_LT THEN
    ASM_REAL_ARITH_TAC;
    ALL_TAC] THEN
   SIMP_TAC[REAL_ARITH `(&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 3 = (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2 * (&1 + &5 * II * exp ((m * t) / (&5 * II)))`] THEN
   REWRITE_TAC[NONZERO_MUL] THEN
   STRIP_TAC THENL
   [ASM_REAL_ARITH_TAC;
    ASM_REAL_ARITH_TAC];
   ALL_TAC] THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  SIMP_TAC[REAL_MUL_LZERO] THEN
  SIMP_TAC[REAL_SUB_LZERO;REAL_ADD_LID] THEN
  SIMP_TAC[REAL_MUL_RID] THEN
  REWRITE_TAC[ARITH_RULE `3 - 1 = 2`] THEN
  SIMP_TAC[REAL_MUL_AC] THEN
  REWRITE_TAC[REAL_POW_POW; ARITH_RULE `3 * 2 = 6`] THEN
  ABBREV_TAC `E = exp ((m * t) / (II * &5))` THEN
  ABBREV_TAC `D = &1 + II * E * &5` THEN
  SIMP_TAC[REAL_FIELD `m * (E * --(II * E * m / (II * &5) * &5 * &3 * D pow 2) / D pow 6 +
      E * m / (II * &5) * &1 / D pow 3) * (&6 * m pow 2) / (II * k * &25) * -- &2 =
       m * (E * --(II * E * m / (II * &5) * &5 * &3) * ((D * &1 / D) * (D * &1 / D) * &1 / D pow 4) +
      E * m / (II * &5) * &1 / D pow 3) * (&6 * m pow 2) / (II * k * &25) * -- &2 `] THEN
  ASSERT_TAC `D * &1 / D = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   REWRITE_TAC[SYM (ASSUME `&1 + II * E * &5 = D`)] THEN
   REWRITE_TAC[SYM (ASSUME `exp ((m * t) / (II * &5)) = E`)] THEN
   SUBGOAL_THEN `&0 < exp ((m * t) / (II * &5))` ASSUME_TAC THENL
   [SIMP_TAC[REAL_EXP_POS_LT];
    ALL_TAC] THEN
   SUBGOAL_THEN `&0 < &1 + II * exp ((m * t) / (II * &5)) * &5` ASSUME_TAC THENL
   [MATCH_MP_TAC REAL_LT_ADD THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    STRIP_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    ASM_REAL_ARITH_TAC];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  SIMP_TAC[REAL_FIELD `m * (E * --(II * E * m / (II * &5) * &5 * &3) * &1 / D pow 4 +
       E * m / (II * &5) * &1 / D pow 3) * (&6 * m pow 2) / (II * k * &25) * -- &2 =
        m * (E * --(II * E * m / (II) * (&1 / &5 * &5) * &3) * &1 / D pow 4 +  E * m / (II * &5) * &1 / D pow 3) *
      (&6 * m pow 2) / (II * k * &25) * -- &2 `] THEN
  ASSERT_TAC `&1 / &5 * &5 = &1` THENL
  [MATCH_MP_TAC REAL_DIV_RMUL THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  REWRITE_TAC[REAL_FIELD `m * (E * --(II * E * m / II * &3) * &1 / D pow 4 + E * m / (II * &5) * &1 / D pow 3) *
      (&6 * m pow 2) / (II * k * &25) * -- &2 =
         m * (E * --((II * &1 / II) * E * m  * &3) * &1 / D pow 4 + E * m / (II * &5) * &1 / D pow 3) *
      (&6 * m pow 2) / (II * k * &25) * -- &2 `] THEN
  ASSERT_TAC `II * &1 / II = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  CONV_TAC REAL_FIELD);;


(*---------------------------------------------------------------------------*)
(*     Theorem: Verification of the Correctness of the Exact Solution        *)
(*---------------------------------------------------------------------------*)


let VERIF_SOL = prove
 (`!(k:real)(II:real)(t:real) (m:real) (theta:real->real).
     k > &0 /\ II > &0  ==>
          (!(t:real).  theta t =
	       finger_movement_solution k II t m) ==>  finger_movement_eq theta m t II k`,
  REPEAT STRIP_TAC THEN
  REWRITE_TAC[finger_movement_eq] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  ASSERT_TAC `!t. higher_real_derivative_new 2 (\t. finger_movement_solution k II t m) t = -- &2 * (&6 * m pow 2) / (II * k * &25) * (m pow 2) * exp ((m * t) / (II * &5)) *
      ((&1 / (&5 * II)) * &1 / ((&1 + II * exp ((m * t) / (II * &5)) * &5) pow 3) -
        &3 *  exp ((m * t) / (II * &5)) * &1 / ((&1 + II * exp ((m * t) / (II * &5)) * &5) pow 4))` THENL
  [GEN_TAC THEN
   ASM_SIMP_TAC[DERIV_SECOND_SOL];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  POP_ASSUM (K ALL_TAC) THEN
  REWRITE_TAC [HIGHER_REAL_DERIVATIVE_1] THEN
  SUBGOAL_THEN `!t. real_derivative (\t. finger_movement_solution k II t m) t =
      --(&2) * ((&6 * (m pow 2)) / (&25 * (k * II))) * m * (exp ((m * t) / (&5 * II))) *
                      &1 / ((&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 3)` ASSUME_TAC THENL
  [GEN_TAC THEN
   ASM_SIMP_TAC[DERIV_FIRST_SOL];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  REWRITE_TAC[finger_movement_solution] THEN
  POP_ASSUM (K ALL_TAC) THEN
  POP_ASSUM (K ALL_TAC) THEN
  ASSERT_TAC `(&1 + II * exp ((m * t) / (II * &5)) * &5) = (&1 + &5 * II * exp ((m * t) / (&5 * II)))` THENL
  [BINOP_TAC THENL
   [SIMP_TAC[];
    ALL_TAC] THEN
   SIMP_TAC[REAL_MUL_ASSOC] THEN
   SIMP_TAC[REAL_MUL_SYM] THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  POP_ASSUM (K ALL_TAC) THEN
  ABBREV_TAC `E = (&1 + &5 * II * exp ((m * t) / (&5 * II)))` THEN
  REWRITE_TAC[REAL_FIELD `II * -- &2 * (&6 * m pow 2) / (II * k * &25) * m pow 2 * exp ((m * t) / (II * &5)) *
      (&1 / (&5 * II) * &1 / E pow 3 -  &3 * exp ((m * t) / (II * &5)) * &1 / E pow 4) + m * -- &2 *
      (&6 * m pow 2) / (&25 * k * II) * m * exp ((m * t) / (&5 * II)) * &1 / E pow 3 -
        k * ((&6 * m pow 2) / (&25 * (k * II) * E pow 2)) pow 2 + (&6 * m pow 2 * (&6 * m pow 2) / (&25 * (k * II) *
         E pow 2)) / (&25 * II) = (II * &1 / II) * -- &2 * (&6 * m pow 2) / (k * &25) * m pow 2 *
        exp ((m * t) / (II * &5)) * (&1 / (&5 * II) * &1 / E pow 3 - &3 * exp ((m * t) / (II * &5)) * &1 / E pow 4) +
         m * -- &2 * (&6 * m pow 2) / (&25 * k * II) * m * exp ((m * t) / (&5 * II)) * &1 / E pow 3 -
        k * ((&6 * m pow 2) / (&25 * (k * II) * E pow 2)) pow 2 +
          (&6 * m pow 2 * (&6 * m pow 2) / (&25 * (k * II) * E pow 2)) / (&25 * II)`] THEN
  ASSERT_TAC `II * &1 / II = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  POP_ASSUM (K ALL_TAC) THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  SIMP_TAC[REAL_POW_2] THEN
  REWRITE_TAC[REAL_FIELD `-- &2 * (&6 * m * m) / (k * &25) * (m * m) * exp ((m * t) / (II * &5)) *
      (&1 / (&5 * II) * &1 / E pow 3 - &3 * exp ((m * t) / (II * &5)) * &1 / E pow 4) + m *
      -- &2 * (&6 * m * m) / (&25 * k * II) * m * exp ((m * t) / (&5 * II)) * &1 / E pow 3 -
        k * (&6 * m * m) / (&25 * (k * II) * E * E) * (&6 * m * m) / (&25 * (k * II) * E * E) +
        (&6 * (m * m) * (&6 * m * m) / (&25 * (k * II) * E * E)) / (&25 * II) =
         -- &2 * (&6 * m * m) / (k * &25) * (m * m) * exp ((m * t) / (II * &5)) * (&1 / (&5 * II) * &1 / E pow 3 -
       &3 * exp ((m * t) / (II * &5)) * &1 / E pow 4) + m * -- &2 * (&6 * m * m) / (&25 * k * II) *
        m * exp ((m * t) / (&5 * II)) * &1 / E pow 3 - (k * &1 / k) * (&6 * m * m) / (&25 * II * E * E) *
      (&6 * m * m) / (&25 * (k * II) * E * E) + (&6 * (m * m) * (&6 * m * m) / (&25 * (k * II) * E * E)) / (&25 * II)`] THEN
  ASSERT_TAC `k * &1 / k = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  POP_ASSUM (K ALL_TAC) THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  SIMP_TAC[GSYM REAL_POW_2] THEN
  SIMP_TAC[REAL_SUB_LDISTRIB] THEN
  SIMP_TAC[REAL_FIELD `-- &2 *
      (&6 * m pow 2) / (k * &25) *
      m pow 2 *
      exp ((m * t) / (II * &5)) *
      &1 / (&5 * II) *
      &1 / E pow 3 -
      -- &2 *
      (&6 * m pow 2) / (k * &25) *
      m pow 2 *
      exp ((m * t) / (II * &5)) *
      &3 *
      exp ((m * t) / (II * &5)) *
      &1 / E pow 4 +
      m *
      -- &2 *
      (&6 * m pow 2) / (&25 * k * II) *
      m *
      exp ((m * t) / (&5 * II)) *
      &1 / E pow 3 -
      (&6 * m pow 2) / (&25 * II * E pow 2) *
      (&6 * m pow 2) / (&25 * (k * II) * E pow 2) +
      (&6 * m pow 2 * (&6 * m pow 2) / (&25 * (k * II) * E pow 2)) / (&25 * II) =  (-- &12 * m pow 4 * exp ((m * t) / (II * &5))) / (k * &25) *
      (&1 / (&5 * II * E pow 3) - &3 * exp ((m * t) / (II * &5)) * &1 / E pow 4) +
      (-- &12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&25 * k * II * E pow 3) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) + (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2)`] THEN
  SIMP_TAC[REAL_SUB_LDISTRIB] THEN
  SIMP_TAC[REAL_FIELD `(-- &12 * m pow 4 * exp ((m * t) / (II * &5))) / (k * &25) *
       &1 / (&5 * II * E pow 3) -
       (-- &12 * m pow 4 * exp ((m * t) / (II * &5))) / (k * &25) *
       &3 *
       exp ((m * t) / (II * &5)) *
       &1 / E pow 4 +
       (-- &12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&25 * k * II * E pow 3) -
       (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
       (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2) =
      
      (-- &12 * m pow 4 * exp ((m * t) / (II * &5))) / (k * &25) *
       &1 / (&5 * II * E pow 3) -
       (-- &12 * m pow 4 * exp ((m * t) / (II * &5)) * exp ((m * t) / (II * &5))) / (k * &25) *
       &3 *
      
       &1 / E pow 4 +
       (-- &12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&25 * k * II * E pow 3) -
       (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
       (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2)`] THEN
  SUBGOAL_THEN `exp ((m * t) / (II * &5)) * exp ((m * t) / (II * &5)) = exp ((&2 * m * t) / (II * &5))` ASSUME_TAC THENL
  [REWRITE_TAC[GSYM REAL_EXP_ADD] THEN
   AP_TERM_TAC THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_FIELD `(-- &12 * m pow 4 * exp ((m * t) / (II * &5))) / (k * &25) *
      &1 / (&5 * II * E pow 3) -
      (-- &12 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (k * &25) *
      &3 *
      &1 / E pow 4 +
      (-- &12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&25 * k * II * E pow 3) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2) = (-- &12 * m pow 4 * exp ((m * t) / (II * &5))) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) -
      (&12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&25 * k * II * E pow 3) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2)`] THEN
  ASSERT_TAC `exp ((m * t) / (II * &5)) = exp ((m * t) / (&5 * II))` THENL
  [SIMP_TAC[GSYM REAL_EXP_ADD] THEN
   AP_TERM_TAC THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_FIELD `(-- &12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) -
      (&12 * m pow 4 * exp ((m * t) / (&5 * II))) / (&25 * k * II * E pow 3) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2) = (exp ((m * t) / (&5 * II)) / E pow 3) * (
      (-- &12 * m pow 4) / (&125 * k * II) -
      (&12 * m pow 4) / (&25 * k * II)) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2)`] THEN
  SIMP_TAC[REAL_FIELD ` exp ((m * t) / (&5 * II)) / E pow 3 *
      ((-- &12 * m pow 4) / (&125 * k * II) - (&12 * m pow 4) / (&25 * k * II)) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2) = (exp ((m * t) / (&5 * II)) * (-- &72 * m pow 4)) /(&125 * k * II * E pow 3)
       +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2)`] THEN
  ASSERT_TAC ` (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2) = ((&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2)) * (E pow 2 / E pow 2)` THENL
  [ASSERT_TAC `E pow 2 / E pow 2 =  &1` THENL
   [REWRITE_TAC[REAL_POW_2] THEN
    SIMP_TAC[REAL_FIELD `(E * E) / (E * E) = (E * &1 / E) * (E * &1 / E)`] THEN
    ASSERT_TAC `E * &1 / E = &1` THENL
    [MATCH_MP_TAC REAL_DIV_LMUL THEN
     ASSERT_TAC ` E = &1 + &5 * II * exp ((m * t) / (&5 * II))` THENL
     [ASM_MESON_TAC[];
      ALL_TAC] THEN
     ONCE_ASM_REWRITE_TAC[] THEN
     SUBGOAL_THEN `&0 < exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
     [SIMP_TAC[REAL_EXP_POS_LT];
      ALL_TAC] THEN
     SUBGOAL_THEN `&0 < &1 + &5 * II * exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
     [MATCH_MP_TAC REAL_LT_ADD THEN
      STRIP_TAC THENL
      [REAL_ARITH_TAC;
       ALL_TAC] THEN
      MATCH_MP_TAC REAL_LT_MUL THEN
      STRIP_TAC THENL
      [REAL_ARITH_TAC;
       ALL_TAC] THEN
      MATCH_MP_TAC REAL_LT_MUL THEN
      STRIP_TAC THENL
      [ASM_REAL_ARITH_TAC;
       ASM_REAL_ARITH_TAC];
      ASM_REAL_ARITH_TAC];
     ALL_TAC] THEN
    ASM_REWRITE_TAC[] THEN
    REAL_ARITH_TAC;
    ALL_TAC] THEN
   ASM_REWRITE_TAC[] THEN
   SIMP_TAC[REAL_MUL_RID];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_FIELD `(exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) -
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 2) * E pow 2 / E pow 2 = (exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      ((&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4)) * (-- &1 + E pow 2)`] THEN
  ASSERT_TAC `E = &1 + &5 * II * exp ((m * t) / (&5 * II))` THENL
  [ASM_SIMP_TAC[];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_FIELD `(&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 2 = &1 + &10 * II * exp ((m * t) / (&5 * II)) + &25 * II pow 2 * exp ((m * t) / (&5 * II)) * exp ((m * t) / (&5 * II))`] THEN
  ASSERT_TAC `exp ((m * t) / (&5 * II)) * exp ((m * t) / (&5 * II)) = exp ((&2 * m * t) / (&5 * II))` THENL
  [SIMP_TAC[GSYM REAL_EXP_ADD] THEN
   SIMP_TAC[REAL_FIELD `a / b + a / b = (&2 * a) / b`];
   ALL_TAC] THEN
  REWRITE_TAC[ASSUME `exp ((m * t) / (&5 * II)) * exp ((m * t) / (&5 * II)) =
      exp ((&2 * m * t) / (&5 * II))`] THEN
  POP_ASSUM (K ALL_TAC) THEN
  POP_ASSUM (K ALL_TAC) THEN
  POP_ASSUM (K ALL_TAC) THEN
  REWRITE_TAC[ASSUME `&1 + &5 * II * exp ((m * t) / (&5 * II)) = E`] THEN
  SIMP_TAC[REAL_FIELD `(exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) *
      (-- &1 +
       &1 +
       &10 * II * exp ((m * t) / (&5 * II)) +
       &25 * II pow 2 * exp ((&2 * m * t) / (&5 * II))) = (exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) *
      (&10 * II * exp ((m * t) / (&5 * II)) + &25 * II pow 2 * exp ((&2 * m * t) / (&5 * II)))`] THEN
  SIMP_TAC[REAL_ADD_LDISTRIB] THEN
  REWRITE_TAC[REAL_FIELD `(exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) *
      &10 *
      II *
      exp ((m * t) / (&5 * II)) +
      (&36 * m pow 4) / (&625 * k * II pow 2 * E pow 4) *
      &25 *
      II pow 2 *
      exp ((&2 * m * t) / (&5 * II)) =  (exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&625 * k * E pow 4) *  (II  * &1 / II)  * (&1 / II) *
      &10 *
      exp ((m * t) / (&5 * II)) +
      (&36 * m pow 4) / (&625 * k * E pow 4) * (II  * &1 / II) * (II  * &1 / II) *
      &25 *
      exp ((&2 * m * t) / (&5 * II))`] THEN
  ASSERT_TAC `II * &1 / II = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASM_REWRITE_TAC[] THEN
  POP_ASSUM (K ALL_TAC) THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  REWRITE_TAC[REAL_FIELD `(exp ((m * t) / (&5 * II)) * -- &72 * m pow 4) / (&125 * k * II * E pow 3) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&625 * k * E pow 4) *
      &1 / II *
      &10 *
      exp ((m * t) / (&5 * II)) +
      (&36 * m pow 4) / (&625 * k * E pow 4) *
      &25 *
      exp ((&2 * m * t) / (&5 * II)) = (-- &72 * m pow 4 * (exp ((m * t) / (&5 * II)))) / (&125 * k * II * E pow 3) + (&72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 4)  +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II))`] THEN
  ASSERT_TAC `(-- &72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 3) = (-- &72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 3) * (E / E)` THENL
  [ASSERT_TAC `E / E = &1` THENL
   [MATCH_MP_TAC REAL_DIV_REFL THEN
    ASSERT_TAC `E = &1 + &5 * II * exp ((m * t) / (&5 * II))` THENL
    [ASM_MESON_TAC[];
     ALL_TAC] THEN
    ONCE_ASM_REWRITE_TAC[] THEN
    SUBGOAL_THEN `&0 < exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
    [SIMP_TAC[REAL_EXP_POS_LT];
     ALL_TAC] THEN
    SUBGOAL_THEN `&0 < &1 + &5 * II * exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
    [MATCH_MP_TAC REAL_LT_ADD THEN
     STRIP_TAC THENL
     [REAL_ARITH_TAC;
      ALL_TAC] THEN
     MATCH_MP_TAC REAL_LT_MUL THEN
     STRIP_TAC THENL
     [REAL_ARITH_TAC;
      ALL_TAC] THEN
     MATCH_MP_TAC REAL_LT_MUL THEN
     STRIP_TAC THENL
     [ASM_REAL_ARITH_TAC;
      ASM_REAL_ARITH_TAC];
     ASM_REAL_ARITH_TAC];
    ALL_TAC] THEN
   ONCE_ASM_REWRITE_TAC[] THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  SIMP_TAC[REAL_FIELD `(-- &72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 3) *
      E / E +
      (&72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II)) =  (-- &72 * E * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 4) +
      (&72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II))`] THEN
  SIMP_TAC[REAL_FIELD `(-- &72 * E * m pow 4 * exp ((m * t) / (&5 * II))) /
      (&125 * k * II * E pow 4) +
      (&72 * m pow 4 * exp ((m * t) / (&5 * II))) / (&125 * k * II * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II)) = (&72 * m pow 4 * exp ((m * t) / (&5 * II))) /  (&125 * k * II * E pow 4) * (&1 - E) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II))`] THEN
  ASSERT_TAC `E = &1 + &5 * II * exp ((m * t) / (&5 * II))` THENL
  [ASM_SIMP_TAC[];
   ALL_TAC] THEN
  ONCE_ASM_REWRITE_TAC[] THEN
  SIMP_TAC[REAL_FIELD `(&72 * m pow 4 * exp ((m * t) / (&5 * II))) /
      (&125 * k * II * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 4) *
      (&1 - (&1 + &5 * II * exp ((m * t) / (&5 * II)))) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) /
      (&25 * k * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 4) +
      (&36 * m pow 4) /
      (&25 * k * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 4) *
      exp ((&2 * m * t) / (&5 * II)) = (&72 * m pow 4 * -- &5 * II * exp ((m * t) / (&5 * II)) *  exp ((m * t) / (&5 * II))) /
      (&125 * k * II * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 4)
       +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) /
      (&25 * k * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 4) +
      (&36 * m pow 4) /
      (&25 * k * (&1 + &5 * II * exp ((m * t) / (&5 * II))) pow 4) *
      exp ((&2 * m * t) / (&5 * II))`] THEN
  SUBGOAL_THEN `exp ((m * t) / (&5 * II)) * exp ((m * t) / (&5 * II)) = exp ((&2 * m * t) / (&5 * II))` ASSUME_TAC THENL
  [REWRITE_TAC[GSYM REAL_EXP_ADD] THEN
   AP_TERM_TAC THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  REWRITE_TAC[ASSUME `exp ((m * t) / (&5 * II)) * exp ((m * t) / (&5 * II)) =
      exp ((&2 * m * t) / (&5 * II))`] THEN
  REWRITE_TAC[ASSUME `&1 + &5 * II * exp ((m * t) / (&5 * II)) = E`] THEN
  SIMP_TAC[REAL_FIELD `(&72 * m pow 4 * -- &5 * II * exp ((&2 * m * t) / (&5 * II))) /
      (&125 * k * II * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II)) = (&72 * m pow 4 * -- &5 * exp ((&2 * m * t) / (&5 * II))) /
      (&125 * k * E pow 4) * (II * &1 / II) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II))`] THEN
  ASSERT_TAC `II * &1 / II = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  REWRITE_TAC[ASSUME `II * &1 / II = &1`] THEN
  SIMP_TAC[REAL_MUL_RID] THEN
  SIMP_TAC[REAL_FIELD `(&72 * m pow 4 * -- &5 * exp ((&2 * m * t) / (&5 * II))) /
      (&125 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II)) = (-- &360 * m pow 4 * exp ((&2 * m * t) / (&5 * II))) /
      (&125 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II))`] THEN
  REWRITE_TAC[REAL_FIELD `(-- &360 * m pow 4 * exp ((&2 * m * t) / (&5 * II))) / (&125 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II)) = (-- &72 * m pow 4 * exp ((&2 * m * t) / (&5 * II))) / (&25 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II))`] THEN
  SIMP_TAC[REAL_FIELD `(-- &72 * m pow 4 * exp ((&2 * m * t) / (&5 * II))) / (&25 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4) / (&25 * k * E pow 4) * exp ((&2 * m * t) / (&5 * II)) = (-- &72 * m pow 4 * exp ((&2 * m * t) / (&5 * II))) / (&25 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (II * &5))) / (&25 * k * E pow 4) +
      (&36 * m pow 4 * exp ((&2 * m * t) / (&5 * II))) / (&25 * k * E pow 4)`] THEN
  ASSERT_TAC ` exp ((&2 * m * t) / (II * &5)) = exp ((&2 * m * t) / (&5 * II))` THENL
  [AP_TERM_TAC THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  REWRITE_TAC[ASSUME `exp ((&2 * m * t) / (II * &5)) = exp ((&2 * m * t) / (&5 * II))`] THEN
  SUBGOAL_THEN `&0 < exp ((m * t) / (&5 * II))` ASSUME_TAC THENL
  [REWRITE_TAC[REAL_EXP_POS_LT];
   ALL_TAC] THEN
  SUBGOAL_THEN `&0 < E` ASSUME_TAC THENL
  [EXPAND_TAC "E" THEN
   MATCH_MP_TAC REAL_LT_ADD THEN
   CONJ_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   CONJ_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  REWRITE_TAC[GSYM(ASSUME `exp ((m * t) / (&5 * II)) * exp ((m * t) / (&5 * II)) =
      exp ((&2 * m * t) / (&5 * II))`)] THEN
  SUBGOAL_THEN `~(E = &0) /\ ~(k = &0) /\ ~(II = &0)` MP_TAC THENL
  [ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  UNDISCH_TAC `&1 + &5 * II * exp ((m * t) / (&5 * II)) = E` THEN
  CONV_TAC REAL_FIELD);;



(*---------------------------------------------------------------------------*)
(*                 Theorem: Convergency of the Solution                      *)
(*---------------------------------------------------------------------------*)

let CONVERGENCE_SOL = prove
 (`forall k m t II. (II > &0) /\ (k > &0) /\ (m > &0) ==> 
         ((\t. finger_movement_solution k II t m) ---> &0) at_posinfinity`,
  REPEAT STRIP_TAC THEN
  REWRITE_TAC[finger_movement_solution] THEN
  SIMP_TAC [REALLIM_AT_POSINFINITY] THEN
  REPEAT STRIP_TAC THEN
  REWRITE_TAC[REAL_SUB_RZERO] THEN
  EXISTS_TAC `(&5 * II / (&2 * m)) * log ((&6 * m pow 2) / (&625 * k * II pow 3 * e))` THEN
  X_GEN_TAC `x : real` THEN
  DISCH_TAC THEN
  REWRITE_TAC[real_abs] THEN
  SUBGOAL_THEN
      `&0 <= (&6 * m pow 2) / (&25 * (k * II) * (&1 + &5 * II * exp ((m * x) / (&5 * II))) pow 2)`ASSUME_TAC THENL
  [MATCH_MP_TAC REAL_LE_DIV THEN
   STRIP_TAC THENL
   [MATCH_MP_TAC REAL_LE_MUL THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    SIMP_TAC[REAL_POW_2] THEN
    MATCH_MP_TAC REAL_LE_MUL THEN
    ASM_REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LE_MUL THEN
   STRIP_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LE_MUL THEN
   STRIP_TAC THENL
   [MATCH_MP_TAC REAL_LE_MUL THEN
    STRIP_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    ALL_TAC] THEN
   SIMP_TAC[REAL_POW_2] THEN
   MATCH_MP_TAC REAL_LE_MUL THEN
   STRIP_TAC THENL
   [MATCH_MP_TAC REAL_LE_ADD THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LE_MUL THEN
    STRIP_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LE_MUL THEN
    STRIP_TAC THENL
    [ASM_REAL_ARITH_TAC;
     SIMP_TAC[REAL_EXP_POS_LE]];
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LE_ADD THEN
   STRIP_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LE_MUL THEN
   STRIP_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LE_MUL THEN
   STRIP_TAC THENL
   [ASM_REAL_ARITH_TAC;
    SIMP_TAC[REAL_EXP_POS_LE]];
   ALL_TAC] THEN
  ASM_SIMP_TAC[] THEN
  MATCH_MP_TAC REAL_LTE_TRANS THEN
  EXISTS_TAC `(&6 * m pow 2) / (&625 * k * II pow 3 * exp((&2 * m * x) / (&5 * II)))` THEN
  CONJ_TAC THENL
  [REWRITE_TAC[real_div] THEN
   MATCH_MP_TAC REAL_LT_LMUL THEN
   CONJ_TAC THENL
   [MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    REWRITE_TAC[REAL_POW_2] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    ASM_REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_INV2 THEN
   CONJ_TAC THENL
   [MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [MATCH_MP_TAC REAL_POW_LT THEN
     ASM_REAL_ARITH_TAC;
     SIMP_TAC[REAL_EXP_POS_LT]];
    ALL_TAC] THEN
   ABBREV_TAC `a = exp ((m * x) * inv (&5 * II))` THEN
   ASSERT_TAC `&0 < exp ((m * x) * inv (&5 * II))` THENL
   [SIMP_TAC[REAL_EXP_POS_LT];
    ALL_TAC] THEN
   SUBGOAL_THEN `exp ((&2 * m * x) * inv (&5 * II)) = a pow 2` SUBST1_TAC THENL
   [SIMP_TAC[REAL_MUL_ASSOC; REAL_ARITH `&2 * a = &2 * a`] THEN
    SIMP_TAC[EXP_2; GSYM REAL_MUL_ASSOC] THEN
    ASSERT_TAC `a = exp ((m * x) * inv (&5 * II))` THENL
    [ASM_SIMP_TAC[];
     ALL_TAC] THEN
    ONCE_ASM_REWRITE_TAC[] THEN
    REWRITE_TAC[REAL_POW_2] THEN
    SIMP_TAC[GSYM REAL_EXP_ADD] THEN
    SIMP_TAC[GSYM REAL_ADD_LDISTRIB] THEN
    SIMP_TAC[REAL_FIELD `inv (&5 * II) + inv (&5 * II) = &2 * inv (&5 * II)`] THEN
    SIMP_TAC[REAL_MUL_ASSOC] THEN
    SIMP_TAC[REAL_FIELD `((m * x) * &2) * inv (&5 * II) = ((&2 * m) * x) * inv (&5 * II)`];
    ALL_TAC] THEN
   SIMP_TAC[REAL_FIELD `(&1 + &5 * II * a) pow 2 = &1 + &10 * II * a + &25 * II pow 2 * a pow 2`] THEN
   REWRITE_TAC[REAL_ADD_LDISTRIB] THEN
   REWRITE_TAC[REAL_MUL_LID] THEN
   REWRITE_TAC[REAL_MUL_RID] THEN
   SIMP_TAC[REAL_FIELD `(&25 * k * II +
       &25 * (k * II) * &10 * II * a +
       &25 * (k * II) * &25 * II pow 2 * a pow 2) = (&25 * k * II +
       &250 * k * II pow 2 * a +
       &625 * k * II pow 3 * a pow 2)`] THEN
   ASM_REWRITE_TAC[] THEN
   ASSERT_TAC `a = exp ((m * x) * inv (&5 * II))` THENL
   [ASM_SIMP_TAC[];
    ALL_TAC] THEN
   ONCE_ASM_REWRITE_TAC[] THEN
   ABBREV_TAC `A = &625 * k * II pow 3 * exp ((m * x) * inv (&5 * II)) pow 2` THEN
   SIMP_TAC[REAL_FIELD `(A < &25 * k * II + &250 * k * II pow 2 * exp ((m * x) * inv (&5 * II)) + A) <=>
       (&0 < &25 * k * II + &250 * k * II pow 2 * exp ((m * x) * inv (&5 * II)) + A - A)`] THEN
   REWRITE_TAC[REAL_SUB_REFL] THEN
   SIMP_TAC[REAL_ADD_RID] THEN
   MATCH_MP_TAC REAL_LT_ADD THEN
   CONJ_TAC THENL
   [MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    ASM_REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   CONJ_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   CONJ_TAC THENL
   [ASM_REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   CONJ_TAC THENL
   [REWRITE_TAC[REAL_POW_2] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    ASM_REAL_ARITH_TAC;
    SIMP_TAC[REAL_EXP_POS_LT]];
   ALL_TAC] THEN
  ASSERT_TAC `((&6 * m pow 2) / (&625 * k * II pow 3 * exp ((&2 * m * x) / (&5 * II))) * &1 / e <= e * &1 / e) <=>
      ((&6 * m pow 2) / (&625 * k * II pow 3 * exp ((&2 * m * x) / (&5 * II))) <= e)` THENL
  [MATCH_MP_TAC REAL_LE_RMUL_EQ THEN
   MATCH_MP_TAC REAL_LT_DIV THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  ASSERT_TAC `((&6 * m pow 2) / (&625 * k * II pow 3 * exp ((&2 * m * x) / (&5 * II))) <= e) <=>
      ((&6 * m pow 2) / (&625 * k * II pow 3 * exp ((&2 * m * x) / (&5 * II))) * &1 / e <= e * &1 / e)` THENL
  [ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  ASSERT_TAC `e * &1 / e = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  SIMP_TAC[REAL_FIELD `(&6 * m pow 2) / (&625 * k * II pow 3 * exp ((&2 * m * x) / (&5 * II))) *
      &1 / e = (&6 * m pow 2) / (&625 * k * II pow 3 * e) * &1 / exp ((&2 * m * x) / (&5 * II))`] THEN
  SIMP_TAC[REAL_FIELD `(&6 * m pow 2) / (&625 * k * II pow 3 * e) *
      &1 / exp ((&2 * m * x) / (&5 * II)) = (&6 * m pow 2) / (&625 * k * II pow 3 * e) / exp ((&2 * m * x) / (&5 * II))`] THEN
  ASSERT_TAC `((&6 * m pow 2) / (&625 * k * II pow 3 * e) / exp ((&2 * m * x) / (&5 * II)) <=
      &1) <=> ((&6 * m pow 2) / (&625 * k * II pow 3 * e) <= &1 * exp ((&2 * m * x) / (&5 * II)))` THENL
  [MATCH_MP_TAC REAL_LE_LDIV_EQ THEN
   SIMP_TAC[REAL_EXP_POS_LT];
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  ASSERT_TAC `(log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) <= log ((exp ((&2 * m * x) / (&5 * II))))) <=>
      ((&6 * m pow 2) / (&625 * k * II pow 3 * e) <= exp ((&2 * m * x) / (&5 * II))) ` THENL
  [MATCH_MP_TAC LOG_MONO_LE THEN
   CONJ_TAC THENL
   [MATCH_MP_TAC REAL_LT_DIV THEN
    CONJ_TAC THENL
    [SIMP_TAC[REAL_POW_2] THEN
     MATCH_MP_TAC REAL_LT_MUL THEN
     CONJ_TAC THENL
     [REAL_ARITH_TAC;
      ALL_TAC] THEN
     MATCH_MP_TAC REAL_LT_MUL THEN
     ASM_REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [ASM_REAL_ARITH_TAC;
     ALL_TAC] THEN
    MATCH_MP_TAC REAL_LT_MUL THEN
    CONJ_TAC THENL
    [MATCH_MP_TAC REAL_POW_LT THEN
     ASM_REAL_ARITH_TAC;
     ASM_REAL_ARITH_TAC];
    SIMP_TAC[REAL_EXP_POS_LT]];
   ALL_TAC] THEN
  ASSERT_TAC `((&6 * m pow 2) / (&625 * k * II pow 3 * e) <= exp ((&2 * m * x) / (&5 * II))) <=>
      (log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) <= log (exp ((&2 * m * x) / (&5 * II))))` THENL
  [ASM_MESON_TAC[];
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  SIMP_TAC[LOG_EXP] THEN
  ASSERT_TAC `(log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) <= (&2 * m * x) / (&5 * II)) <=>
      (log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * (&5 * II) <= (&2 * m * x))` THENL
  [MATCH_MP_TAC REAL_LE_RDIV_EQ THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   CONJ_TAC THENL
   [REAL_ARITH_TAC;
    ASM_REAL_ARITH_TAC];
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  ASSERT_TAC `(log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * &5 * II) * (&1 / (&2 * m)) <=
      (&2 * m  * x )*  (&1 / (&2 * m)) <=> (log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * &5 * II <= &2 * m * x)` THENL
  [MATCH_MP_TAC REAL_LE_RMUL_EQ THEN
   MATCH_MP_TAC REAL_LT_DIV THEN
   CONJ_TAC THENL
   [REAL_ARITH_TAC;
    ALL_TAC] THEN
   MATCH_MP_TAC REAL_LT_MUL THEN
   CONJ_TAC THENL
   [REAL_ARITH_TAC;
    ASM_REAL_ARITH_TAC];
   ALL_TAC] THEN
  ASSERT_TAC `(log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * &5 * II <= &2 * m * x) <=>
      (log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * &5 * II * &1 / (&2 * m) <=
      &2 * m * x * &1 / (&2 * m))` THENL
  [ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  SIMP_TAC[REAL_FIELD `(log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * &5 * II * &1 / (&2 * m) <=
      &2 * m * x * &1 / (&2 * m)) <=>
               (log ((&6 * m pow 2) / (&625 * k * II pow 3 * e)) * (&5 * II / (&2 * m)) <=
           (&2 * &1 / &2) * (m * &1 / m) * x)`] THEN
  ASSERT_TAC `&2 * &1 / &2 = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   REAL_ARITH_TAC;
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  ASSERT_TAC `m * &1 / m = &1` THENL
  [MATCH_MP_TAC REAL_DIV_LMUL THEN
   ASM_REAL_ARITH_TAC;
   ALL_TAC] THEN
  FIRST_X_ASSUM (fun th -> REWRITE_TAC [th]) THEN
  SIMP_TAC[REAL_MUL_LID] THEN
  ASM_REAL_ARITH_TAC);;




