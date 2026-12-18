/-
  VIDA-Turing v0.4 / ANTIVIDA Hadamard Duality — Pure Lean 4.36.0 Formalization
  Project: VIDA-Turing v0.4 on NVIDIA GeForce GTX 1650 (TU117, sm_75, 4 GB)
  Co-creator & Orchestrator: Miguel Elias Flores

  Pure Lean 4 core (zero Mathlib dependency, exact Int arithmetic, zero floats).
  Formalizes the four algebraic pillars explaining the measured GPU behavior of
  VIDA-Turing v0.4 + Regressive Cholesky-Schur ANTIVIDA-B256:
    1. Hadamard Diagonal Variance Flattening (why diagonal AW-E2b is nearly blind
       to channel outliers in the Walsh-Hadamard rotated domain).
    2. Outlier Spike Transfer to Off-Diagonal Hessian Correlations (100% of excess
       single-channel outlier energy delta moves into off-diagonal entries i != j).
    3. Schur-Complement Optimal Functional Error Cancellation (completion of squares
       proving regressive anti-error c * dw1 = b * d0 is the unique global minimizer
       and strictly reduces functional output error by b^2 * d0^2 > 0).
    4. The ANTIVIDA Dual Paradox (injecting regressive anti-error strictly INCREASES
       weight MSE_W by +(b * d0)^2 while strictly DECREASING functional MSE_Y by
       -(b * d0)^2 in c-scaled exact units).
    5. Concrete verified Walsh-Hadamard instances H_4 and H_8 + concrete numerical
       witnesses certifying non-vacuity of every hypothesis.
-/

namespace AntividaHadamardDuality

/-! ## Section 1: Exact Finite Summation over `Fin n -> Int` -/

/-- Exact integer sum over `Fin n`, defined structurally with zero external dependencies. -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f =>
      finSum (fun i : Fin n => f ⟨i.val, by omega⟩) + f ⟨n, by omega⟩

/-- Pointwise equality of summands implies equality of finite sums. -/
theorem finSum_congr {n : Nat} {f g : Fin n → Int} (h : ∀ k : Fin n, f k = g k) :
    finSum f = finSum g := by
  induction n with
  | zero => rfl
  | succ m ih =>
    simp only [finSum]
    rw [ih (fun i => h ⟨i.val, by omega⟩), h ⟨m, by omega⟩]

/-- Finite sum of identically zero terms is zero. -/
theorem finSum_zero : {n : Nat} → finSum (fun (_ : Fin n) => (0 : Int)) = 0
  | 0 => rfl
  | n + 1 => by
    simp only [finSum]
    rw [finSum_zero, Int.add_zero]

/-- Linearity (additivity) of `finSum`. -/
theorem finSum_add : {n : Nat} → (f g : Fin n → Int) →
    finSum (fun k => f k + g k) = finSum f + finSum g
  | 0, _, _ => by simp [finSum]
  | n + 1, f, g => by
    simp only [finSum]
    rw [finSum_add (fun i : Fin n => f ⟨i.val, by omega⟩) (fun i : Fin n => g ⟨i.val, by omega⟩)]
    omega

/-- Linearity (scalar left factor) of `finSum`. -/
theorem finSum_const_mul : {n : Nat} → (c : Int) → (f : Fin n → Int) →
    finSum (fun k => c * f k) = c * finSum f
  | 0, c, _ => by simp [finSum]
  | n + 1, c, f => by
    simp only [finSum]
    rw [finSum_const_mul c (fun i : Fin n => f ⟨i.val, by omega⟩)]
    rw [Int.mul_add]

/-- Kronecker-delta extraction: summing a single active index `k0` extracts `g k0`. -/
theorem finSum_ite_eq : {n : Nat} → (k0 : Fin n) → (g : Fin n → Int) →
    finSum (fun k : Fin n => if k = k0 then g k else 0) = g k0
  | 0, k0, _ => Fin.elim0 k0
  | n + 1, k0, g => by
    simp only [finSum]
    by_cases hlast : k0.val = n
    · have hk0 : (⟨n, by omega⟩ : Fin (n + 1)) = k0 := by
        ext
        exact hlast.symm
      have hinit :
          finSum (fun i : Fin n =>
            if (⟨i.val, by omega⟩ : Fin (n + 1)) = k0 then g ⟨i.val, by omega⟩ else 0) = 0 := by
        rw [finSum_congr (g := fun _ => 0)]
        · exact finSum_zero
        · intro i
          have hne : (⟨i.val, by omega⟩ : Fin (n + 1)) ≠ k0 := by
            intro heq
            have hval : i.val = k0.val := congrArg Fin.val heq
            omega
          simp [hne]
      rw [hinit, Int.zero_add]
      simp [hk0]
    · have hlt : k0.val < n := by omega
      let k0' : Fin n := ⟨k0.val, hlt⟩
      have hne_last : (⟨n, by omega⟩ : Fin (n + 1)) ≠ k0 := by
        intro heq
        have hval : n = k0.val := congrArg Fin.val heq
        omega
      have hinit :
          finSum (fun i : Fin n =>
            if (⟨i.val, by omega⟩ : Fin (n + 1)) = k0 then g ⟨i.val, by omega⟩ else 0) =
          finSum (fun i : Fin n =>
            if i = k0' then g ⟨i.val, by omega⟩ else 0) := by
        apply finSum_congr
        intro i
        by_cases hi : i = k0'
        · subst hi
          have hi1 : (⟨k0'.val, by omega⟩ : Fin (n + 1)) = k0 := Fin.ext rfl
          simp only [hi1, ↓reduceIte]
        · have hi1 : (⟨i.val, by omega⟩ : Fin (n + 1)) ≠ k0 := by
            intro heq
            apply hi
            exact Fin.ext (congrArg (@Fin.val (n + 1)) heq)
          simp only [hi1, hi, ↓reduceIte]
      rw [hinit, finSum_ite_eq k0' (fun i : Fin n => g ⟨i.val, by omega⟩)]
      have hk0_eq : (⟨k0'.val, by omega⟩ : Fin (n + 1)) = k0 := by
        ext
        rfl
      simp [hne_last, hk0_eq]

/-! ## Section 2: Sign Matrices, Scaled Hadamard Matrices, and Rotated Covariance -/

/-- A sign matrix has entries in `{-1, +1}`, algebraically `(H k j) * (H k j) = 1`. -/
def IsSignMatrix {n : Nat} (H : Fin n → Fin n → Int) : Prop :=
  ∀ k j : Fin n, (H k j) * (H k j) = 1

/-- Distinct columns of `H` are mutually orthogonal under the standard inner product. -/
def HasOrthogonalCols {n : Nat} (H : Fin n → Fin n → Int) : Prop :=
  ∀ i j : Fin n, i ≠ j → finSum (fun k : Fin n => (H k i) * (H k j)) = 0

/-- A scaled Hadamard matrix of order `n` is a `{-1, +1}` matrix with orthogonal columns. -/
def IsScaledHadamard {n : Nat} (H : Fin n → Fin n → Int) : Prop :=
  IsSignMatrix H ∧ HasOrthogonalCols H

/-- Entry `(i, j)` of the Hadamard-rotated diagonal covariance `(H^T diag(sigma2) H)_{i,j}`
    (up to uniform scale `1/n`, omitted to keep integer arithmetic 100% exact). -/
def rotatedCov {n : Nat} (sigma2 : Fin n → Int) (H : Fin n → Fin n → Int) (i j : Fin n) : Int :=
  finSum (fun k : Fin n => (sigma2 k) * (H k i) * (H k j))

/-- Single-channel outlier variance profile: uniform background `s` plus excess `delta` at `k0`. -/
def spikeVariance {n : Nat} (s delta : Int) (k0 : Fin n) (k : Fin n) : Int :=
  if k = k0 then s + delta else s

/-! ## Section 3: Elementary Exact Integer Positivity Helpers -/

/-- Every integer square is non-negative (`0 <= x * x`). -/
theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat m =>
    change 0 ≤ Int.ofNat (m * m)
    simp only [Int.ofNat_eq_natCast]
    omega
  | negSucc m =>
    change 0 ≤ Int.ofNat (Nat.succ m * Nat.succ m)
    simp only [Int.ofNat_eq_natCast]
    omega

/-- Every non-zero integer has strictly positive square (`0 < x * x`). -/
theorem int_sq_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < x * x := by
  cases x with
  | ofNat m =>
    cases m with
    | zero => exact False.elim (hx rfl)
    | succ k =>
      change 0 < Int.ofNat (Nat.succ k * Nat.succ k)
      have hpos : 1 ≤ Nat.succ k * Nat.succ k := by
        rw [Nat.succ_mul]
        omega
      simp only [Int.ofNat_eq_natCast]
      omega
  | negSucc m =>
    change 0 < Int.ofNat (Nat.succ m * Nat.succ m)
    have hpos : 1 ≤ Nat.succ m * Nat.succ m := by
      rw [Nat.succ_mul]
      omega
    simp only [Int.ofNat_eq_natCast]
    omega

/-- `Int` is an integral domain: product of two non-zero integers is non-zero. -/
theorem int_mul_ne_zero {x y : Int} (hx : x ≠ 0) (hy : y ≠ 0) : x * y ≠ 0 := by
  cases x with
  | ofNat mx =>
    cases mx with
    | zero => exact False.elim (hx rfl)
    | succ kx =>
      cases y with
      | ofNat my =>
        cases my with
        | zero => exact False.elim (hy rfl)
        | succ ky =>
          change Int.ofNat (Nat.succ kx * Nat.succ ky) ≠ 0
          have hpos : 1 ≤ Nat.succ kx * Nat.succ ky := by
            rw [Nat.succ_mul]
            omega
          simp
          omega
      | negSucc ky =>
        change -(Int.ofNat (Nat.succ kx * Nat.succ ky)) ≠ 0
        have hpos : 1 ≤ Nat.succ kx * Nat.succ ky := by
          rw [Nat.succ_mul]
          omega
        simp
        omega
  | negSucc kx =>
    cases y with
    | ofNat my =>
      cases my with
      | zero => exact False.elim (hy rfl)
      | succ ky =>
        change -(Int.ofNat (Nat.succ kx * Nat.succ ky)) ≠ 0
        have hpos : 1 ≤ Nat.succ kx * Nat.succ ky := by
          rw [Nat.succ_mul]
          omega
        simp
        omega
    | negSucc ky =>
      change Int.ofNat (Nat.succ kx * Nat.succ ky) ≠ 0
      have hpos : 1 ≤ Nat.succ kx * Nat.succ ky := by
        rw [Nat.succ_mul]
        omega
      simp
      omega

/-! ## Theorem 1: Hadamard Diagonal Variance Flattening -/

/-- **Theorem 1 (`hadamard_diagonal_flattening`)**:
    For any `n`-dimensional variance vector `sigma2` and any sign matrix `H` satisfying
    `(H k j) * (H k j) = 1`, every rotated diagonal entry `(H^T diag(sigma2) H)_{j,j}`
    equals the total trace `\sum_k sigma2 k`, completely independent of column `j`. -/
theorem hadamard_diagonal_flattening
    {n : Nat} (sigma2 : Fin n → Int) (H : Fin n → Fin n → Int)
    (hSign : ∀ k j : Fin n, (H k j) * (H k j) = 1) (j : Fin n) :
    finSum (fun k : Fin n => (sigma2 k) * (H k j) * (H k j)) = finSum sigma2 := by
  apply finSum_congr
  intro k
  rw [Int.mul_assoc, hSign k j, Int.mul_one]

/-- Corollary 1a: Any two columns `j1, j2` have identical rotated diagonal variance,
    proving diagonal activation-weighted quantizers see zero channel anisotropy. -/
theorem hadamard_diagonal_column_invariant
    {n : Nat} (sigma2 : Fin n → Int) (H : Fin n → Fin n → Int)
    (hSign : IsSignMatrix H) (j1 j2 : Fin n) :
    rotatedCov sigma2 H j1 j1 = rotatedCov sigma2 H j2 j2 := by
  unfold rotatedCov
  rw [hadamard_diagonal_flattening sigma2 H hSign j1]
  rw [hadamard_diagonal_flattening sigma2 H hSign j2]

/-- Corollary 1b: Any two variance distributions `sigma2_a, sigma2_b` with equal total trace
    (e.g., flat variance vs. severe single-channel outlier spike) produce identical rotated
    diagonals at every column `j`. -/
theorem hadamard_diagonal_outlier_blindness
    {n : Nat} (sigma2_a sigma2_b : Fin n → Int) (H : Fin n → Fin n → Int)
    (hSign : IsSignMatrix H) (hTrace : finSum sigma2_a = finSum sigma2_b) (j : Fin n) :
    rotatedCov sigma2_a H j j = rotatedCov sigma2_b H j j := by
  unfold rotatedCov
  rw [hadamard_diagonal_flattening sigma2_a H hSign j]
  rw [hadamard_diagonal_flattening sigma2_b H hSign j]
  exact hTrace

/-! ## Theorem 2: Outlier Spike Transfer to Off-Diagonal Correlations -/

/-- **Theorem 2 (`hadamard_spike_to_offdiag`)**:
    For uniform background variance `s` plus a single-channel outlier spike `delta` at `k0`
    (`sigma2 k = if k = k0 then s + delta else s`), column orthogonality for `i != j`
    annihilates the isotropic background `s` and transfers 100% of `delta` into the
    off-diagonal Hessian entry `delta * (H k0 i) * (H k0 j)`. -/
theorem hadamard_spike_to_offdiag
    {n : Nat} (s delta : Int) (k0 : Fin n) (H : Fin n → Fin n → Int)
    (i j : Fin n) (hne : i ≠ j)
    (hOrth : finSum (fun k : Fin n => (H k i) * (H k j)) = 0) :
    finSum (fun k : Fin n => (if k = k0 then s + delta else s) * (H k i) * (H k j)) =
      delta * (H k0 i) * (H k0 j) := by
  have _ := hne
  have hsplit :
      finSum (fun k : Fin n => (if k = k0 then s + delta else s) * (H k i) * (H k j)) =
      finSum (fun k : Fin n =>
        s * ((H k i) * (H k j)) + (if k = k0 then delta * (H k i) * (H k j) else 0)) := by
    apply finSum_congr
    intro k
    by_cases hk : k = k0
    · simp [hk, Int.add_mul, Int.mul_assoc]
    · simp [hk, Int.mul_assoc]
  rw [hsplit, finSum_add, finSum_const_mul, hOrth, Int.mul_zero, Int.zero_add]
  exact finSum_ite_eq k0 (fun k => delta * (H k i) * (H k j))

/-- Corollary 2a: If `H` is a scaled Hadamard matrix and `delta != 0`, every off-diagonal
    covariance entry `(i, j)` (`i != j`) is strictly non-zero and has squared magnitude `delta^2 > 0`. -/
theorem hadamard_spike_offdiag_nonzero
    {n : Nat} (s delta : Int) (k0 : Fin n) (H : Fin n → Fin n → Int)
    (hHad : IsScaledHadamard H) (i j : Fin n) (hne : i ≠ j) (hDelta : delta ≠ 0) :
    rotatedCov (spikeVariance s delta k0) H i j ≠ 0 ∧
    (rotatedCov (spikeVariance s delta k0) H i j) *
      (rotatedCov (spikeVariance s delta k0) H i j) = delta * delta := by
  rcases hHad with ⟨hSign, hOrthAll⟩
  have hcov : rotatedCov (spikeVariance s delta k0) H i j = delta * (H k0 i) * (H k0 j) :=
    hadamard_spike_to_offdiag s delta k0 H i j hne (hOrthAll i j hne)
  rw [hcov]
  have hsq :
      (delta * (H k0 i) * (H k0 j)) * (delta * (H k0 i) * (H k0 j)) = delta * delta := by
    calc
      (delta * (H k0 i) * (H k0 j)) * (delta * (H k0 i) * (H k0 j))
          = (delta * delta) * (((H k0 i) * (H k0 i)) * ((H k0 j) * (H k0 j))) := by
            simp only [Int.mul_left_comm, Int.mul_comm]
      _ = (delta * delta) * (1 * 1) := by rw [hSign k0 i, hSign k0 j]
      _ = delta * delta := by simp
  constructor
  · intro hzero
    have hsq0 : (delta * (H k0 i) * (H k0 j)) * (delta * (H k0 i) * (H k0 j)) = 0 := by
      rw [hzero, Int.mul_zero]
    rw [hsq] at hsq0
    have hpos : 0 < delta * delta := int_sq_pos_of_ne_zero hDelta
    omega
  · exact hsq

/-! ## Theorem 3: Schur-Complement Optimal Functional Error Cancellation -/

/-- Exact 2-column quadratic functional loss `Q(u) = a * d0^2 - 2 * b * d0 * u + c * u^2`,
    where `d0` is column-0 quantization error, `u` is column-1 anti-error (`dw1`),
    `a = H_{00}`, `-b = H_{01}` (off-diagonal Hessian coupling), and `c = H_{11} > 0`. -/
def functionalLoss2Col (a b c d0 u : Int) : Int :=
  a * (d0 * d0) - 2 * b * d0 * u + c * (u * u)

/-- `c`-scaled functional loss expressed directly in the scaled anti-error variable `v = c * dw1`,
    so the exact rational Schur optimum `dw1 = (b * d0) / c` corresponds to the universally
    inhabited integer point `v = b * d0` without requiring `c` to divide `b * d0`. -/
def functionalLossScaled (a b c d0 v : Int) : Int :=
  a * c * (d0 * d0) - 2 * b * d0 * v + v * v

/-- Consistency bridge: evaluating `functionalLossScaled` at `v = c * u` equals `c * Q(u)`. -/
theorem functionalLossScaled_eq_mul (a b c d0 u : Int) :
    c * functionalLoss2Col a b c d0 u = functionalLossScaled a b c d0 (c * u) := by
  unfold functionalLoss2Col functionalLossScaled
  have h1 : c * (a * (d0 * d0)) = a * c * (d0 * d0) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  have h2 : c * (2 * b * d0 * u) = 2 * b * d0 * (c * u) := by
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  have h3 : c * (c * (u * u)) = (c * u) * (c * u) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  rw [Int.mul_add, Int.mul_sub, h1, h2, h3]

/-- Exact completion of squares in scaled variable `v`:
    `a * c * d0^2 - 2 * b * d0 * v + v^2 = (a * c - b^2) * d0^2 + (v - b * d0)^2`. -/
theorem antivida_schur_completion_scaled (a b c d0 v : Int) :
    functionalLossScaled a b c d0 v =
      (a * c - b * b) * (d0 * d0) + (v - b * d0) * (v - b * d0) := by
  unfold functionalLossScaled
  have hexpand1 : (a * c - b * b) * (d0 * d0) = a * c * (d0 * d0) - (b * b) * (d0 * d0) := by
    rw [Int.sub_mul]
  have hexpand2 :
      (v - b * d0) * (v - b * d0) =
        v * v - (v * (b * d0) + (b * d0) * v) + (b * d0) * (b * d0) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    omega
  have hmid : v * (b * d0) + (b * d0) * v = 2 * b * d0 * v := by
    have hcomm : v * (b * d0) = b * d0 * v := by
      simp only [Int.mul_left_comm, Int.mul_comm]
    have hassoc : (b * d0) * v = b * d0 * v := rfl
    have htwo : b * d0 * v + b * d0 * v = 2 * (b * d0 * v) := by omega
    have htwo2 : 2 * (b * d0 * v) = 2 * b * d0 * v := by
      simp only [Int.mul_assoc]
    rw [hcomm, hassoc, htwo, htwo2]
  have hbd : (b * d0) * (b * d0) = (b * b) * (d0 * d0) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  rw [hexpand1, hexpand2, hmid, hbd]
  omega

/-- **Theorem 3 (`antivida_schur_optimal_cancellation`)**:
    1. Exact completion-of-squares identity for `c * Q(u)`:
       `c * (a * d0^2 - 2 * b * d0 * u + c * u^2) = (a * c - b^2) * d0^2 + (c * u - b * d0)^2`.
    2. Unique global optimality of the Cholesky-Schur regressive update `v = b * d0` (`c * u = b * d0`):
       for every `v != b * d0`, the Schur optimum strictly beats `v`.
    3. Strict functional cost reduction over uncompensated quantization (`u = 0` / `v = 0`):
       the reduction equals `(b * b) * (d0 * d0) > 0` whenever `b != 0` and `d0 != 0`. -/
theorem antivida_schur_optimal_cancellation
    (a b c d0 u : Int) :
    c * (a * (d0 * d0) - 2 * b * d0 * u + c * (u * u)) =
      (a * c - b * b) * (d0 * d0) + (c * u - b * d0) * (c * u - b * d0) ∧
    (∀ v : Int, v ≠ b * d0 →
      functionalLossScaled a b c d0 (b * d0) < functionalLossScaled a b c d0 v) ∧
    (b ≠ 0 → d0 ≠ 0 →
      functionalLossScaled a b c d0 0 - functionalLossScaled a b c d0 (b * d0) =
        (b * b) * (d0 * d0) ∧
      0 < (b * b) * (d0 * d0)) := by
  refine ⟨?_, ?_, ?_⟩
  · change c * functionalLoss2Col a b c d0 u = _
    rw [functionalLossScaled_eq_mul, antivida_schur_completion_scaled]
  · intro v hv
    rw [antivida_schur_completion_scaled a b c d0 (b * d0)]
    rw [antivida_schur_completion_scaled a b c d0 v]
    have hzero : (b * d0 - b * d0) * (b * d0 - b * d0) = 0 := by simp
    have hdiff : v - b * d0 ≠ 0 := by omega
    have hpos : 0 < (v - b * d0) * (v - b * d0) := int_sq_pos_of_ne_zero hdiff
    omega
  · intro hb hd0
    have h0 : functionalLossScaled a b c d0 0 = a * c * (d0 * d0) := by
      unfold functionalLossScaled
      simp
    have hopt : functionalLossScaled a b c d0 (b * d0) = (a * c - b * b) * (d0 * d0) := by
      rw [antivida_schur_completion_scaled]
      simp
    have hsub : a * c * (d0 * d0) - (a * c - b * b) * (d0 * d0) = (b * b) * (d0 * d0) := by
      rw [Int.sub_mul]
      omega
    have hbd_ne : b * d0 ≠ 0 := int_mul_ne_zero hb hd0
    have hbd_sq : (b * d0) * (b * d0) = (b * b) * (d0 * d0) := by
      simp only [Int.mul_left_comm, Int.mul_comm]
    have hpos : 0 < (b * b) * (d0 * d0) := by
      rw [← hbd_sq]
      exact int_sq_pos_of_ne_zero hbd_ne
    rw [h0, hopt]
    exact ⟨hsub, hpos⟩

/-! ## Theorem 4: The ANTIVIDA Dual Paradox (MSE_W Increases While MSE_Y Decreases) -/

/-- `c^2`-scaled 2-column squared weight error `(c * d0)^2 + v^2`, where `v = c * dw1`.
    At `v = 0` (uncompensated v3), scaled weight error is `c^2 * d0^2`.
    At `v = b * d0` (ANTIVIDA v0.4), scaled weight error is `(c^2 + b^2) * d0^2`. -/
def weightLossScaled (c d0 v : Int) : Int :=
  (c * d0) * (c * d0) + v * v

/-- **Theorem 4 (`antivida_dual_paradox`)**:
    Whenever off-diagonal Hessian correlation `b != 0`, column-0 quantization error `d0 != 0`,
    and diagonal curvature `c > 0`, the optimal regressive anti-error `v = b * d0`
    (equivalently `c * u = b * d0`) simultaneously:
    1. Strictly INCREASES squared weight error (`MSE_W` rises from `c^2 * d0^2` to `(c^2 + b^2) * d0^2`), AND
    2. Strictly DECREASES functional output error (`c * MSE_Y` drops from `a * c * d0^2` to `(a * c - b^2) * d0^2`). -/
theorem antivida_dual_paradox
    (a b c d0 : Int) (hc : 0 < c) (hb : b ≠ 0) (hd0 : d0 ≠ 0) :
    weightLossScaled c d0 (b * d0) = (c * c + b * b) * (d0 * d0) ∧
    weightLossScaled c d0 0 = (c * c) * (d0 * d0) ∧
    weightLossScaled c d0 0 < weightLossScaled c d0 (b * d0) ∧
    functionalLossScaled a b c d0 (b * d0) < functionalLossScaled a b c d0 0 := by
  have _ := hc
  have hcd : (c * d0) * (c * d0) = (c * c) * (d0 * d0) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  have hbd : (b * d0) * (b * d0) = (b * b) * (d0 * d0) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  have hw_opt : weightLossScaled c d0 (b * d0) = (c * c + b * b) * (d0 * d0) := by
    unfold weightLossScaled
    rw [hcd, hbd, Int.add_mul]
  have hw_zero : weightLossScaled c d0 0 = (c * c) * (d0 * d0) := by
    unfold weightLossScaled
    rw [hcd]
    simp
  have hbd_ne : b * d0 ≠ 0 := int_mul_ne_zero hb hd0
  have hbd_pos : 0 < (b * d0) * (b * d0) := int_sq_pos_of_ne_zero hbd_ne
  have hw_lt : weightLossScaled c d0 0 < weightLossScaled c d0 (b * d0) := by
    unfold weightLossScaled
    simp only [Int.mul_zero, Int.add_zero]
    omega
  have hf_gain := (antivida_schur_optimal_cancellation a b c d0 0).2.2 hb hd0
  have hf_lt : functionalLossScaled a b c d0 (b * d0) < functionalLossScaled a b c d0 0 := by
    have hdiff_eq := hf_gain.1
    have hdiff_pos := hf_gain.2
    omega
  exact ⟨hw_opt, hw_zero, hw_lt, hf_lt⟩

/-- Unscaled formulation of the ANTIVIDA Dual Paradox when `c * u = b * d0` holds over `Int`:
    both `(c * d0)^2 + (c * u)^2 > c^2 * d0^2` AND `Q(u) < Q(0)` (before multiplying by `c > 0`!). -/
theorem antivida_dual_paradox_unscaled
    (a b c d0 u : Int) (hc : 0 < c) (hb : b ≠ 0) (hd0 : d0 ≠ 0) (hu : c * u = b * d0) :
    (c * d0) * (c * d0) + (c * u) * (c * u) = (c * c + b * b) * (d0 * d0) ∧
    (c * c) * (d0 * d0) < (c * d0) * (c * d0) + (c * u) * (c * u) ∧
    functionalLoss2Col a b c d0 u < functionalLoss2Col a b c d0 0 := by
  have hpar := antivida_dual_paradox a b c d0 hc hb hd0
  have hw1 : (c * d0) * (c * d0) + (c * u) * (c * u) = weightLossScaled c d0 (b * d0) := by
    unfold weightLossScaled
    rw [hu]
  have hw0 : weightLossScaled c d0 0 = (c * c) * (d0 * d0) := hpar.2.1
  have hscaled_lt : c * functionalLoss2Col a b c d0 u < c * functionalLoss2Col a b c d0 0 := by
    rw [functionalLossScaled_eq_mul a b c d0 u, hu]
    rw [functionalLossScaled_eq_mul a b c d0 0, Int.mul_zero]
    exact hpar.2.2.2
  have hunscaled_lt : functionalLoss2Col a b c d0 u < functionalLoss2Col a b c d0 0 := by
    apply Decidable.byContradiction
    intro hnot
    have hge : functionalLoss2Col a b c d0 0 ≤ functionalLoss2Col a b c d0 u := by omega
    have hdiff_nonneg : 0 ≤ functionalLoss2Col a b c d0 u - functionalLoss2Col a b c d0 0 := by omega
    have hmul_nonneg : 0 ≤ c * (functionalLoss2Col a b c d0 u - functionalLoss2Col a b c d0 0) := by
      generalize hd : functionalLoss2Col a b c d0 u - functionalLoss2Col a b c d0 0 = d at hdiff_nonneg ⊢
      cases hc_eq : c with
      | ofNat mc =>
        cases hd_eq : d with
        | ofNat md =>
          change 0 ≤ Int.ofNat (mc * md)
          simp only [Int.ofNat_eq_natCast]
          omega
        | negSucc md =>
          rw [hd_eq] at hdiff_nonneg
          omega
      | negSucc mc =>
        rw [hc_eq] at hc
        omega
    rw [Int.mul_sub] at hmul_nonneg
    omega
  refine ⟨?_, ?_, hunscaled_lt⟩
  · rw [hw1, hpar.1]
  · rw [hw1, ← hw0]
    exact hpar.2.2.1

/-! ## Section 5: Concrete Verified Walsh-Hadamard Matrices `H_4` and `H_8` -/

/-- Decidability of universal quantification over `Fin n`, enabling pure kernel verification (`decide`). -/
instance instDecidableForallFin : {n : Nat} → {P : Fin n → Prop} →
    [∀ i : Fin n, Decidable (P i)] → Decidable (∀ i : Fin n, P i)
  | 0, _, _ => isTrue (fun i => Fin.elim0 i)
  | n + 1, P, hDec =>
    let instInit : ∀ i : Fin n, Decidable (P ⟨i.val, by omega⟩) :=
      fun i => hDec ⟨i.val, by omega⟩
    match @instDecidableForallFin n (fun i => P ⟨i.val, by omega⟩) instInit,
          hDec ⟨n, by omega⟩ with
    | isTrue hInit, isTrue hLast =>
      isTrue (fun k => by
        by_cases hk : k.val < n
        · have heq : (⟨k.val, by omega⟩ : Fin (n + 1)) = k := by ext; rfl
          exact heq ▸ hInit ⟨k.val, hk⟩
        · have hkn : k.val = n := by omega
          have heq : (⟨n, by omega⟩ : Fin (n + 1)) = k := by ext; exact hkn.symm
          exact heq ▸ hLast)
    | isFalse hNotInit, _ =>
      isFalse (fun hAll => hNotInit (fun i => hAll ⟨i.val, by omega⟩))
    | _, isFalse hNotLast =>
      isFalse (fun hAll => hNotLast (hAll ⟨n, by omega⟩))

/-- 2-bit parity of bitwise AND for `H_4` Sylvester-Walsh-Hadamard sign matrix. -/
def parity2 (x : Nat) : Bool :=
  xor ((x % 2) == 1) (((x / 2) % 2) == 1)

/-- 3-bit parity of bitwise AND for `H_8` Sylvester-Walsh-Hadamard sign matrix. -/
def parity3 (x : Nat) : Bool :=
  xor (xor ((x % 2) == 1) (((x / 2) % 2) == 1)) (((x / 4) % 2) == 1)

/-- Concrete `4 x 4` Walsh-Hadamard sign matrix `H_4` (`H_{k,j} = (-1)^{<k, j>_2}`). -/
def hadamard4 (k j : Fin 4) : Int :=
  if parity2 (Nat.land k.val j.val) then -1 else 1

/-- Concrete `8 x 8` Walsh-Hadamard sign matrix `H_8` (`H_{k,j} = (-1)^{<k, j>_2}`). -/
def hadamard8 (k j : Fin 8) : Int :=
  if parity3 (Nat.land k.val j.val) then -1 else 1

/-- **Theorem 5a (`hadamard4_is_scaled_hadamard`)**:
    `H_4` satisfies `(H_4 k j)^2 = 1` for all `k, j` and `\sum_k H_{4,k,i} H_{4,k,j} = 0` for `i != j`. -/
theorem hadamard4_is_scaled_hadamard : IsScaledHadamard hadamard4 := by
  unfold IsScaledHadamard IsSignMatrix HasOrthogonalCols
  decide

/-- **Theorem 5b (`hadamard8_is_scaled_hadamard`)**:
    `H_8` satisfies `(H_8 k j)^2 = 1` for all `k, j` and `\sum_k H_{8,k,i} H_{8,k,j} = 0` for `i != j`. -/
theorem hadamard8_is_scaled_hadamard : IsScaledHadamard hadamard8 := by
  unfold IsScaledHadamard IsSignMatrix HasOrthogonalCols
  decide

/-- Concrete witness on `H_8`: background variance `s = 1` with outlier spike `delta = 100`
    at channel `k0 = 3` flattens every rotated diagonal entry to `108` while transferring
    squared correlation `100^2 = 10000` into every off-diagonal pair `i != j`. -/
theorem hadamard8_concrete_outlier_witness :
    (∀ j : Fin 8,
      rotatedCov (spikeVariance 1 100 ⟨3, by omega⟩) hadamard8 j j = 108) ∧
    (∀ i j : Fin 8, i ≠ j →
      (rotatedCov (spikeVariance 1 100 ⟨3, by omega⟩) hadamard8 i j) *
        (rotatedCov (spikeVariance 1 100 ⟨3, by omega⟩) hadamard8 i j) = 10000) := by
  decide

/-- Concrete numerical witness of the ANTIVIDA Dual Paradox (`a = 108, b = 100, c = 108, d0 = 3`):
    - Uncompensated (`v = 0`): scaled weight error `= 104976`, scaled functional loss `= 104976`.
    - ANTIVIDA optimal (`v = b * d0 = 300`): scaled weight error rises to `194976` (`+85.7%`),
      while scaled functional loss drops to `14976` (`-85.7%`!). -/
theorem antivida_concrete_dual_paradox_witness :
    weightLossScaled 108 3 0 = 104976 ∧
    weightLossScaled 108 3 (100 * 3) = 194976 ∧
    functionalLossScaled 108 100 108 3 0 = 104976 ∧
    functionalLossScaled 108 100 108 3 (100 * 3) = 14976 := by
  decide

end AntividaHadamardDuality

/-! ## Axiom Audit Certificates (`#print axioms` for all 22 theorems) -/

#print axioms AntividaHadamardDuality.finSum_congr
#print axioms AntividaHadamardDuality.finSum_zero
#print axioms AntividaHadamardDuality.finSum_add
#print axioms AntividaHadamardDuality.finSum_const_mul
#print axioms AntividaHadamardDuality.finSum_ite_eq
#print axioms AntividaHadamardDuality.int_sq_nonneg
#print axioms AntividaHadamardDuality.int_sq_pos_of_ne_zero
#print axioms AntividaHadamardDuality.int_mul_ne_zero
#print axioms AntividaHadamardDuality.hadamard_diagonal_flattening
#print axioms AntividaHadamardDuality.hadamard_diagonal_column_invariant
#print axioms AntividaHadamardDuality.hadamard_diagonal_outlier_blindness
#print axioms AntividaHadamardDuality.hadamard_spike_to_offdiag
#print axioms AntividaHadamardDuality.hadamard_spike_offdiag_nonzero
#print axioms AntividaHadamardDuality.functionalLossScaled_eq_mul
#print axioms AntividaHadamardDuality.antivida_schur_completion_scaled
#print axioms AntividaHadamardDuality.antivida_schur_optimal_cancellation
#print axioms AntividaHadamardDuality.antivida_dual_paradox
#print axioms AntividaHadamardDuality.antivida_dual_paradox_unscaled
#print axioms AntividaHadamardDuality.hadamard4_is_scaled_hadamard
#print axioms AntividaHadamardDuality.hadamard8_is_scaled_hadamard
#print axioms AntividaHadamardDuality.hadamard8_concrete_outlier_witness
#print axioms AntividaHadamardDuality.antivida_concrete_dual_paradox_witness
