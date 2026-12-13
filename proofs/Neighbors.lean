import Std

/- A neighbor is a (distance, training row) pair. Only comparisons matter,
   so distances can be represented by their ranks, with ties assigned equal ranks. -/
namespace Neighbors

def before (query candidate : Nat × Nat) : Bool :=
  decide (candidate.1 < query.1 ∨
    (candidate.1 = query.1 ∧ candidate.2 < query.2))

-- After partitioning, k retained rows are at or below the cutoff.
-- A later row at the cutoff loses the tie, even if more rows arrive.
theorem cutoff_safe (kept rest : List (Nat × Nat)) (k cutoff d i : Nat)
    (size : kept.length = k)
    (kept_bound : ∀ p ∈ kept, p.1 ≤ cutoff ∧ p.2 < i)
    (skip : cutoff ≤ d) :
    k ≤ (kept ++ rest).countP (before (d, i)) := by
  have all : kept.countP (before (d, i)) = kept.length := by
    apply List.countP_eq_length.mpr
    intro p hp
    have h := kept_bound p hp
    simp only [before, decide_eq_true_eq]
    omega
  rw [List.countP_append, all, size]
  omega

-- Common-denominator integer weights encode exact rational votes. Multiplying
-- each by the same positive factor preserves both winners and ties.
theorem vote_order (a b scale : Nat) (positive : 0 < scale) :
    scale * a ≤ scale * b ↔ a ≤ b :=
  Nat.mul_le_mul_left_iff positive

-- Every nonzero-distance neighbor has zero influence when an exact match exists.
def exactVotes (pairs : List (Nat × Nat)) (label : Nat) : Nat :=
  pairs.countP (fun p => decide (p.1 = 0 ∧ p.2 = label))

theorem ignore_distant (near rest : List (Nat × Nat)) (label : Nat)
    (positive : ∀ p ∈ rest, 0 < p.1) :
    exactVotes (near ++ rest) label = exactVotes near label := by
  induction rest with
  | nil => simp
  | cons p ps ih =>
    have hp : p.1 ≠ 0 := Nat.ne_of_gt (positive p (by simp))
    have tail := ih (by
      intro q hq
      exact positive q (List.mem_cons_of_mem _ hq))
    simpa [exactVotes, List.countP_cons, hp] using tail

-- DBSCAN sorts rows by one coordinate. If a row is within the full radius,
-- its signed displacement d cannot fall outside the inclusive search window.
theorem radius_window (d radius rest : Int) (hr : 0 ≤ radius) (hs : 0 ≤ rest)
    (inside : d*d + rest ≤ radius*radius) :
    -radius ≤ d ∧ d ≤ radius := by
  constructor
  · by_cases h : -radius ≤ d
    · exact h
    have := Int.mul_pos (show 0 < -d-radius by omega) (show 0 < -d+radius by omega)
    grind
  · by_cases h : d ≤ radius
    · exact h
    have := Int.mul_pos (show 0 < d-radius by omega) (show 0 < d+radius by omega)
    grind

end Neighbors
