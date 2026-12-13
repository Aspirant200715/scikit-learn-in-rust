import Std

namespace Baselines

-- Completing the square for a constant predictor: n times its squared error
-- exceeds the optimum by (n*c - total)^2. No division or integral mean needed.
theorem mean_excess (n total squares c : Int) :
    n * (squares - 2*c*total + n*c*c) - (n*squares - total*total) =
      (n*c-total)*(n*c-total) := by
  grind

-- Pair the smallest target with the largest, and so on. Any median m
-- lies in every resulting interval, including for an even number of rows.
def pairCost (p : Int × Int) (c : Int) : Nat :=
  (p.1 - c).natAbs + (p.2 - c).natAbs

theorem median_minimizes_pairs (pairs : List (Int × Int)) (m c : Int)
    (straddle : ∀ p ∈ pairs, p.1 ≤ m ∧ m ≤ p.2) :
    (pairs.map (pairCost · m)).sum ≤ (pairs.map (pairCost · c)).sum := by
  induction pairs with
  | nil => simp
  | cons p rest ih =>
    have bounds := straddle p (by simp)
    have head : pairCost p m ≤ pairCost p c := by
      unfold pairCost
      omega
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add head (ih (fun q h => straddle q (List.mem_cons_of_mem _ h)))

-- With odd sample count, the unpaired middle observation is the median.
theorem median_minimizes_odd (pairs : List (Int × Int)) (m c : Int)
    (straddle : ∀ p ∈ pairs, p.1 ≤ m ∧ m ≤ p.2) :
    (pairs.map (pairCost · m)).sum ≤ (pairs.map (pairCost · c)).sum + (m-c).natAbs := by
  have := median_minimizes_pairs pairs m c straddle
  omega

end Baselines
