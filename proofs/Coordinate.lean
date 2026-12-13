import Std

namespace Coordinate

-- Twice the part of the ElasticNet objective depending on one coefficient.
-- a is the squared column norm plus L2 penalty, b the partial correlation,
-- and t the L1 threshold. Use integer units with denominators cleared.
def magnitude (x : Int) := if x < 0 then -x else x
def loss (a b t x : Int) := a*x*x - 2*b*x + 2*t*magnitude x

private theorem support_bound (t g x : Int) (lo : -t ≤ g) (hi : g ≤ t) :
    g*x ≤ t*magnitude x := by
  unfold magnitude
  split
  · have := Int.mul_le_mul_of_nonneg_right lo (show 0 ≤ -x by omega)
    grind
  · exact Int.mul_le_mul_of_nonneg_right hi (by omega)

-- A soft-thresholded coordinate minimizes the objective over all replacements.
-- The residual correlation b-a*w is +t or -t for active coefficients, and
-- anywhere in [-t,t] at zero.
theorem coordinate_minimum (a b t w x : Int) (ha : 0 ≤ a)
    (lo : -t ≤ b-a*w) (hi : b-a*w ≤ t)
    (active : (b-a*w)*w = t*magnitude w) :
    loss a b t w ≤ loss a b t x := by
  have h := support_bound t (b-a*w) x lo hi
  have sq : 0 ≤ (x-w)*(x-w) := by
    by_cases side : 0 ≤ x-w
    · exact Int.mul_nonneg side side
    · have neg : 0 ≤ -(x-w) := by omega
      have := Int.mul_nonneg neg neg
      grind
  have penalty := Int.mul_nonneg ha sq
  unfold loss
  grind

theorem zero_below_threshold (a b t x : Int)
    (ha : 0 ≤ a) (lo : -t ≤ b) (hi : b ≤ t) :
    loss a b t 0 ≤ loss a b t x := by
  apply coordinate_minimum a b t 0 x ha
  · simpa using lo
  · simpa using hi
  · simp [magnitude]

end Coordinate
