import Std

namespace Kernels

-- For row i of (S K S + alpha I) z = S y, t is the dot product
-- K[i,:] (S z). The returned coefficient is s*z and weight is s².
-- No division by a weight is needed, even for an excluded observation.
theorem weighted_dual (s t alpha z y : Int)
    (solve : s*t + alpha*z = s*y) :
    alpha*(s*z) = s^2*(y-t) := by
  have := congrArg (fun v => s*v) solve
  grind

-- Centering a linear kernel equals taking an inner product after subtracting
-- the training mean, including for a test row x not used to fit that mean.
theorem centered_linear (coords : List (Int × Int × Int)) :
    (coords.map (fun (x,y,_) => x*y)).sum -
    (coords.map (fun (x,_,m) => x*m)).sum -
    (coords.map (fun (_,y,m) => m*y)).sum +
    (coords.map (fun (_,_,m) => m*m)).sum =
    (coords.map (fun (x,y,m) => (x-m)*(y-m))).sum := by
  induction coords with
  | nil => simp
  | cons p rest ih =>
    rcases p with ⟨x,y,m⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- Move row centering through a projection: the centered dot product
-- can use a centered coefficient vector instead of a centered kernel row.
theorem centered_projection (pairs : List (Int × Int)) (a b : Int)
    (ha : (pairs.map Prod.fst).sum = pairs.length * a)
    (hb : (pairs.map Prod.snd).sum = pairs.length * b) :
    (pairs.map (fun (x,w) => (x-a)*w)).sum =
    (pairs.map (fun (x,w) => x*(w-b))).sum := by
  suffices (pairs.map (fun (x,w) => (x-a)*w)).sum + a*(pairs.map Prod.snd).sum =
      (pairs.map (fun (x,w) => x*(w-b))).sum + b*(pairs.map Prod.fst).sum by
    grind
  clear ha hb
  induction pairs with
  | nil => simp
  | cons p rest ih =>
    rcases p with ⟨x,w⟩
    simp only [List.map_cons, List.sum_cons]
    grind

-- Degree-two CSR polynomial expansion. The complement rank for (i,j)
-- equals the number of entries in the preceding rows of the upper
-- triangle plus the displacement j-i within row i. Clear a factor 2.
theorem quadratic_column_rank (p i j : Int) :
    p*(p+1) - 2 - (p-i)*(p-i-1) - 2*(p-1-j) =
    2*p*i - i*(i-1) + 2*(j-i) := by
  grind

-- A signed sparse projection adds +x or -x with equal probability when
-- the coordinate is kept. Out of 2*d equally likely choices, 2*k keep it.
-- The cross term with the accumulated projection cancels exactly.
theorem sparse_sign_energy (d k acc x : Int) :
    k*(acc+x)^2 + k*(acc-x)^2 + 2*(d-k)*acc^2 =
      2*d*acc^2 + 2*k*x^2 := by
  grind

-- After scaling by 1/sqrt(density * number of axes), the expected
-- squared norm equals the input norm. Clear the common denominators.
theorem projection_energy (axes d k input moment : Int)
    (per_axis : d*moment = k*input) :
    d*(axes*moment) = (axes*k)*input := by
  have := congrArg (fun v => axes*v) per_axis
  grind

end Kernels
