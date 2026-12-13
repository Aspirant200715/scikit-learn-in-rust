import Std

namespace NaiveBayes

-- Adding alpha to each count increases the multinomial denominator by
-- exactly alpha times the vocabulary size, including terms with count zero.
theorem smoothed_total (counts : List Nat) (alpha : Nat) :
    (counts.map (· + alpha)).sum = counts.sum + counts.length * alpha := by
  induction counts with
  | nil => simp
  | cons c cs ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.add_mul, Nat.one_mul]
    omega

-- For one class, store the Bernoulli present/absent likelihood numerators.
-- The denominator is common to both outcomes of the same feature.
structure Term where
  seen : Bool
  yes : Nat
  no : Nat

def dense (t : Term) := if t.seen then t.yes else t.no
def numerator (t : Term) := if t.seen then t.yes else 1
def denominator (t : Term) := if t.seen then t.no else 1

-- Multiply the absent baseline by yes/no odds only for observed terms.
-- Clearing the denominators proves equality to visiting every feature.
theorem sparse_bernoulli (terms : List Term) :
    (terms.map dense).prod * (terms.map denominator).prod =
      (terms.map Term.no).prod * (terms.map numerator).prod := by
  induction terms with
  | nil => simp
  | cons t ts ih =>
    have term : dense t * denominator t = t.no * numerator t := by
      cases h : t.seen <;> simp [dense, denominator, numerator, h, Nat.mul_comm]
    simp only [List.map_cons, List.prod_cons]
    rw [Nat.mul_mul_mul_comm, term, ih]
    ac_rfl

end NaiveBayes
