# Native multilayer perceptrons

`neural_network::{MLPClassifier, MLPRegressor}` provide dense, native Rust
estimators. They accept finite, nonempty `Matrix` inputs and, respectively,
integer `Labels` or a single finite `Vector` target. The classifier uses
softmax cross-entropy, including for binary problems, with columns ordered by
the sorted class labels. The regressor uses half squared error. Feature scaling
is strongly recommended.

`MlpOptions::default()` uses one 100-unit ReLU hidden layer, L2 `alpha=0.0001`,
constant SGD `learning_rate=0.001`, `batch_size=200`, `max_iter=200`,
`tol=Some(0.0001)`, `n_iter_no_change=10`, `shuffle=true`, and `seed=0`.
Hidden activations can be `Identity`, `Logistic`, `Tanh`, or `Relu`; an empty
hidden-layer vector produces a linear output model. The final layer is linear
for regression and softmax for classification. Glorot uniform initialization
uses MT19937; logistic hidden activation uses the smaller logistic bound.
Biases are initialized uniformly as well and are not regularized.

Each epoch explicitly shuffles row indices, then processes chunks of at most
`batch_size`; the last chunk may be shorter. Each batch gradient averages its
data loss and adds `alpha / batch_size` times the weights. The recorded epoch
loss is the full-data mean plus `alpha * sum(weights²) / (2 * n_samples)`.
Stopping occurs after `n_iter_no_change` consecutive epochs without an
improvement greater than `tol` over the best loss. Set `tol=None` for exactly
`max_iter` epochs. `loss_curve()` records post-update full-data losses.

`fit` starts from scratch. Calling `warm_start` on a fitted model runs up to
another `max_iter` epochs with the original options, retaining parameters,
random state, best loss and stopping counter. With stopping disabled, two
continuations reproduce one uninterrupted run. Classifier continuation permits
subsets of the original classes but rejects new classes; feature width must
remain unchanged. Failed continuation does not modify the fit.

Run `cargo run --locked --example mlp_comparison` for a small regression and
classification comparison on the same input. Compare its predictions and
probabilities against a separately configured scikit-learn model if desired.
Numerical parity is not promised: this implementation only provides constant
minibatch SGD, no momentum, Adam, LBFGS, early validation split, sample weights,
multilabel classification or multi-output regression. In particular, its
binary classifier has two softmax outputs rather than one logistic output.
