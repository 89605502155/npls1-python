"""
Compare the reference Python N-PLS1 implementation against the Rust
`npls1_python` implementation on several datasets.

Run with:  pytest -v tests/test_compare.py
"""

import numpy as np
import pytest

from npls1_python import Npls as RustNpls


# ─────────────────────────────────────────────────────────────────────
# Reference Python implementation
# Paste YOUR original reference `npls` class here (unchanged), or import it.
# Below is the canonical N-PLS1 reference matching the Rust port.
# ─────────────────────────────────────────────────────────────────────
class RefNpls:
    def __init__(self, n_components, a):
        self.n_components = n_components
        self.a = a
        self.w_k = []
        self.w_i = []
        self.bf_array = []
        self.train_error = None

    def fit(self, xtrain, ytrain):
        x = xtrain.astype(float).copy()
        y = ytrain.astype(float).copy()
        y_copy = ytrain.astype(float).copy()

        n0, n1, n2 = x.shape[0], x.shape[1], x.shape[2]
        Tt = np.zeros((n0, self.n_components))
        mass = np.zeros(n0)
        mmas = np.zeros((n0, n1, n2))

        for f in range(self.n_components):
            z = np.zeros((n1, n2))
            for i in range(n0):
                z += y[i] * x[i, :, :]

            Wk, S, WI = np.linalg.svd(z)
            w_k = Wk[:, 0].reshape(n1, 1)
            w_i = WI[0, :].reshape(n2, 1)

            self.w_k.append(w_k)
            self.w_i.append(w_i)

            for h in range(n0):
                Tt[h, f] = (w_i.T @ x[h].T @ w_k).item()

            T = Tt[:, 0:f + 1]
            inner = T @ T.T - self.a * np.eye(n0)
            bf = ((np.linalg.inv(inner) @ T).T) @ y.reshape(n0, 1)
            self.bf_array.append(bf)

            WW = np.kron(w_k, w_i).reshape(n1, n2)
            for g in range(n0):
                mmas[g, :, :] = Tt[g, f] * WW
            x = x - mmas

            tbf = (T @ bf).reshape(n0)
            y = y - tbf
            mass = mass + tbf

        self.train_error = np.mean((mass - y_copy) ** 2)
        return self

    def predict(self, xtest):
        x = xtest.astype(float).copy()
        n0, n1, n2 = x.shape[0], x.shape[1], x.shape[2]
        Tt = np.zeros((n0, self.n_components))
        y = np.zeros(n0)
        mmas = np.zeros((n0, n1, n2))

        for f in range(self.n_components):
            w_k = self.w_k[f]
            w_i = self.w_i[f]
            for h in range(n0):
                Tt[h, f] = (w_i.T @ x[h].T @ w_k).item()

            T = Tt[:, 0:f + 1]
            WW = np.kron(w_k, w_i).reshape(n1, n2)
            for g in range(n0):
                mmas[g, :, :] = Tt[g, f] * WW
            x = x - mmas

            y = y + (T @ self.bf_array[f]).reshape(n0)
        return y


# ─────────────────────────────────────────────────────────────────────
# Datasets
# ─────────────────────────────────────────────────────────────────────
def make_synthetic(seed, n_samples, n_emission, n_excitation):
    rng = np.random.default_rng(seed)
    # low-rank structure + noise so SVD is well-conditioned
    scores = rng.normal(size=(n_samples, 2))
    emi = rng.normal(size=(n_emission, 2))
    exc = rng.normal(size=(n_excitation, 2))
    x = np.einsum("sf,ef,xf->sex", scores, emi, exc)
    x += 0.01 * rng.normal(size=x.shape)
    y = scores[:, 0] * 2.0 + scores[:, 1] * -1.0 + 0.001 * rng.normal(size=n_samples)
    return x.astype(float), y.astype(float)


DATASETS = [
    make_synthetic(0, 8, 5, 4),
    make_synthetic(1, 12, 6, 3),
    make_synthetic(2, 20, 4, 4),
]


@pytest.mark.parametrize("n_components", [1, 2, 3])
@pytest.mark.parametrize("a", [0.0, 1.0, 3.0])
@pytest.mark.parametrize("data_idx", range(len(DATASETS)))
def test_predict_matches_reference(n_components, a, data_idx):
    x, y = DATASETS[data_idx]

    ref = RefNpls(n_components, a).fit(x, y)
    rust = RustNpls(n_components, a)
    rust.fit(x, y)

    ref_pred = ref.predict(x)
    rust_pred = rust.predict(x)

    # Predictions must match (invariant to SVD sign conventions).
    np.testing.assert_allclose(rust_pred, ref_pred, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("data_idx", range(len(DATASETS)))
def test_train_error_matches(data_idx):
    x, y = DATASETS[data_idx]
    ref = RefNpls(2, 1.0).fit(x, y)
    rust = RustNpls(2, 1.0)
    rust.fit(x, y)
    assert abs(rust.train_error - ref.train_error) < 1e-6


def test_not_fitted_raises():
    x, _ = DATASETS[0]
    model = RustNpls(2, 1.0)
    with pytest.raises(RuntimeError):
        model.predict(x)


def test_repr_and_getters():
    x, y = DATASETS[0]
    m = RustNpls(2, 1.0)
    assert "fitted=false" in repr(m)
    m.fit(x, y)
    assert "fitted=true" in repr(m)
    assert m.n_components == 2
    assert m.a == 1.0
    assert len(m.w_k) == 2
    assert len(m.w_i) == 2
    assert len(m.bf_array) == 2