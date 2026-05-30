# CALCULUS FOR AI

**The calculus underpinning modern machine learning — built from scratch in pure NumPy, then connected to the model that depends on it.**

A research-grade, 8-week masterclass that rebuilds differential, multivariate, matrix, vector, and variational calculus from first principles. No autograd libraries until we have written our own (twice — forward *and* reverse mode). Every theorem is verified computationally against analytic truth or a second independent method. All notebooks are fully executed.

> Sibling courses: [`linear_algebra_for_ml`](https://github.com/HAYDARKILIC/linear_algebra_for_ml) · [`numerical_methods_for_ml`](https://github.com/HAYDARKILIC/numerical_methods_for_ml) · [`differential_equations_for_ai`](https://github.com/HAYDARKILIC/differential_equations_for_ai) · [`optimization_methods`](https://github.com/HAYDARKILIC/optimization_methods)

---

## Philosophy

Most calculus courses stop at "here is the derivative." This one asks the next question every ML engineer eventually hits: *how is the derivative actually computed, to what precision, and at what cost?* That single thread — from ε–δ limits, through the catastrophic-cancellation wall of finite differences, to dual numbers and finally backpropagation — is the spine of the course. By Week 4 you will have written the engine behind `loss.backward()` in ~80 lines. By Week 8 you will be optimizing over entire functions and will see that the adjoint method training Neural ODEs is just the calculus of variations in disguise.

**Ground rules**
- No high-level autodiff (PyTorch/JAX grad) until we have built it ourselves.
- Pure math + NumPy. Matplotlib for visualization only.
- Every gradient is cross-checked: analytic ↔ numerical ↔ our-own-autodiff.

---

## Curriculum

| Week | Notebook | Core build | Verified against |
|------|----------|-----------|------------------|
| 1 | `01_limits_continuity_epsilon_delta` | ε–δ limit certifier; the finite-difference error U-curve | analytic limits, √(ε_mach) optimal step |
| 2 | `02_finite_diff_complex_step` | Taylor-derived stencils; **complex-step** differentiation; Richardson extrapolation | machine-precision derivatives, no cancellation |
| 3 | `03_forward_mode_dual_numbers` | **Forward-mode autodiff** via a dual-number algebra; seeded Jacobians | analytic Jacobians to 0.0e+00 |
| 4 | `04_reverse_mode_backprop` | **Reverse-mode autodiff** (backprop) + a trained MLP, from scratch | numerical gradient check |
| 5 | `05_multivariate_gradient_jacobian_hessian` | Gradient fields, Jacobian determinants, Hessian eigen-classification, conditioning | analytic operators, GD zig-zag theory |
| 6 | `06_matrix_calculus` | Layout conventions; ∂(xᵀAx), ∂‖Wx−y‖², ∂lndet, ∂tr; a linear layer's backward pass | per-entry finite differences |
| 7 | `07_vector_calculus_pde_operators` | grad/div/curl/Laplacian on a grid; divergence theorem; **diffusion** & score fields | closed-form fields, flux = ∫div |
| 8 | `08_calculus_of_variations` | Euler–Lagrange from the first variation; geodesics; the **ELBO**; optimal control → adjoint | analytic minimizers |

Each notebook follows the same arc: **rigorous derivation → from-scratch implementation → numerical verification → exercises**.

---

## What you will have built by the end

1. A numerical notion of limits, and a measurement of where floating point defeats pure calculus.
2. The full spectrum of numerical-derivative schemes, capped by the complex-step trick (derivatives to machine precision with `h = 1e-200`).
3. **Forward-mode autodiff** as an algebra of dual numbers.
4. **Reverse-mode autodiff** — and a neural network trained entirely on it.
5. Hessian-based curvature analysis and the conditioning theory behind why optimizers struggle.
6. The matrix-calculus identities behind every neural-network layer's backward pass.
7. Vector-calculus operators linking the Laplacian to diffusion models and score matching.
8. The calculus of variations: optimization over functions, the ELBO, and the bridge to Neural ODEs.

---

## Quick start

```bash
git clone https://github.com/HAYDARKILIC/calculus_for_ai.git
cd calculus_for_ai
pip install -r requirements.txt
jupyter lab        # open notebooks/ and run top to bottom
```

The package `src/autograd_mini` contains the reusable forward- and reverse-mode engines built in Weeks 3–4, importable across the later notebooks:

```python
from autograd_mini import Value, Dual          # reverse- and forward-mode scalars
```

---

## Repository layout

```
calculus_for_ai/
├── notebooks/      # 8 fully-executed lecture notebooks
├── src/
│   └── autograd_mini/   # reusable dual-number & reverse-mode engines
├── requirements.txt
├── LICENSE
└── README.md
```

---

## License

MIT. See [`LICENSE`](LICENSE).
