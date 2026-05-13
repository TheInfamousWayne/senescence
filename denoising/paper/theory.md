# Theory — Kinetic-Constrained Posterior Sampling for Self-Supervised Dynamic PET Denoising

Draft notation and derivations for the Methods section.

## 1. Notation

- `x ∈ ℝ^{H×W×D×T}` — the clean dynamic PET volume; `T` time frames.
- `y ∈ ℝ^{H×W×D×T}` — the noisy observed PET.
- `M ∈ ℝ^{H×W×D}` — the (already coregistered) MR volume.
- For a frame pair `(a, b)` within window `W` we write `y_a, y_b`.
- `x_t` for `t ∈ [0, 1]` — a diffusion-perturbed version of `x` at "diffusion
  time" `t`, with marginal `x_t = x + σ(t) · ε`, `ε ∼ 𝒩(0, I)`,
  `σ : [0, 1] → [0, σ_max]` monotonically increasing.

We work in the *variance-exploding* (VE) SDE parameterisation: `dx_t = √(dσ²/dt) dw_t`. Equivalently, the noise level σ is the diffusion time.

## 2. Self-supervised score from Noise2Noise

### 2.1 Standard score matching with clean data

Vincent (2011), Song & Ermon (2019): if we have clean samples `x ∼ p_{data}(x)`,
the optimal denoising score `∇_{x_t} log p_t(x_t)` is learned via

```
L_DSM(θ) = E_{t,x,ε} ‖s_θ(x_t, σ(t)) − (x − x_t)/σ²(t)‖²
```

where the target is the rescaled noise direction. We **don't have clean `x`**.

### 2.2 Noise2Noise as score supervision

**Key claim.** For dynamic PET with adjacent time frames `(y_a, y_b)` that
share the *same underlying signal* `x` (or differ only by quasi-equilibrium
kinetics) and have *independent zero-mean noise*, the N2N target `y_b` is an
unbiased estimator of `x` *conditional on `y_a`*.

Therefore, the denoising score-matching objective with `y_b` substituted for
`x` is unbiased in expectation:

```
L_N2N-DSM(θ) = E_{(a,b),t,ε} ‖s_θ(y_a + σ ε, σ) − (y_b − (y_a + σ ε))/σ²‖²
```

This is the Noise2Noise variant of denoising score matching. The proof rests
on:
1. `E[y_b | x] = x` (zero-mean noise).
2. `MSE(f(x), y_b)` and `MSE(f(x), x)` differ only by a `θ`-independent
   constant `Var(y_b | x)`.

### 2.3 Score from temporally paired observations

Equivalent form (Tweedie's formula): if `s_θ(x_t, σ)` approximates the score,
then the optimal MMSE denoiser is

```
x̂(x_t, σ) = x_t + σ² · s_θ(x_t, σ).
```

We supervise `x̂` via N2N: predict `y_b` from `(y_a + σε)`. The implicit
score is recovered via rearrangement.

### 2.4 Multi-frame extension

For multi-frame N2N (input `y_a` at frame `a`, target across a window
`{b : |a−b| ≤ W}`), the score estimate is averaged over pairs. The window
introduces a small kinetic-drift bias, controllable with `W`. For our tracer
`W = 2` is empirically optimal (see Phase 2 ablation in PAPER_PLAN.md).

## 3. Posterior sampling with physical priors

### 3.1 Bayesian formulation

We want samples from

```
p(x | y, M, K) ∝ p(y | x) · p(K | x) · p(M | x) · p(x)
```

where:
- `p(x)` — the learned PET prior (score model from §2).
- `p(y | x)` — the observation model (Gaussian / Poisson noise around `x`).
  We assume it's encoded by the trained score's matching to N2N noise level.
- `p(K | x)` — the **tracer-kinetic likelihood** (the contribution).
- `p(M | x)` — the **MR-anatomy likelihood** (multi-modal prior).

### 3.2 Reverse SDE with guidance

The variance-exploding reverse SDE is

```
dx_t = − σ²(t) ∇_{x_t} log p_t(x_t | y, M, K) dt + σ(t) d w̄_t.
```

Decomposing the conditional score:

```
∇_{x_t} log p_t(x_t | y, M, K)
   ≈ ∇_{x_t} log p_t(x_t)
       + ∇_{x_t} log p(y | x_t)
       + ∇_{x_t} log p(K | x_t)
       + ∇_{x_t} log p(M | x_t)
```

where the conditional likelihoods are computed via the **Tweedie estimate**

```
x̂_t := x_t + σ²(t) · s_θ(x_t, σ),
```

and the surrogate likelihoods are evaluated at `x̂_t`.

In the *Diffusion Posterior Sampling* (DPS) formulation (Chung et al. 2022):

```
∇_{x_t} log p(C | x_t) ≈ ∇_{x_t} log p(C | x̂_t)
                       = (∂ x̂_t/∂ x_t)ᵀ · ∇_{x̂} log p(C | x̂_t)
                       ≈ ∇_{x̂} log p(C | x̂_t)
```

(treating `∂x̂_t/∂x_t ≈ I` is the standard DPS approximation.)

### 3.3 Kinetic-posterior guidance (contribution C2)

Define the kinetic likelihood as a Gaussian penalty around the Patlak slope
of the *input* PET:

```
log p_kinetic(K | x) = − (1/2σ_K²) · ‖K̂(x) − K_obs‖²
                       + const.
```

where:
- `K̂(x)` is the Patlak slope of the **target organ TAC computed from `x`**,
  obtained via differentiable closed-form least-squares (Appendix A).
- `K_obs` is the same slope computed from the noisy input (or a Logan V_T if
  reversible binding is assumed).
- `σ_K` is a hyperparameter; can be set by validation r².

The gradient `∇_x log p_kinetic(K | x)` flows through the closed-form Patlak
fit. The DPS-style guidance term is

```
λ_K · ∇_{x̂_t} log p_kinetic(K | x̂_t)
```

added to the prior score at each reverse step.

### 3.4 MR-anatomy guidance (contribution C3)

Edge-aware smoothness prior conditional on MR:

```
log p_MR(M | x) = − (1/2σ_M²) · ‖∇x · (1 − σ(α · |∇M|))‖²
                  + const.
```

- `|∇M|` — MR gradient magnitude at each voxel.
- `σ(·)` — logistic squashing; large where MR has an edge, small where MR is
  smooth.
- `α` — gradient sensitivity hyperparameter.

PET gradients are penalised wherever MR is smooth, allowed wherever MR shows
a structural transition. This is the Bowsher-style prior in differentiable
form.

### 3.5 Combined update rule

The reverse step (variance-exploding, Euler-Maruyama with step `Δσ`) is:

```
x_{t−Δt} ← x_t + (Δσ)² · [
      s_θ(x_t, σ)
    + λ_K · ∇_{x̂_t} log p_kinetic(K | x̂_t)
    + λ_M · ∇_{x̂_t} log p_MR(M | x̂_t)
  ] + Δσ · ξ,    ξ ∼ 𝒩(0, I)
```

## 4. Why this is a contribution

1. **Self-supervised score from N2N.** Closes a small gap between the
   score-matching and N2N literatures; lets us learn a score model with no
   clean PET ground truth.
2. **Physics-informed posterior sampling.** DPS and its descendants
   (ΠGDM, MCG) use *data-fidelity* likelihoods (`y = Ax + n`). We instead use
   a likelihood derived from the *tracer kinetic model*, which is task-
   specific and physically meaningful. This is the headline novel piece.
3. **Multi-modal posterior.** Anatomical guidance via MR is added without
   joint training — the MR likelihood is closed-form.

The combination (1 + 2 + 3) is, to our knowledge, novel for dynamic PET
denoising and is broadly extensible to other physics-constrained inverse
problems (low-dose CT with k-space physics, accelerated MR with motion priors,
etc.).

## 5. Appendix A — Differentiable Patlak slope

For each voxel patch (or whole-organ ROI) we compute the TAC across frames
`{C_T(t_i)}` and the blood-pool TAC `{C_p(t_i)}` (estimated from a blood
ROI in the noisy input — held fixed during sampling).

Patlak transform:
- `y_i := C_T(t_i) / C_p(t_i)`
- `x_i := ∫_0^{t_i} C_p(τ) dτ / C_p(t_i)`

Restricted to "late" frames `t_i ≥ t_late` (in our case `t_late = 15 min`).
The Patlak slope `K_i` and intercept are the closed-form least-squares
solution:

```
β = (Xᵀ X)⁻¹ Xᵀ y     where X = [x | 1] over late frames.
K_i = β[0].
```

This is differentiable in `C_T(t_i)`, hence in the candidate `x̂_t` at each
sampling step. PyTorch implementation in `kinetic_likelihood.py` (P1b).

## 6. Open questions for the implementation

- Should `C_p(t)` be re-derived from the candidate `x̂_t` at each step, or
  held fixed from the noisy input? Holding it fixed is cleaner and more
  stable; re-deriving could be ablated.
- The Patlak r² is a useful weight on `λ_K` (low r² → low confidence
  in the constraint).
- Number of reverse steps: with DPM-Solver we should be able to do ≤ 30
  steps for 25–50 dB PSNR. Wall-clock for a 4D PET volume needs to be
  measured.
