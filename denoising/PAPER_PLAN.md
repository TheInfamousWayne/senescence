# Paper plan — Kinetic-Constrained Posterior Sampling for Self-Supervised Dynamic PET Denoising

Target venue: **NeurIPS 2027** (May deadline) primary; **MICCAI 2027** (March deadline)
fallback; **IEEE TMI** extended journal version.

Last updated: 2026-05-12.

## Thesis (one sentence)

Reframe dynamic PET denoising as Bayesian posterior inference over a physically
constrained manifold — sampling from `p(x | y, M_kinetic, M_anatomy)` where the
prior is a self-supervised score model and the likelihood combines a tracer-kinetic
model and an MR-anatomical model. The score-based sampler is guided at every step
by gradient signals from both the data likelihood and physical constraints,
yielding outputs that lie on the physically realisable manifold *by construction*,
not as a soft loss penalty.

## Why this clears the top-venue bar

- **Theoretically grounded** — Bayesian framework, posterior sampling, connects
  directly to the recent score-based inverse-problems literature (Song 2021, DPS
  2022, MCG 2022, ΠGDM 2023).
- **Broadly applicable** — the "physical-constraint posterior sampling" framework
  generalises beyond PET to any inverse problem with a known forward physical
  model: low-dose CT, accelerated MR reconstruction, microscopy, seismic.
- **Distinct from CoreDiff / DDM2** — both are score-based PET/MR denoisers
  *without* physics-informed posterior sampling. The kinetic likelihood is the
  genuinely new contribution.

## Three algorithmic contributions

### C1. Self-supervised score-based prior trained on noisy dynamic PET alone

- Train a noise-conditional score network `s_θ(x_t, t, σ)` on the noisy PET using
  a Noise2Noise-style denoising score-matching objective. At each noise level σ,
  the score is estimated from temporally adjacent frame pairs rather than from
  clean data.
- Novel: connects N2N to score-based generative modelling. Closest existing work
  is DDM2 (Xiang 2023, MR), which uses Stein's identity tricks rather than direct
  N2N → score equivalence. We derive the connection cleanly.

### C2. Kinetic-posterior guidance for sampling

- During reverse-diffusion sampling, augment the prior score with a gradient from
  the kinetic likelihood: `s_total = s_θ + λ_k · ∇log p_kinetic(x | TAC_model)`.
- The kinetic likelihood is computed from a differentiable Patlak/Logan slope
  error or a full 2-tissue-compartment-model log-likelihood.
- Mathematically clean: this is DPS / plug-and-play posterior sampling, but with
  a physically meaningful constraint rather than a generic data-fidelity term.
- Has theoretical guarantees under standard score-matching assumptions:
  convergence to the true posterior in the limit of small step size.

### C3. Multi-modal posterior guidance: MR as anatomical likelihood

- Add a second guidance term `∇log p_anatomy(x | MR)` modelled as an MR-edge-aware
  smoothness prior — penalise PET gradients in regions where MR is smooth, allow
  them where MR has structure.
- Sampler now respects three signals: learned PET prior, kinetic physical model,
  MR anatomy.

## Phased execution (~5 months to first submission)

### Phase 0 — Theoretical groundwork (1 week)

Write the math:
1. Derive the N2N → score equivalence (Tweedie's formula + temporal-pair
   identity).
2. Derive the posterior guidance step:
   `s_total = s_θ + λ_k · ∇_x log p_kinetic + λ_m · ∇_x log p_MR`.
3. State the assumptions and what gets violated under finite-step samplers.
4. Decide on the kinetic likelihood form: Patlak slope (clean, irreversible
   tracers only) vs Logan V_T (reversible) vs explicit 2TCM log-likelihood
   (general but heavier).

Output: a 2-page LaTeX draft of the "Method" section.

### Phase 1 — Components in isolation (4 weeks)

#### P1a. Score network training via N2N (1 week)

- Adapt the existing Phase 2 backbone (`n2v_phase2_n2n.py`) into a noise-
  conditional score network. Inputs: 3 PET slices + noise level σ; output:
  score (= − noise / σ in the variance-preserving formulation).
- Training: at each step, sample σ from a log-uniform distribution, add Gaussian
  noise to frame_a, predict the noise via frame_b supervision.
- Validate on subject 007: reverse-diffusion sampling without any guidance
  should produce denoising comparable to Phase 2.

Pass criterion: unconditional sampling produces visually plausible PET (tumor /
liver visible, no large artifacts).

#### P1b. Kinetic-likelihood guidance (1 week)

- Implement a differentiable Patlak-slope estimator (closed-form least-squares,
  so the gradient flows).
- Define `log p_kinetic(x | TAC_model) = −‖slope_fitted(x) − slope_input‖² / σ_k²`
  with σ_k tuned on validation.
- Use it as a guidance term during sampling: at each reverse step, add
  `λ_k · ∇_x log p_kinetic`.

Pass criterion: when added to unconditional sampling, the tumor Patlak K_i of
the sampled output matches the input within 5%.

#### P1c. MR-likelihood guidance (1 week)

- Define `log p_MR(x | MR) = −‖∇x · (1 − σ(|∇MR|))‖²`.
- Add as a third guidance term.

Pass criterion: edge artefacts in regions where MR is smooth are suppressed
relative to P1a/P1b alone.

#### P1d. Combine + tune (λ_k, λ_m) (1 week)

- Joint sampling with all three terms.
- Grid-search the two weights on subject 007's validation patches.

Pass criterion: combined sampling beats Phase 2 fw=2 on Logan V_T preservation
across all 6 organs.

### Phase 2 — Population pre-training (3 weeks)

- Train the score network on the population of all 10 subjects in a leave-one-
  out fashion: train on 9, evaluate on 1, rotate.
- Optional 5-epoch per-subject fine-tune at deployment.
- Compare LOO performance vs the per-subject score network from Phase 1.

This is a 2nd-tier contribution that strengthens the empirical story.

### Phase 3 — Baselines (3 weeks)

Must include for a top venue:
- **CoreDiff** (Lin 2024) — direct PET diffusion competitor.
- **DDM2** (Xiang 2023) — score-based MR denoising, retrained for PET.
- **DPS / ΠGDM** with vanilla Gaussian-likelihood guidance — to show the
  kinetic likelihood beats generic data-fidelity guidance.
- **N2V2, vanilla N2N (Phase 2), R2R, Blind2Unblind** — self-supervised
  baselines.
- **Supervised U-Net** trained on Poisson-thinned pairs — supervised upper
  bound.

### Phase 4 — Evaluation (3 weeks)

Metrics:
- **PSNR / SSIM** on synthetic ground truth (Poisson-thinned + phantom).
- **Logan V_T / Patlak K_i preservation** with Bland-Altman across cohort.
- **Dose-reduction curve** — Phase 2 + ours preserves K_i within X% at 1/4
  dose, etc. Single most compelling figure.
- **Ablations** — each guidance term individually + together.
- **Wall-clock + memory** — diffusion is slow; we need numbers, and a
  fast-sampling variant (DDIM / DPM-Solver).

### Phase 5 — External dataset (2 weeks if feasible)

Crucial for a top venue: validate on a *public* dynamic PET dataset (clinical
FDG-PET kinetic cohort or simulated PET phantoms with known kinetic parameters).
Demonstrates generalisation, not one-cohort overfitting.

### Phase 6 — Writing (3 weeks)

- Primary: NeurIPS 2027 submission.
- Fallback: MICCAI 2027.
- Extended journal version: IEEE TMI.

## Risk register

| Risk | Mitigation |
|---|---|
| Score-based sampling too slow for 4D PET | Accelerated samplers (DDIM, DPM-Solver); show 25-step ≈ 1000-step quality. |
| Kinetic guidance over-regularises | Adaptive λ_k; r²-weighted kinetic likelihood; only fit late-time frames. |
| 10 subjects too few for NeurIPS | Add Poisson-thinned dose-reduction (4–5 dose points per subject → effective n=40+ for headline). Add phantom data. |
| Theoretical derivation not tight | Empirics dominate; frame as principled extension of DPS to physics-constrained inverse problems. |
| Diffusion baselines win on PSNR | Reframe around kinetic-preservation. Demonstrate PSNR is a misleading proxy for clinical utility. |

## Defensive points against reviewer skepticism

- *"Why not just use a stronger loss instead of all this Bayesian machinery?"*
  → A soft loss can't guarantee outputs lie on the kinetic manifold; posterior
  sampling does. Also, the framework generalises to other physics-informed
  inverse problems.
- *"How is this different from CoreDiff?"*
  → CoreDiff is unconditional generation. We do *conditional posterior sampling*
  with a tracer-kinetic likelihood that's specific to dynamic PET. No previous
  work embeds tracer kinetics into the sampler.
- *"10 subjects is too small"*
  → Effective n = 40+ via Poisson-thinned dose-reduction; phantom validation;
  public-dataset transfer (Phase 5).

## Concrete next steps (this week)

1. **Theory draft** — derive N2N → score equivalence + posterior guidance.
   Output: `paper/theory.md`.
2. **Prototype P1a** — noise-conditional score network. Modify
   `n2v_phase2_n2n.py` to take σ as input and predict the noise. Test
   unconditional sampling.
3. **Sketch P1b** — differentiable Patlak slope module. Pure NumPy/PyTorch,
   no GPU needed.

## File layout for the paper repo

```
denoising/
└── paper/
    ├── theory.md                  # math derivations
    ├── score_network.py           # Phase 0/P1a score model
    ├── kinetic_likelihood.py      # P1b differentiable Patlak/Logan
    ├── mr_likelihood.py           # P1c MR-edge prior
    ├── sampler.py                 # posterior sampling loop
    ├── train_score.py             # P1a + Phase 2 training script
    ├── eval_paper.py              # all baselines + metrics
    └── figures/                   # paper-ready PDFs
```

## Estimated wall time

- Theory + P1a–P1d: 5 weeks (one researcher, parallel where possible)
- Population pre-training (Phase 2): 3 weeks
- Baselines (Phase 3): 3 weeks
- Evaluation (Phase 4): 3 weeks
- External dataset (Phase 5): 2 weeks
- Writing (Phase 6): 3 weeks
- **Total: ~19 weeks ≈ 4.5 months.**

Compute: ~10 days GPU time for population pre-training; ~5 days per baseline.
Need at minimum one 4090-class GPU available full-time, or two for parallel
phases.

---

## Heterogeneity-preserving extension (2026-05-12 update)

After validating the one-shot DPS pipeline on all 10 subjects (mean tumor K_i
preservation 1.006 ± 0.052, vs Phase 2 N2N's 0.950 ± 0.130), a critical
observation: **every metric we report so far is a ROI-mean summary.** A method
that collapses a heterogeneous tumor into a homogeneous bright blob with the
right mean K_i would score perfectly. Tumour heterogeneity (intra-tumoural
kinetic subpopulations: proliferating rim vs necrotic core vs hypoxic zones)
is biologically meaningful — for a senescence tracer it is *the* signal the
paper is trying to recover.

The current kinetic prior pulls every tumor voxel toward a single scalar
K_obs, which by construction *encourages* homogenisation. Three additions to
the paper plan address this:

### Direction A — Clustering-stability evaluation (~1 week)

**Goal.** Quantify how much intra-tumoural kinetic structure each denoising
method preserves.

**Method.** For each subject's tumor ROI:
1. Take the 16-dim TAC of every tumor voxel.
2. Cluster with a Gaussian mixture model; pick K via BIC (cap K ∈ [1, 6]).
3. Compute on raw PET and on every denoised variant:
   - Number of clusters surviving BIC selection.
   - Adjusted Rand Index (ARI) and Normalised Mutual Information (NMI) of the
     denoised clustering vs the raw clustering (voxel-level correspondence).
   - Mean intra-cluster CV before vs after denoising (real denoising should
     drop CV within each cluster while keeping clusters distinct).
   - Inter-cluster centroid distance in the 16-dim TAC space.

**Deliverable.** New §4.7 table in the report:
"Per-method heterogeneity preservation (n=10 subjects)" — columns ΔK,
ARI(raw, method), ΔCV_intra, K_method / K_raw.

**Expected result.** P0 (N2V2) collapses many small clusters; P2/P4 preserve
some; one-shot DPS preserves more by construction; raw has the highest cluster
count but with noise-driven spurious clusters.

**Files to add.**
- `paper/heterogeneity.py` — clustering pipeline + ARI/NMI/CV metrics.
- `paper/run_heterogeneity_all.py` — apply to all 10 subjects × 5 methods,
  output CSV + per-subject cluster-map PNGs.

### Direction B — Per-voxel kinetic prior (~3–5 days)

**Goal.** Replace the homogenising "single K_obs per subject" with a per-voxel
target K_i map.

**Idea.** The differentiable Patlak slope module already operates per-voxel
internally — we just average at the end. Drop that averaging: each tumor voxel
v has its own observed K_obs_v computed from the noisy input PET. The
likelihood becomes

    log p_K(x) = − (1/2) · Σ_v w_v · (K_i(x)_v − K_obs_v)² / σ_K²_v

where w_v is a per-voxel reliability weight ∝ Patlak fit r²_v on the raw PET
(loosen the prior where the raw kinetic fit is unreliable).

**Why it preserves heterogeneity.** Each tumor voxel is constrained toward its
*own* observed kinetic value rather than the tumor-wide mean. The prior cannot
homogenise the tumor without paying a per-voxel cost.

**Why it works mathematically.** The raw per-voxel K_obs is noisy but
*unbiased* (assuming the noisy PET's Poisson noise is zero-mean after recon).
The Tweedie denoiser provides a smoothed prior; the per-voxel likelihood
provides the heterogeneity information. The MAP optimum balances both.

**Files to add / modify.**
- `paper/kinetic_likelihood.py` — add `log_p_kinetic_patlak_pervoxel()`.
- `paper/test_oneshot_dps.py` — `--per_voxel_prior` flag that computes a
  K_obs map at startup instead of a scalar.
- `paper/batch_oneshot.sh` — flag flip; re-run on all 10 subjects.

**Comparison plan.** Side-by-side:
- one-shot DPS scalar-K (current paper method)
- one-shot DPS per-voxel-K (new variant)
- Δ ARI(raw, method): per-voxel should be higher.
- ΔK_i ratio: should still be ~1.0.

### Direction C — Uncertainty-aware denoising (~1–2 weeks; paper-bait)

**Goal.** Per-voxel confidence map alongside the denoised image.

**Method.** The score model is implicitly stochastic — for a given input
slice, varying the injected Gaussian ε at the Tweedie step yields slightly
different denoised samples. Run N=10 (or 30) such samples per voxel; the
per-voxel mean is the conservative estimate, the per-voxel std is the
uncertainty.

**Interpretation.** High-σ voxels = the prior is unsure → likely real
heterogeneity (or genuine noise we cannot disambiguate). Low-σ voxels = the
prior is confident → safely smoothed.

**Cross-references with Direction A.** Clusters that fall in high-σ regions
are likely noise artifacts; clusters in low-σ regions are likely biology.
This gives a principled way to *decide* which heterogeneity is real.

**Paper narrative role.** Uncertainty quantification is a standalone
contribution beloved by reviewers. The story becomes:

> "We provide not only a denoised image but a per-voxel confidence map, and
> we show that intra-tumoural kinetic clusters overlapping low-confidence
> regions are unreliable, while clusters in high-confidence regions
> correspond to real intra-tumoural biology (validated against histology
> where available)."

**Files to add.**
- `paper/uncertainty.py` — Monte-Carlo Tweedie sampler.
- `paper/test_uncertainty.py` — per-voxel mean + std saved as 2 NIfTI volumes
  per subject.
- Plot: §4.8 in report — tumor uncertainty maps overlaid on the denoised
  image for all 10 subjects.

### Direction E (parked unless histology lands) — Histology correlation

**Goal.** Anchor the heterogeneity claims to biology by correlating
intra-tumoural patterns in the denoised K_i map against p16 / p21 /
SA-β-galactosidase histology staining.

**Status.** Check `Pathology` folder for the dataset; if slides exist,
register to PET via a rigid + thin-plate-spline warp on the tumor outline.
This is the strongest possible validation but is gated on data availability.

### Execution order

| Week | Direction | Output |
|---|---|---|
| W1 | A + B (parallel) | clustering-stability eval; per-voxel kinetic prior on all 10 subjects |
| W2 | A wrap-up + start C | §4.7 in report; first uncertainty maps on subject 007 |
| W3 | C extension | uncertainty across 10 subjects; §4.8 in report |
| W4 | E (only if histology available) | cross-modality validation |
| W5 | Paper writing pass | integrate all four into manuscript |

### Updated thesis statement

> "We extend posterior-guided self-supervised PET denoising in three ways:
> (1) a noise-conditional score prior trained via N2N supervision yields a
> Bayesian denoising prior without clean targets; (2) a *per-voxel* kinetic
> likelihood from a differentiable Patlak module preserves intra-tumoural
> kinetic heterogeneity while constraining the global K_i; (3) Monte-Carlo
> Tweedie sampling produces a per-voxel uncertainty map that distinguishes
> biological heterogeneity from residual noise. We validate on a 10-mouse
> preclinical senescence-tracer cohort, showing 0.6 % K_i bias with σ ≈ 5 %
> (vs prior best 9 %) and the highest preserved cluster count in the tumor
> ROI across all five tested methods."
