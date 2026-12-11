# Fractional Four-Cycle Bochner–Bregman Decomposition, All-Field Near-Dobrushin Entropic Ricci Curvature, and Critical Collapse of Ising and Curie–Weiss Glauber Dynamics

**Author:** Lluís Eriksson (`lluis.eriksson@airr.science`)  
**License:** MIT (`LICENSE`)

## Overview

This repository is the open-source, machine-verified companion artifact for the paper *"Fractional Four-Cycle Bochner–Bregman Decomposition, All-Field Near-Dobrushin Entropic Ricci Curvature, and Critical Collapse of Ising and Curie–Weiss Glauber Dynamics"*.

We establish four main results for the discrete entropic Ricci curvature $\kappa_{\mathrm{EM}}$ (Erbar–Maas / Mielke) of rate-$1$-per-site heat-bath Glauber dynamics on arbitrary finite Ising models with heterogeneous signed couplings $J=(J_{ij})$ and arbitrary external magnetic fields $h^{\mathrm{ext}} \in \mathbb{R}^n$:

1. **Theorem 1 (Fractional Four-Cycle Bochner–Bregman Decomposition):** Reduces $\kappa_{\mathrm{EM}}$ on any finite graph $G=(V,E)$ to a local four-cycle curvature functional $\Lambda_{\mathrm{4cyc}}(|J_{ij}|,\alpha_{ij}^{-1};h_1,h_2)$ parameterized rationally on $(t_1,t_2)=(\tanh h_1,\tanh h_2)\in[-1,1]^2$, with an exact four-corner curl identity and exact gauge invariance $J_{ij}\leftrightarrow -J_{ij}$ (so ferromagnetic, antiferromagnetic, and frustrated spin-glass interactions enjoy identical lower bounds).
2. **Theorem 2 (Computer-Free Zero-Field Plaquette Theorem):** Five elementary Book Lemmas (A–E) yield
   $$\Lambda_{\mathrm{4cyc}}(J,\lambda;0,0) \ge 1 - \left(\lambda + \frac{1}{2}\right)\tau - \frac{(\lambda\tau)^2}{24(1-\tau)} - C_{\mathrm{sym}}(\tau)\lambda\tau^2 \qquad (\tau = \tanh J \in (0,\tfrac{1}{4}]),$$
   identifying the zero-field analytic ceiling $\beta = \lambda\tau < \sqrt{168}-12 \approx 0.96148$ of the four-cycle method in the small-$J$ limit without computer assistance.
3. **Theorem 3 & Corollary 1 (Full-Range Heterogeneous & Uniform-in-All-$n\ge 2$ Entropic Ricci Curvature):** Using $\alpha_{ij}=1/d$ (bounded-degree graphs) and $\alpha_{ij}=\tanh|J_{ij}|/\beta_0$ (general heterogeneous graphs, making $\lambda_{ij}\tau_{ij}\equiv\beta_0$ identically), an AST-audited zero-float, zero-transcendental-in-box-loop adaptive interval certifier over entire continuous intervals $\tau\in(0,\tau_0]$, all $(h_1,h_2)\in\mathbb{R}^2$, all $u\in\mathbb{R}$, all 3D curl $\omega\in\mathbb{R}$, and all $\hat r\in(0,\infty)$ breaks the $D_{\tanh}=0.50$ benchmark of Erbar–Henderson–Menz–Tetali (2017) uniformly over all external fields, all heterogeneous magnitudes, and all coupling signs:

| Geometry / Class | Certified Full Range | $D_{\tanh}$ | Certified $\kappa_{\mathrm{EM}} \ge$ | Leaf Boxes | $D_{\tanh}$ Gain vs. EHMT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\Delta \le 4$ ($2\mathrm{D}$ $\mathbb{Z}^2$) | all $\|J_{ij}\| \le 0.128$ | $\le 0.5092$ | $0.002$ | $8{,}151$ | $+1.8\%$ |
| $\Delta \le 6$ ($3\mathrm{D}$ $\mathbb{Z}^3$) | all $\|J_{ij}\| \le 0.093$ | $\le 0.5564$ | $0.005$ | $4{,}245$ | $+11.3\%$ |
| $\Delta \le 8$ ($4\mathrm{D}$ $\mathbb{Z}^4$) | all $\|J_{ij}\| \le 0.074$ | $\le 0.5909$ | $0.002$ | $6{,}071$ | $+18.2\%$ |
| $\Delta \le 12$ ($6\mathrm{D}$ $\mathbb{Z}^6$) | all $\|J_{ij}\| \le 0.052$ | $\le 0.6234$ | $0.002$ | $4{,}131$ | $+24.7\%$ |
| Curie–Weiss, **all $n \ge 2$** | all $\beta \in [0, 0.640]$ | $< 0.6400$ | $0.002$ | $8{,}374$ (+bridges) | $+28.0\%$ ($2.26\times$ FM16) |
| Curie–Weiss, **all $n \ge 100$** | all $\beta \in [0, 0.700]$ | $< 0.7000$ | $0.002$ | $6{,}183$ | $+40.0\%$ ($2.47\times$ FM16) |
| Curie–Weiss, **all $n \ge 284$** | all $\beta \in [0, 0.710]$ | $< 0.7100$ | $0.001$ | $4{,}141$ | $+42.0\%$ ($2.50\times$ FM16) |
| Curie–Weiss, **all $n \ge 894$** | all $\beta \in [0, 0.715]$ | $< 0.7150$ | $0.001$ | $2{,}891$ | $+43.0\%$ ($2.52\times$ FM16) |

4. **Theorem 4 (Sharp Supercritical Negativity and $O(1/n)$ Critical Collapse Upper Bound of Curie–Weiss):** Via a single parameter-free uniform-measure test pair $(\rho,\psi)=(\pi_\beta^{-1},\sum_i \sigma_i)$ on $\{-1,+1\}^n$, we prove analytically for all $\beta \ge 0$:
   $$\kappa_{\mathrm{EM}}(\mathrm{CW}_{n,\beta}) \le (1-\beta) + \frac{\beta - \frac{1}{3}\beta^2 + \frac{2}{3}\beta^3}{n} + O_\beta(n^{-2}),$$
   proving strict supercritical negativity for every $\beta > 1$ and large $n$, and an $O(1/n)$ critical collapse upper bound $\kappa_{\mathrm{EM}}(\mathrm{CW}_{n,1}) \le \frac{4}{3n} + O(n^{-2})$ separating $\kappa_{\mathrm{EM}}$ by at least $\Omega(\sqrt{n})$ from the critical spectral gap $\lambda_1(\mathrm{CW}_{n,1}) = \Theta(n^{-1/2})$.

## Verification Layers & Canonical Certificate Hash

```text
CERT_SHA256 = 868b71a8b898c54e40ed187c90e3a87b885fda5b4304bf1958ae99ca90d89a73
```

1. **Constructive `Init`-only Lean 4.36.0 Kernel (`lean/IsingFourCycle/Core.lean` & `AuditAxioms.lean`):**
   - Zero Mathlib/external dependencies, `-DwarningAsError=true`, `0 sorry`, `0 Classical.choice`.
   - 24/24 verified theorems depending only on `[propext, Quot.sound]` (21 theorems) or no axioms at all (3 decidable theorems).
2. **AST-Audited Zero-Float, Zero-Transcendental-in-Loop Interval Certifier (`src/certify_ising_4cycle.py`):**
   - Zero floating-point literals, zero `float()` calls, zero `exp`/`ln`/`tanh` calls inside the Theorem 3 box loop, 50-digit/80-digit `Decimal` arithmetic with $10^{-30}$ guard margins.
   - Generates `data/certificate.json` matching `CERT_SHA256` identically (`44,187` certified boxes across 12 full-range regimes).
3. **Strict `pytest -W error -v` Test Suite (`tests/test_ising_4cycle.py`):**
   - 6/6 tests: AST zero-float audit, Lean 4.36.0 purity & 24-theorem axiom audit, AST zero-transcendental-in-loop audit, `CERT_SHA256` & schema check, independent full $2^n$-state Ising Erbar–Maas verification on bipartite $C_4$, frustrated $K_3$, and heterogeneous spin-glass $K_4$ with nonzero external fields, and independent $(n+1)$-state lumped Curie–Weiss chain check of Theorem 4.

## Reproducing All Results

```bash
# 1. Build Lean 4.36.0 Init-only kernel and audit axioms (24/24 theorems)
cd lean
lake build IsingFourCycle
lake build IsingFourCycle.AuditAxioms
cd ..

# 2. Run zero-float full-range adaptive interval certifier (produces data/certificate.json)
python src/certify_ising_4cycle.py

# 3. Run strict independent test suite (6/6 tests)
pytest -W error -v
```
