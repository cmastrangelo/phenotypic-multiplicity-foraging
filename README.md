# Phenotypic Multiplicity and Coherent Behavioral De-Synchronization in Embodied Foraging

Companion simulation code, verified summary datasets, unit tests, figure-reproduction scripts, and manuscript source for:

> **Phenotypic Multiplicity and Coherent Behavioral De-Synchronization Raise Carrying Capacity in an Embodied Foraging Ecology**  
> Carlos Mastrangelo (2026)

## Overview

In a minimal homogeneous-resource embodied foraging ecology standardized under fair mechanics (a $100 \times 100$ periodic torus with identical uniformly regenerating food items, randomized food tie-breaking, randomized birth-slot placement, and exact energy accounting), mutating populations support **$2.81\times$** more agents than frozen reduced clones ($N = 217.25$ vs.\ $77.23$; 95\% CI $[2.79, 2.84]$), **$2.57\times$** more than populations frozen at the evolved mean genome ($N = 84.54$), and **$1.48\times$** more than an independently 4-gene-optimized monomorphic genotype ($N = 146.68$; $[1.48, 1.49]$). Population time series confirm stationarity across all baseline treatments ($|\text{drift}| \le 0.32$ agents/$100\text{k}$ steps).

Causal controls isolate the mechanism:
- **Scramble-interference reduction at constant metabolism:** Per-capita burn is invariant across baseline diversity treatments (`1.498–1.500` energy/step), while standing food falls from `80.72` to `45.77` and contested food bites drop nearly in half (`27.5% → 15.7%`).
- **NFDS chiral dimorphism:** Frozen two-morph populations converge from both 10\% and 90\% initial positive-morph shares to identical per-seed equilibria across 8/8 seeds ($r = 0.9974$, $\max|\Delta| = 0.017$), yet plateau at $N = 145.34$ because clones within each morph still compete locally.
- **Functional vs. genotypic diversity:** Separating discrete genotype ID counts ($G_{\mathrm{surv}}$, which trivially saturate at $\approx N$ under continuous mutation) from Leinster–Cobbold policy-space functional richness ($^1D^Z$ at $\ell = 0.10$) shows carrying capacity climbs monotonically with functional richness at nearly constant turning-bias variance ($\mathrm{Var}(b) \approx 22\text{--}29$).
- **Finite-horizon diversity erosion & zero-mutation developmental pool:** Over a $4\times$ longer horizon ($3.2\text{M}$ steps), heritable $K=64$ pools rapidly prune ($64 \to 9.75$ at $100\text{k} \to 7.38$ at $800\text{k}$) and slowly erode to $6.75 \pm 0.71$ genotypes ($^1D^Z = 4.72$, $N = 203.1$). Zero-mutation developmental sampling from the fair-evolved 256-genome pool ($^1D^Z = 12.07$) reaches $N = 218.14 \pm 0.50$, confirming that ongoing mutation is unnecessary once suitable standing diversity is maintained.
- **Temporally correlated Ornstein–Uhlenbeck noise & physical timescale peak:** Uncorrelated i.i.d.\ per-step noise peaks among tested levels at $\sigma_{\mathrm{step}} = 10.0$ ($N = 207.70$, strictly below deterministic diversity) before falling to the exact $\sigma_{\mathrm{step}} \to \infty$ Rademacher bang-bang limit ($177.56$) and separate uniform blind random-walk control ($177.94$). By contrast, stationary AR(1)/OU correlated turning noise traces a tightly bracketed 10-point inverted-U in correlation timescale $\tau_c$, peaking strictly at the odor-crossing timescale $\tau_c = 5 \approx \sigma_{\mathrm{smell}}/v$ ($N = 227.91 \pm 0.14$, exceeding both $\tau_c = 3$ at $226.79$ and $\tau_c = 10$ at $227.57$ with zero CI overlap, and exceeding deterministic diversity by $+9.8\text{--}10.7$ agents) before declining toward $210.38$ as $\tau_c \to \infty$. Thus, **temporally coherent behavioral de-synchronization** is the fundamental scramble-reduction mechanism, and standing phenotypic multiplicity recovers $\approx 95\%$ of that ceiling in deterministic evolutionary controllers.
- **Ecological generality vs. independently 4-gene-optimized monocultures:** Across six fair-V0.2 regimes (baseline, $\sigma_{\mathrm{smell}} \in \{5, 20\}$, $\tau_{\mathrm{regrow}} \in \{3, 15\}$, and 4-patch food), mutating achieves higher carrying capacity in 6/6 regimes ($1.66\times\text{--}4.74\times$ vs. clones; $1.44\times\text{--}2.26\times$ vs. independently optimized monocultures in 5/6 regimes, narrowing to $1.03\times$ in $\sigma_{\mathrm{smell}}=5$ where group-optimized monocultures exploit slower metabolic speed while mutating still extracts $1.25\times$ more food). Time-series auditing transparently flags that abundant $\tau_{\mathrm{regrow}} = 3$ mutating runs remain non-stationary at $800\text{k}$ steps ($+26.3$/$100\text{k}$).

## Repository Layout

```text
├── src/foraging_v02/              # Core JAX V0.2 embodied foraging simulator & exact energy accounting
├── scripts/
│   ├── run_revision_experiments.py # Primary fair-V0.2 suite (core/NFDS, dose, richness+3.2M, i.i.d.+limits, OU, 4-gene opt)
│   ├── run_experiments.py          # Legacy V0.2 runner (standard V0.2 replication & generality)
│   └── generate_figures.py         # Regenerates all 7 publication figures on CPU in ~3 s from data/*.json
├── data/
│   ├── fair_core_and_nfds.json     # Standardized fair-V0.2 core, NFDS 10%/90%, dev dimorphism + time series
│   ├── fair_dose_sweep.json        # Fair-V0.2 mutation dose sweep (genotypic vs functional diversity)
│   ├── fair_richness_and_horizon.json # Fair K=4..64, dev pool, and 3.2M-step K=64 erosion trajectory
│   ├── fair_iid_noise_and_limits.json # Fair i.i.d. noise (0.5..25.0), Rademacher limit & uniform walk
│   ├── fair_correlated_noise.json  # OU correlated motor noise grid (tau_c in {5..500, inf} x sigma)
│   ├── fair_ou_bracket.json        # Fine sub-encounter OU peak bracket (tau_c in {1, 2, 3, 10})
│   ├── fair_monomorphic_opt.json   # Independent 4-gene monomorphic optimization + held-out 800k verification
│   ├── generality.json             # 5 additional fair-V0.2 ecological regimes
│   └── *.json                      # Legacy standard-V0.2 comparison summaries
├── paper/
│   ├── manuscript.tex              # LaTeX manuscript source
│   ├── manuscript.pdf              # Compiled publication PDF
│   └── figures/                    # All 7 regenerated PDF + PNG publication figures
└── tests/
    ├── test_revision.py            # CPU-only unit tests for revision runner, OU math, functional diversity & contracts
    └── test_controls.py            # CPU-only unit tests for legacy controls
```

## Quick Reproduction

### 1. Run all unit tests (CPU-only, < 1 s)
```bash
python3 -m unittest discover -s tests -v
```

### 2. Regenerate all 7 publication figures (CPU-only, ~3 s)
```bash
pip install numpy matplotlib
python3 scripts/generate_figures.py
```

### 3. Recompile the manuscript PDF
```bash
cd paper && tectonic manuscript.tex
```

### 4. Re-run GPU experiments from scratch (requires JAX with GPU)
```bash
for mode in fair-core-and-nfds fair-dose-sweep fair-richness-and-horizon \
            fair-iid-noise-and-limits fair-correlated-noise fair-ou-bracket \
            fair-monomorphic-opt; do
  python3 scripts/run_revision_experiments.py --mode "$mode" --output-dir outputs/
done
```

## License

MIT License (see `LICENSE`).
