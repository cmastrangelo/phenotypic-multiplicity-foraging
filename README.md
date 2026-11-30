# Standing Phenotypic Multiplicity Raises Carrying Capacity

Companion code, verified summary data, figure generators, and manuscript for:

> **Standing Phenotypic Multiplicity Raises Carrying Capacity Through Scramble-Interference Reduction in an Embodied Foraging Ecology**  
> Carlos Mastrangelo (2026)

## Overview

In a minimal homogeneous-resource embodied foraging ecology (a 2D periodic torus with identical uniformly regenerating food items and exact energy accounting), mutating populations support **$2.65\times\text{--}2.81\times$** more agents than frozen clones and **$1.89\times\text{--}1.99\times$** more than the best single monomorphic genotype—with invariant per-capita metabolic burn ($1.495\text{--}1.499$ energy/step).

Causal controls decompose the mechanism:
- **Fair mechanics:** Removing slot-order food tie-breaking and birth-slot ordering *strengthens* the gain (`2.81×` vs. clone, `1.99×` vs. best monomorphic) and cuts contested food bites nearly in half (`27.5% → 15.7%`).
- **NFDS & chiral dimorphism:** Frozen two-morph populations converge from both 10% and 90% initial positive-morph shares to identical per-seed interior equilibria across 8/8 seeds ($r = 0.9960$), yet explain only half the carrying-capacity gain ($N \approx 147$ vs. $217$).
- **Phenotypic richness ($K_{\mathrm{eff}}$) vs. trait variance:** Holding turning-bias variance nearly flat ($\approx 18\text{--}23$), carrying capacity climbs monotonically with surviving effective strategy richness $K_{\mathrm{eff}} = e^H$ up to a heritable drift ceiling of $\approx 7$ coexisting genotypes ($K=64 \to 7.13 \pm 0.35$ survivors, $N = 203.80$).
- **Zero-mutation developmental pool:** Drawing newborns from the evolved genome pool with mutation off ($K_{\mathrm{eff}} = 119.6$) reaches $N = 218.29 \pm 1.33$, fully reproducing mutating populations and proving that standing phenotypic multiplicity—not ongoing mutation per se—drives the entire gain.
- **Smooth individuality vs. motor noise:** Per-step Gaussian turning noise on a frozen clone follows an inverted-U curve peaking at $\sigma_{\mathrm{step}} = 10.0$ ($N = 207.62$) and turning over through $\sigma_{\mathrm{step}} = 25.0$ ($199.74$) to a blind random walk ($177.99$), remaining strictly below smooth continuous diversity ($215.89\text{--}218.29$).
- **Ecological generality:** Transgressive overyielding holds across all 6 tested regimes (short/long sensory range, scarce/abundant regrowth, and 4-patch clustered food).

## Repository Layout

```text
.
├── data/                     # Verified 8-seed / 4-seed summary JSONs behind all tables & figures
├── paper/
│   ├── manuscript.tex
│   ├── manuscript.pdf
│   └── figures/              # Vector PDF + 300 dpi PNG figures
├── scripts/
│   ├── generate_figures.py   # Reproduces all figures from data/ on CPU in ~3 s
│   └── run_experiments.py    # Full JAX simulation runner (replication + all causal controls)
├── src/
│   └── foraging_v02/         # Minimal embodied V0.2 foraging environment (pure JAX)
├── tests/
│   └── test_controls.py      # Unit tests for control protocols and statistical helpers
├── requirements.txt
└── LICENSE
```

## Quickstart

### 1. Reproduce all figures from included summary data (CPU, ~3 seconds)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
python scripts/generate_figures.py
```

### 2. Run unit tests

```bash
python -m unittest -v tests/test_controls.py
```

### 3. Re-run full JAX simulations from scratch (GPU recommended; RTX 3080 ≈ 1–2 min/run)

```bash
pip install -r requirements.txt

# Core V0.2 replication (part1) and mutation dose sweep (part3)
python scripts/run_experiments.py --mode core-replication --output-dir outputs/
python scripts/run_experiments.py --mode dose-sweep --output-dir outputs/

# Causal controls (fair mechanics, NFDS + noise, richness + dev pool, noise tail, 5-regime generality)
python scripts/run_experiments.py --mode fair-mechanics --output-dir outputs/
python scripts/run_experiments.py --mode noise-and-nfds --output-dir outputs/
python scripts/run_experiments.py --mode richness-and-noise-ceiling --output-dir outputs/
python scripts/run_experiments.py --mode noise-tail-and-diag --output-dir outputs/
python scripts/run_experiments.py --mode generality --seeds 1101 1102 1103 1104 --output-dir outputs/
```

*(Note: `--mode noise-and-nfds` and `--mode richness-and-noise-ceiling` load per-seed evolved morphs/pools from `core-replication` snapshots if present, or fall back to symmetric analytical defaults.)*

### 4. Compile the LaTeX manuscript

```bash
cd paper
tectonic manuscript.tex
# or: pdflatex manuscript.tex && pdflatex manuscript.tex
```

## Citation

```bibtex
@article{mastrangelo2026multiplicity,
  title   = {Standing Phenotypic Multiplicity Raises Carrying Capacity Through Scramble-Interference Reduction in an Embodied Foraging Ecology},
  author  = {Mastrangelo, Carlos},
  year    = {2026},
  note    = {Code and data available at \url{https://github.com/cmastrangelo/phenotypic-multiplicity-foraging}}
}
```

## License

MIT License — see [LICENSE](LICENSE).
