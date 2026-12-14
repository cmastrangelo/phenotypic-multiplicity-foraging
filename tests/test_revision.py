"""Unit tests for ops/compute/paper1_v02_revision.py (CPU-only, no JAX/GPU required)."""
import ast
import json
import math
import py_compile
import tempfile
import unittest
from pathlib import Path

import numpy as np

import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from scripts import run_revision_experiments as R


class Paper1V02RevisionTest(unittest.TestCase):
    def test_ast_and_py_compile(self):
        src_path = Path(R.__file__)
        ast.parse(src_path.read_text(encoding="utf-8"))
        py_compile.compile(str(src_path), doraise=True)

    def test_env_and_config_field_contracts(self):
        """Ensure every WindowResult, StateV02._replace, and ConfigV02 replace kwarg matches foraging_v02."""
        from foraging_v02.config import ConfigV02

        repo = Path(R.__file__).resolve().parents[1]
        env_tree = ast.parse((repo / "src" / "foraging_v02" / "env.py").read_text(encoding="utf-8"))
        env_fields = {}
        for node in ast.walk(env_tree):
            if isinstance(node, ast.ClassDef) and node.name in ("StateV02", "WindowResult"):
                env_fields[node.name] = {
                    stmt.target.id
                    for stmt in node.body
                    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
                }
        cfg_fields = set(ConfigV02.__dataclass_fields__.keys())
        rev_tree = ast.parse(Path(R.__file__).read_text(encoding="utf-8"))

        win_calls = 0
        for node in ast.walk(rev_tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "WindowResult":
                    win_calls += 1
                    kws = {k.arg for k in node.keywords}
                    self.assertEqual(kws, env_fields["WindowResult"])
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "_replace":
                    kws = {k.arg for k in node.keywords}
                    self.assertTrue(kws.issubset(env_fields["StateV02"]), msg=f"Bad StateV02._replace: {kws - env_fields['StateV02']}")
                elif isinstance(node.func, ast.Name) and node.func.id == "replace":
                    kws = {k.arg for k in node.keywords}
                    self.assertTrue(kws.issubset(cfg_fields), msg=f"Bad ConfigV02 replace: {kws - cfg_fields}")
        self.assertGreaterEqual(win_calls, 1)

    def test_all_modes_are_fair_mechanics(self):
        for mode in (
            "fair-core-and-nfds",
            "fair-dose-sweep",
            "fair-richness-and-horizon",
            "fair-iid-noise-and-limits",
            "fair-correlated-noise",
        ):
            specs = R.condition_specs(mode)
            self.assertGreater(len(specs), 0, msg=mode)
            for s in specs:
                self.assertTrue(s["fair_eat"], msg=f"{mode}/{s['name']}")
                self.assertTrue(s["fair_births"], msg=f"{mode}/{s['name']}")

        core = R.condition_specs("fair-core-and-nfds")
        self.assertEqual(core[0]["name"], "mutating")  # must run first so downstream morphs use fresh fair snapshot
        self.assertEqual(len(core), 9)

        rich = R.condition_specs("fair-richness-and-horizon")
        self.assertEqual(
            [s["name"] for s in rich],
            [
                "frozen_k4_heritable",
                "frozen_k8_heritable",
                "frozen_k16_heritable",
                "frozen_k64_heritable",
                "frozen_dev_pool",
                "frozen_k64_heritable_3p2m",
            ],
        )
        self.assertEqual(rich[-1]["total_steps"], 3_200_000)

        iid = R.condition_specs("fair-iid-noise-and-limits")
        names_iid = [s["name"] for s in iid]
        self.assertIn("rademacher_bang_bang", names_iid)
        self.assertIn("uniform_blind_walk", names_iid)
        self.assertIn("frozen_step_noise_7p5", names_iid)
        self.assertIn("frozen_step_noise_12p5", names_iid)
        # Ensure Rademacher and uniform controls are strictly distinct flags
        rad = next(s for s in iid if s["name"] == "rademacher_bang_bang")
        uni = next(s for s in iid if s["name"] == "uniform_blind_walk")
        self.assertTrue(rad["rademacher_turn"] and not rad["uniform_turn"])
        self.assertTrue(uni["uniform_turn"] and not uni["rademacher_turn"])

        corr = R.condition_specs("fair-correlated-noise")
        self.assertEqual(len(corr), 13)
        inf_spec = next(s for s in corr if s["name"] == "ou_tau_inf_sigma_4p5")
        self.assertTrue(math.isinf(inf_spec["ou_tau"]))
        self.assertAlmostEqual(inf_spec["ou_sigma"], 4.5)

    def test_ou_params_stationary_variance_and_autocorrelation(self):
        rho_inf, innov_inf = R.ou_params(float("inf"), 4.5)
        self.assertEqual(rho_inf, 1.0)
        self.assertEqual(innov_inf, 0.0)

        tau, sigma = 25.0, 4.5
        rho, innov_sd = R.ou_params(tau, sigma)
        self.assertAlmostEqual(rho, math.exp(-1.0 / tau), places=7)
        self.assertAlmostEqual(rho * rho * sigma * sigma + innov_sd * innov_sd, sigma * sigma, places=6)

        # Empirical simulation check
        rng = np.random.default_rng(42)
        n_steps = 40_000
        x = np.empty(n_steps, dtype=np.float64)
        x[0] = rng.normal(0.0, sigma)
        eps = rng.normal(0.0, innov_sd, size=n_steps)
        for t in range(1, n_steps):
            x[t] = rho * x[t - 1] + eps[t]
        self.assertAlmostEqual(float(np.std(x)), sigma, delta=0.3)
        lag1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
        self.assertAlmostEqual(lag1, rho, delta=0.02)

    def test_functional_vs_genotypic_diversity_separation(self):
        # 1. Identical clones -> both genotypic and functional richness == 1.0
        clones = np.tile(np.array([4.87, -4.87, 0.0, 6.96, 0.0], dtype=np.float32), (100, 1))
        d_clone = R.compute_diversity_metrics(clones)
        self.assertEqual(d_clone["g_surv_final"], 1)
        self.assertAlmostEqual(d_clone["g_eff_shannon_final"], 1.0, places=5)
        self.assertAlmostEqual(d_clone["func_eff_richness_l010"], 1.0, places=5)
        self.assertAlmostEqual(d_clone["func_dispersion"], 0.0, places=6)

        # 2. 200 near-duplicate mutating clones -> genotypic IDs explode to 200, functional stays ~1.0!
        rng = np.random.default_rng(7)
        near_dup = np.tile(np.array([4.87, -4.87, -2.4, 6.96, 0.0], dtype=np.float32), (200, 1))
        near_dup[:, :4] += rng.normal(0.0, 1e-3, size=(200, 4)).astype(np.float32)
        d_dup = R.compute_diversity_metrics(near_dup)
        self.assertEqual(d_dup["g_surv_final"], 200)
        self.assertAlmostEqual(d_dup["g_eff_shannon_final"], 200.0, delta=0.5)
        self.assertLess(d_dup["func_eff_richness_l010"], 1.05)

        # 3. Two opposite chiral morphs (50/50) -> both ~2.0
        neg = np.array([4.87, -4.87, -2.4, 6.96, 0.0], dtype=np.float32)
        pos = np.array([4.87, -4.87, +2.4, 6.96, 0.0], dtype=np.float32)
        two = np.vstack([np.tile(neg, (50, 1)), np.tile(pos, (50, 1))])
        d_two = R.compute_diversity_metrics(two)
        self.assertEqual(d_two["g_surv_final"], 2)
        self.assertAlmostEqual(d_two["g_eff_shannon_final"], 2.0, places=5)
        self.assertAlmostEqual(d_two["func_eff_richness_l010"], 2.0, delta=0.05)
        self.assertGreater(d_two["func_mean_pairwise_dist"], 0.4)

        # 4. Continuous spectrum of biases -> functional richness > 2-morph and strictly < N
        cont = np.tile(np.array([4.87, -4.87, 0.0, 6.96, 0.0], dtype=np.float32), (100, 1))
        cont[:, 2] = np.linspace(-5.0, 5.0, 100, dtype=np.float32)
        d_cont = R.compute_diversity_metrics(cont)
        self.assertEqual(d_cont["g_surv_final"], 100)
        self.assertGreater(d_cont["func_eff_richness_l010"], d_two["func_eff_richness_l010"] + 1.0)
        self.assertLess(d_cont["func_eff_richness_l010"], 30.0)

    def test_stationarity_and_timeseries(self):
        # Exact linear ramp: N(t) = 100 + 5 * (t / 100k)
        rows = [
            {
                "step_end": (i + 1) * 500,
                "population_mean": 100.0 + 5.0 * ((i + 1) * 500 / 100_000.0),
                "standing_food_mean": 50.0,
                "burn_per_agent": 1.498,
                "food_contested_frac": 0.16,
                "agent_dispersion_mean": 38.0,
            }
            for i in range(1600)
        ]
        st = R.stationarity_stats(rows, tail_windows=200)
        self.assertAlmostEqual(st["n_tail_drift_per_100k"], 5.0, places=5)
        ts = R.downsample_timeseries(rows, target_points=80)
        self.assertEqual(len(ts["step"]), 80)
        agg = R.aggregate_timeseries([ts, ts])
        self.assertEqual(len(agg["n_mean"]), 80)
        self.assertAlmostEqual(agg["n_sd"][-1], 0.0, places=6)

    def test_fair_snapshot_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Fallback first
            _, _, _, src0 = R.load_fair_morphs_and_mean(root, 1101)
            self.assertEqual(src0, "fallback_symmetric_pm2p4")

            # Fair-mechanics snapshot overrides standard
            s_std = root / "v02" / "seed_1101" / "mutating" / "snapshots" / "step_0800000.npz"
            s_std.parent.mkdir(parents=True)
            np.savez_compressed(s_std, genomes=np.array([[4.0, -4.0, -2.0, 6.0, 0.0], [4.0, -4.0, 2.0, 6.0, 0.0]], dtype=np.float32), alive=np.array([True, True]))

            s_fm = root / "v02_controls" / "fair-mechanics" / "seed_1101" / "mutating" / "snapshots" / "step_0800000.npz"
            s_fm.parent.mkdir(parents=True)
            np.savez_compressed(s_fm, genomes=np.array([[5.0, -5.0, -3.0, 7.0, 0.0], [5.0, -5.0, 3.0, 7.0, 0.0]], dtype=np.float32), alive=np.array([True, True]))

            neg, pos, _, src1 = R.load_fair_morphs_and_mean(root, 1101)
            self.assertEqual(src1, str(s_fm))
            self.assertAlmostEqual(float(neg[2]), -3.0, places=5)
            self.assertAlmostEqual(float(pos[2]), +3.0, places=5)

    def test_monomorphic_optimizer_helpers_and_json_sanitize(self):
        cands = R.generate_lhs_candidates(64, seed=3101)
        self.assertEqual(cands.shape, (64, 4))
        self.assertTrue(np.all(cands >= R.MONO_BOUNDS_LOW[None, :] - 1e-5))
        self.assertTrue(np.all(cands <= R.MONO_BOUNDS_HIGH[None, :] + 1e-5))
        self.assertAlmostEqual(float(cands[0, 0]), 4.87, places=4)

        rng = np.random.default_rng(123)
        off = R.sample_es_offspring(cands[:6].astype(np.float64), 16, rng)
        self.assertEqual(off.shape, (16, 4))
        self.assertTrue(np.all(off >= R.MONO_BOUNDS_LOW[None, :] - 1e-5))
        self.assertTrue(np.all(off <= R.MONO_BOUNDS_HIGH[None, :] + 1e-5))

        dirty = {"a": float("nan"), "b": [float("inf"), np.float32(1.5), np.int64(3)]}
        clean = R.sanitize_json(dirty)
        encoded = json.dumps(clean, allow_nan=False)
        self.assertEqual(json.loads(encoded), {"a": None, "b": [None, 1.5, 3]})


    def test_revision_data_files_present(self):
        data_dir = Path(R.__file__).resolve().parents[1] / "data"
        expected = [
            "fair_core_and_nfds.json",
            "fair_dose_sweep.json",
            "fair_richness_and_horizon.json",
            "fair_iid_noise_and_limits.json",
            "fair_correlated_noise.json",
            "fair_ou_bracket.json",
            "fair_monomorphic_opt.json",
        ]
        for fn in expected:
            self.assertTrue((data_dir / fn).is_file(), f"Missing revision dataset: {fn}")


if __name__ == "__main__":
    unittest.main()
