"""Unit tests for scripts/run_experiments.py (CPU-only, no JAX/GPU required)."""
import ast
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts import run_experiments as R


class ExperimentControlsTest(unittest.TestCase):
    def test_evenly_spaced_pos_slots_balanced_and_exact(self):
        for frac, expected in [(0.0, 0), (0.10, 6), (0.50, 32), (0.90, 58), (1.0, 64)]:
            slots = R.evenly_spaced_pos_slots(64, frac)
            self.assertEqual(len(slots), expected)
            if 0 < expected < 64:
                self.assertAlmostEqual(sum(slots) / len(slots), 31.5, delta=1.5)

    def test_assign_morph_genomes_np(self):
        genomes = np.zeros((16, 5), dtype=np.float32)
        alive = np.array([i < 10 for i in range(16)], dtype=bool)
        neg = np.array([4.8, -4.8, -2.5, 7.0, 1.2], dtype=np.float32)
        pos = np.array([4.8, -4.8, +2.5, 7.0, 3.4], dtype=np.float32)
        out = R.assign_morph_genomes_np(genomes, alive, neg, pos, 0.20)
        self.assertEqual(int(np.sum(out[:10, 2] > 0)), 2)
        self.assertEqual(int(np.sum(out[:10, 2] < 0)), 8)
        self.assertTrue(np.all(out[:, 4] == 0.0))
        self.assertTrue(np.all(out[10:] == 0.0))

    def test_all_condition_specs(self):
        core = R.condition_specs("core-replication")
        self.assertEqual(
            [s["name"] for s in core],
            ["mutating", "frozen_reduced", "best_monomorphic_bias_m2p4", "frozen_evolved_mean"],
        )
        dose = R.condition_specs("dose-sweep")
        self.assertEqual([s["sigma_mut"] for s in dose], [0.0, 0.02, 0.05, 0.1, 0.2])

        fm = R.condition_specs("fair-mechanics")
        self.assertEqual([s["name"] for s in fm], ["mutating", "frozen_reduced", "best_monomorphic_bias_m2p4", "two_morph_frozen"])
        self.assertTrue(all(s["fair_eat"] and s["fair_births"] for s in fm))

        nn = R.condition_specs("noise-and-nfds")
        self.assertEqual(
            [s["name"] for s in nn],
            ["frozen_step_noise_0p5", "frozen_step_noise_2p5", "frozen_dev_dimorphism", "nfds_init_10pct_pos", "nfds_init_90pct_pos"],
        )
        self.assertTrue(all(not s["fair_eat"] and not s["fair_births"] for s in nn))

    def test_load_v02_morphs_snapshot_and_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            neg, pos, src = R.load_v02_morphs(root, 1101)
            self.assertEqual(src, "fallback_symmetric_pm2p4")
            self.assertAlmostEqual(float(neg[2]), -2.4, places=5)
            self.assertAlmostEqual(float(pos[2]), +2.4, places=5)

            snap = root / "v02" / "seed_1101" / "mutating" / "snapshots" / "step_0800000.npz"
            snap.parent.mkdir(parents=True)
            g = np.array([[4.5, -4.5, -3.0, 6.8, 0.0], [4.7, -4.7, +3.2, 7.1, 0.0]], dtype=np.float32)
            np.savez_compressed(snap, genomes=g, alive=np.array([True, True]))
            neg2, pos2, src2 = R.load_v02_morphs(root, 1101)
            self.assertEqual(src2, str(snap))
            self.assertAlmostEqual(float(neg2[2]), -3.0, places=5)
            self.assertAlmostEqual(float(pos2[2]), +3.2, places=5)

    def test_summary_and_paired_ratios(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for seed, m, f_r, b_m, tm in [(1101, 215.0, 81.0, 114.0, 146.0), (1102, 217.0, 82.0, 115.0, 148.0)]:
                for cond, n in [("mutating", m), ("frozen_reduced", f_r), ("best_monomorphic_bias_m2p4", b_m), ("two_morph_frozen", tm)]:
                    rows.append({
                        "seed": seed, "condition": cond, "n_tail": n, "standing_food_tail": 50.0,
                        "burn_per_agent_tail": 1.497, "dispersion_tail": 35.0, "contested_food_frac_tail": 0.15,
                        "bias_var_tail": 20.0, "pos_bias_share_final": 0.5, "pos_share_tail": 0.5 if cond == "two_morph_frozen" else None,
                    })
            rep = R.summarize_mode_report("fair-mechanics", rows, [1101, 1102], 800_000, root)
            self.assertGreater(rep["paired_ratios"]["mutating_over_frozen_reduced"]["ratio"], 2.5)
            self.assertGreater(rep["paired_ratios"]["mutating_over_best_monomorphic"]["ratio"], 1.8)

    def test_richness_and_noise_ceiling_helpers(self):
        specs = R.condition_specs("richness-and-noise-ceiling")
        self.assertEqual(
            [s["name"] for s in specs],
            [
                "frozen_step_noise_1p5",
                "frozen_step_noise_5p0",
                "frozen_k4_heritable",
                "frozen_k8_heritable",
                "frozen_k16_heritable",
                "frozen_k64_heritable",
                "frozen_dev_pool",
            ],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool, src = R.load_v02_evolved_pool(root, 1101, pool_size=256)
            self.assertEqual(pool.shape, (256, 5))
            self.assertEqual(src, "fallback_uniform_pm4p5")
            k8 = R.sample_k_genotypes(pool, 8)
            self.assertEqual(k8.shape, (8, 5))
            self.assertTrue(np.all(np.diff(k8[:, 2]) > 0))

            genomes = np.zeros((100, 5), dtype=np.float32)
            alive = np.array([i < 64 for i in range(100)], dtype=bool)
            out = R.assign_k_genotypes_np(genomes, alive, k8)
            stats = R.genotype_diversity_stats(out[alive])
            self.assertEqual(stats["n_distinct_genotypes_final"], 8)
            self.assertAlmostEqual(stats["shannon_eff_genotypes_final"], 8.0, places=4)
            self.assertAlmostEqual(stats["simpson_eff_genotypes_final"], 8.0, places=4)

    def test_noise_tail_and_generality_specs(self):
        nt = R.condition_specs("noise-tail-and-diag")
        self.assertEqual(
            [s["name"] for s in nt],
            [
                "frozen_step_noise_10p0",
                "frozen_step_noise_25p0",
                "blind_random_walk",
                "std_frozen_reduced_diag",
                "std_mutating_diag",
            ],
        )
        self.assertTrue(nt[2]["blind_uniform_turn"])
        self.assertEqual(nt[2]["fixed"][:3], (0.0, 0.0, 0.0))

        gen = R.condition_specs("generality")
        self.assertEqual(len(gen), 15)
        self.assertTrue(all(s["fair_eat"] and s["fair_births"] for s in gen))
        r3 = [s for s in gen if s["regime"] == "regrow3"]
        self.assertTrue(all(s["n_max"] == 768 and s["regrow_delay"] == 3 for s in r3))
        patchy = [s for s in gen if s["regime"] == "patchy"]
        self.assertTrue(all(s["patchy_food"] for s in patchy))

    def test_ast_and_data_files_present(self):
        src = Path(R.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        self.assertIn("build_jax_runner", funcs)
        self.assertIn("run_window_control", funcs)

        data_dir = REPO / "data"
        expected_json = [
            "core_and_dose.json",
            "fair_mechanics.json",
            "noise_and_nfds.json",
            "richness_and_noise_ceiling.json",
            "noise_tail_and_diag.json",
            "generality.json",
        ]
        for fn in expected_json:
            self.assertTrue((data_dir / fn).is_file(), f"Missing summary dataset: {fn}")


if __name__ == "__main__":
    unittest.main()
