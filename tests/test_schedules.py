import contextlib
import io
import json
import math
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main
import metrics


def make_environment(output_directory: Path) -> main.EnvironmentSettings:
    return main.EnvironmentSettings(
        dataset="cifar10",
        data_directory=output_directory / "data",
        output_directory=output_directory,
        data_fraction=1.0,
        number_of_workers=0,
        batch_size=4,
        seed=0,
    )


def make_hyperparameters(**overrides) -> main.TrainingHyperparameters:
    defaults = {
        "schedule": "pps",
        "epochs": 10,
        "initial_temperature": 0.5,
        "pps_alpha": 1.0,
        "cosine_temperature_minimum": 0.1,
        "cosine_temperature_maximum": 0.5,
        "cosine_period": 200.0,
        "steps_per_epoch": None,
        "evaluation_every": 10,
        "evaluation_samples": 16,
        "probe_samples": 0,
    }
    defaults.update(overrides)
    return main.TrainingHyperparameters(**defaults)


class TestPPSAndUtilities(unittest.TestCase):
    def test_pps_formula_scales_temperature_by_alpha_squared(self):
        torch.manual_seed(0)
        first = torch.randn(8, 16)
        second = torch.randn(8, 16)

        for alpha in (0.5, 1.0, 2.0):
            result = main.calculate_formula_metrics(
                first,
                second,
                applied_sigma=0.5,
                pps_alpha=alpha,
            )
            self.assertAlmostEqual(
                result["formula/d_eff_squared"],
                result["formula/p"],
                places=5,
            )
            self.assertAlmostEqual(
                result["formula/pps/temperature"],
                (alpha ** 2) * result["formula/d_eff_squared"],
                places=5,
            )

    def test_pps_temperature_lower_clamp(self):
        scheduler = main.BandwidthScheduler(make_hyperparameters(schedule="pps"))

        for collapsed in (0.0, 1e-12, 1e-8):
            scheduler.update_after_batch({"formula/pps/temperature": collapsed})
            self.assertAlmostEqual(
                scheduler.current_temperature(),
                main.PPS_TEMPERATURE_MINIMUM,
                places=10,
            )
            self.assertAlmostEqual(
                scheduler.sigma,
                math.sqrt(main.PPS_TEMPERATURE_MINIMUM),
                places=10,
            )

        scheduler.update_after_batch({"formula/pps/temperature": 0.25})
        self.assertAlmostEqual(scheduler.current_temperature(), 0.25, places=10)
        self.assertAlmostEqual(scheduler.sigma, 0.5, places=10)

    def test_print_sweep_emits_valid_cli_flags(self):
        for sweep_name in main.SWEEPS:
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                main.print_sweep(sweep_name)

            lines = [line for line in buffer.getvalue().splitlines() if line]
            self.assertEqual(len(lines), len(main.SWEEPS[sweep_name]))

            for line, configuration in zip(lines, main.SWEEPS[sweep_name]):
                tokens = shlex.split(line)
                self.assertEqual(tokens[:2], ["python3", "main.py"])
                for token in tokens[2:]:
                    self.assertNotIn("=", token)
                with mock.patch.object(sys, "argv", ["main.py", *tokens[2:]]):
                    parsed = main.parse_arguments()
                for key, value in configuration.items():
                    self.assertEqual(getattr(parsed, key), value)

    def test_run_is_complete_requires_final_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            env = make_environment(run_dir)
            hparams = make_hyperparameters(epochs=10)

            self.assertFalse(main.run_is_complete(run_dir, env, hparams))

            metrics_path = run_dir / "metrics.jsonl"
            # Crash at step 0 of the final epoch after an earlier evaluation.
            records = [
                {"training/epoch": 5, "quality/knn_accuracy": 40.0},
                {"training/epoch": 10, "training/loss": 1.23},
            ]
            metrics_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )
            self.assertFalse(main.run_is_complete(run_dir, env, hparams))

            # Completed evaluation on the final epoch marks the run complete.
            records.append({"training/epoch": 10, "quality/knn_accuracy": 55.0})
            metrics_path.write_text(
                "\n".join(json.dumps(r) for r in records) + "\n",
                encoding="utf-8",
            )
            self.assertTrue(main.run_is_complete(run_dir, env, hparams))

    def test_frequency_splits_handles_unseen_query_classes(self):
        train_labels = torch.cat([
            torch.zeros(120, dtype=torch.long),
            torch.ones(50, dtype=torch.long),
            torch.full((10,), 2, dtype=torch.long),
        ])
        query_labels = torch.tensor([0, 1, 2, 99], dtype=torch.long)

        masks = metrics.frequency_splits(train_labels, query_labels)
        self.assertEqual(masks["many"].tolist(), [True, False, False, False])
        self.assertEqual(masks["medium"].tolist(), [False, True, False, False])
        self.assertEqual(masks["few"].tolist(), [False, False, True, True])

        masks_with_count = metrics.frequency_splits(train_labels, query_labels, class_count=100)
        self.assertEqual(masks_with_count["few"].tolist(), [False, False, True, True])

    def test_effective_rank_skipped_on_non_logged_steps(self):
        class TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(4, 4)

            def forward(self, x):
                z = self.linear(x)
                return z, z

        model = TinyModel()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        hparams = make_hyperparameters(schedule="static", initial_temperature=0.2)
        runtime = SimpleNamespace(
            device=torch.device("cpu"),
            hyperparameters=hparams,
            bandwidth_scheduler=main.BandwidthScheduler(hparams),
            tools=SimpleNamespace(
                model=model,
                optimizer=optimizer,
                individualized_temperature_loss=None,
            ),
            global_step=1,
        )
        batch = (torch.randn(4, 4), torch.randn(4, 4), torch.zeros(4, dtype=torch.long), torch.arange(4))

        with mock.patch.object(metrics, "effective_rank", return_value=2.0) as spy:
            non_logged = main.train_step(runtime, batch, epoch=0)
            self.assertNotIn("effective_rank", non_logged)
            self.assertEqual(spy.call_count, 0)

            runtime.global_step = 0
            logged = main.train_step(runtime, batch, epoch=0)
            self.assertEqual(logged["effective_rank"], 2.0)
            self.assertEqual(spy.call_count, 1)

    def test_datasets_not_imported_at_module_load(self):
        repo_root = Path(__file__).resolve().parent.parent
        code = (
            "import sys; "
            "sys.modules['datasets'] = None; "
            "import main; "
            "assert main.SCHEDULES"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)


if __name__ == "__main__":
    unittest.main()
