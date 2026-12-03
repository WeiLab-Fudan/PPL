import math
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
import warnings

import torch

from msampler.trainers.rwtb import (
    RWTBLoss,
    importance_weight_diagnostics,
    unclipped_gradient_norm,
)


class TestImportanceWeightDiagnostics(unittest.TestCase):
    def test_equal_weights_have_full_ess_and_one_percent_mass(self):
        diagnostics = importance_weight_diagnostics(torch.zeros(200))

        self.assertAlmostEqual(diagnostics['raw_ess_frac'], 1.0, places=12)
        self.assertAlmostEqual(diagnostics['train_ess_frac'], 1.0, places=12)
        self.assertAlmostEqual(diagnostics['raw_top1_weight_mass'], 0.01, places=12)
        self.assertAlmostEqual(
            diagnostics['raw_max_normalized_weight'],
            1.0 / 200.0,
            places=12,
        )
        self.assertAlmostEqual(diagnostics['raw_logw_std'], 0.0, places=12)
        self.assertAlmostEqual(diagnostics['raw_empirical_d2'], 0.0, places=12)

    def test_extreme_finite_weights_are_stable(self):
        log_weights = torch.tensor([10_000.0, 0.0, -10_000.0, -20_000.0])
        diagnostics = importance_weight_diagnostics(log_weights)

        self.assertAlmostEqual(diagnostics['raw_ess_frac'], 0.25, places=12)
        self.assertAlmostEqual(diagnostics['raw_top1_weight_mass'], 1.0, places=12)
        self.assertAlmostEqual(
            diagnostics['raw_max_normalized_weight'],
            1.0,
            places=12,
        )
        self.assertTrue(math.isfinite(diagnostics['raw_empirical_d2']))
        self.assertAlmostEqual(
            diagnostics['raw_empirical_d2'],
            math.log(4.0),
            places=12,
        )

    def test_clipping_changes_training_but_not_raw_diagnostics(self):
        log_weights = torch.tensor([0.0, -100.0, -100.0, -100.0])
        unclipped = importance_weight_diagnostics(log_weights)
        clipped = importance_weight_diagnostics(log_weights, logw_clip=1.0)

        self.assertAlmostEqual(
            clipped['raw_ess_frac'],
            unclipped['raw_ess_frac'],
            places=12,
        )
        self.assertGreater(clipped['train_ess_frac'], clipped['raw_ess_frac'])
        self.assertEqual(clipped['ess_frac'], clipped['train_ess_frac'])

    def test_nonfinite_batch_is_not_filtered(self):
        log_weights = torch.tensor([0.0, float('nan'), -1.0])
        diagnostics = importance_weight_diagnostics(log_weights, logw_clip=2.0)

        self.assertEqual(diagnostics['raw_ess_frac'], 0.0)
        self.assertEqual(diagnostics['train_ess_frac'], 0.0)
        self.assertEqual(diagnostics['raw_nonfinite_count'], 1.0)

        loss_module = RWTBLoss(logw_clip=2.0)
        result = loss_module(
            logp_phi_x=torch.zeros(3, requires_grad=True),
            E_target_x=torch.zeros(3),
            log_omega=log_weights,
        )
        self.assertEqual(result['nonfinite_batch'], 1.0)
        self.assertEqual(result['raw_ess_frac'], 0.0)
        self.assertFalse(torch.isfinite(result['loss']))


class TestGradientDiagnostics(unittest.TestCase):
    def test_unclipped_norm_matches_manual_gradient(self):
        parameter = torch.nn.Parameter(torch.tensor([3.0, 4.0]))
        parameter.square().sum().backward()

        norm = unclipped_gradient_norm([parameter])

        self.assertAlmostEqual(norm.item(), 10.0, places=12)
        self.assertTrue(torch.equal(parameter.grad, torch.tensor([6.0, 8.0])))

    def test_nonfinite_gradient_is_reported(self):
        parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
        parameter.grad = torch.tensor([float('inf'), 1.0])

        norm = unclipped_gradient_norm([parameter])

        self.assertFalse(torch.isfinite(norm))


class TestReferenceBufferCoordination(unittest.TestCase):
    def test_distributed_worker_waits_on_control_group_then_loads_buffer(self):
        from msampler.trainers.rwtb import RWTBTrainer

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'reference_rwtb_buffer.pt'
            payload = {
                'z': torch.zeros(2, 1),
                'x': torch.ones(2, 1),
                'E': torch.zeros(2),
                'logdet_ref': torch.zeros(2),
                'log_omega': torch.zeros(2),
                'meta': {'protocol': 'test'},
            }
            torch.save(payload, path)

            trainer = object.__new__(RWTBTrainer)
            trainer.config = SimpleNamespace(
                data=SimpleNamespace(buffer_dir=Path(temporary)),
                rwtb=SimpleNamespace(
                    use_reference_buffer=True,
                    reference_buffer_path=path,
                    reference_buffer_size=2,
                ),
            )
            trainer.buffer_meta = {'protocol': 'test'}
            # Deliberately omit wait_for_everyone: this test fails if the old
            # NCCL-barrier path is reintroduced.
            trainer.accelerator = SimpleNamespace(
                is_main_process=False,
                num_processes=2,
            )

            def synchronized_step(accelerator, operation, *, context):
                self.assertIs(accelerator, trainer.accelerator)
                self.assertEqual(
                    context,
                    'RWTB reference-buffer materialization',
                )
                return None

            with patch(
                'msampler.trainers.rwtb.run_main_process_step',
                side_effect=synchronized_step,
            ) as synchronized:
                loaded = trainer.load_reference_buffer()

            synchronized.assert_called_once()
            self.assertTrue(torch.equal(loaded['x'], payload['x']))


class TestTrainerNonfiniteHandling(unittest.TestCase):
    @staticmethod
    def _minimal_trainer(log_weights: torch.Tensor):
        # Construct a deliberately small CPU-only trainer shell.  The unit
        # exercises RWTBTrainer.train itself without invoking an ODE solver or
        # creating a run directory.
        from msampler.trainers.rwtb import RWTBTrainer

        trainer = object.__new__(RWTBTrainer)
        trainer.model = torch.nn.Linear(1, 1, bias=False)
        trainer.rwtb_loss = RWTBLoss()
        trainer.optimizer = torch.optim.SGD(
            [
                {'params': trainer.model.parameters(), 'lr': 0.1},
                {'params': [trainer.rwtb_loss.logZ], 'lr': 0.1},
            ]
        )
        trainer.scheduler = torch.optim.lr_scheduler.StepLR(
            trainer.optimizer,
            step_size=1,
        )
        trainer.config = SimpleNamespace(
            rwtb=SimpleNamespace(
                n_epochs=1,
                eval_every=2,
                batch_size=len(log_weights),
                save_every=None,
                init_logZ_from_reference=False,
                tail_weight=0.0,
                tail_residual_weight=0.0,
                tail_residual_start_epoch=0,
                min_ess_frac_warn=0.01,
            )
        )
        trainer.accelerator = None
        trainer.reference_buffer = None
        trainer.buffer_meta = {}
        trainer.history = []
        trainer.logger = None
        trainer.epoch = 0
        trainer.best_metric = float('inf')

        reference_batch = {
            'x': torch.ones(len(log_weights), 1),
            'E': torch.zeros(len(log_weights)),
            'log_omega': log_weights,
        }
        trainer.load_reference_buffer = lambda: None
        trainer.sample_reference_batch = lambda _batch_size: reference_batch
        trainer.cnf_log_prob = lambda x: trainer.model(x).reshape(-1)
        trainer.save_checkpoint = lambda *_args, **_kwargs: None
        trainer.finish = lambda *_args, **_kwargs: None
        return trainer

    def test_finite_batch_records_unclipped_norm_and_steps(self):
        trainer = self._minimal_trainer(torch.zeros(4))

        trainer.train(n_epochs=1, eval_every=2)

        record = trainer.history[0]
        self.assertTrue(math.isfinite(record['unclipped_grad_norm']))
        self.assertGreater(record['unclipped_grad_norm'], 0.0)
        self.assertEqual(record['nonfinite_batch'], 0.0)
        self.assertEqual(record['optimizer_step'], 1.0)

    def test_nonfinite_batch_is_recorded_with_zero_ess_and_no_step(self):
        trainer = self._minimal_trainer(
            torch.tensor([0.0, float('nan'), -1.0, -2.0])
        )
        before = trainer.model.weight.detach().clone()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            trainer.train(n_epochs=1, eval_every=2)

        record = trainer.history[0]
        self.assertEqual(record['raw_ess_frac'], 0.0)
        self.assertEqual(record['train_ess_frac'], 0.0)
        self.assertEqual(record['nonfinite_batch'], 1.0)
        self.assertEqual(record['optimizer_step'], 0.0)
        self.assertTrue(torch.equal(trainer.model.weight.detach(), before))
        self.assertTrue(any(item.category is RuntimeWarning for item in caught))


if __name__ == '__main__':
    unittest.main()
