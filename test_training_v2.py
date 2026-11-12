"""PyTorch-free schedule tests; runnable in lightweight environments."""
import unittest

from training_v2_schedule import learning_rate_at_step
from training_v2_probe import select_probe_indices


class TrainingV2ScheduleTests(unittest.TestCase):
    def test_linear_warmup(self):
        values = [
            learning_rate_at_step(i, 10, 0.01, milestones=(2, 4),
                                  gamma=0.1, warmup_steps=4)
            for i in range(4)
        ]
        self.assertAlmostEqual(values[0], 0.0025)
        self.assertAlmostEqual(values[1], 0.005)
        self.assertAlmostEqual(values[2], 0.0075)
        self.assertAlmostEqual(values[3], 0.01)

    def test_milestones_use_reference_steps_not_subset_loader_length(self):
        # A diagnostic subset may have 8k loader steps, while the LR schedule
        # deliberately remains aligned to the full-data 80,930-step epoch.
        self.assertAlmostEqual(
            learning_rate_at_step(80_929, 80_930, 0.0125,
                                  milestones=(1, 2), gamma=0.1),
            0.0125,
        )
        self.assertAlmostEqual(
            learning_rate_at_step(80_930, 80_930, 0.0125,
                                  milestones=(1, 2), gamma=0.1),
            0.00125,
        )
        self.assertAlmostEqual(
            learning_rate_at_step(161_860, 80_930, 0.0125,
                                  milestones=(1, 2), gamma=0.1),
            0.000125,
        )

    def test_no_warmup_matches_base_lr_before_milestone(self):
        self.assertAlmostEqual(
            learning_rate_at_step(100, 80_930, 0.0125,
                                  milestones=(10, 20, 30, 40),
                                  gamma=0.1, warmup_steps=0),
            0.0125,
        )


    def test_probe_indices_are_evenly_spaced_over_full_dataset(self):
        indices = select_probe_indices(1000, 5)
        self.assertEqual(indices, [0, 249, 499, 749, 999])
        self.assertEqual(len(set(indices)), 5)

    def test_probe_indices_clamp_to_dataset_length(self):
        self.assertEqual(select_probe_indices(3, 64), [0, 1, 2])

    def test_invalid_schedule_is_rejected(self):
        with self.assertRaises(ValueError):
            learning_rate_at_step(0, 0, 0.01)


if __name__ == "__main__":
    unittest.main()
