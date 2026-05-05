import unittest

import torch

from mppm.visualization import build_projection_preview, projection_preview_grid_tensor


class ProjectionPreviewHelperTests(unittest.TestCase):
    def test_build_projection_preview_computes_shift_and_count(self):
        xt = torch.zeros(3, 2, 2, 2)
        x1 = torch.ones_like(xt)
        direction = torch.ones_like(xt)
        distance = torch.full((3, 1, 2, 2), 2 ** 0.5)

        preview = build_projection_preview((direction, distance), xt, x1, count=2)

        self.assertEqual(preview["xt"].shape, (2, 2, 2, 2))
        self.assertEqual(preview["x_shift"].shape, (2, 2, 2, 2))
        self.assertEqual(preview["x1"].shape, (2, 2, 2, 2))
        self.assertTrue(torch.allclose(preview["x_shift"], torch.ones_like(preview["x_shift"])))

    def test_projection_preview_grid_stacks_rows(self):
        preview = {
            "xt": torch.zeros(2, 3, 4, 4),
            "x_shift": torch.ones(2, 3, 4, 4),
            "x1": torch.full((2, 3, 4, 4), 2.0),
        }

        grid_tensor = projection_preview_grid_tensor(preview)

        self.assertEqual(grid_tensor.shape, (6, 3, 4, 4))
        self.assertTrue(torch.equal(grid_tensor[:2], preview["xt"]))
        self.assertTrue(torch.equal(grid_tensor[2:4], preview["x_shift"]))
        self.assertTrue(torch.equal(grid_tensor[4:], preview["x1"]))

    def test_grid_requires_nonempty_preview(self):
        preview = {
            "xt": torch.empty(0, 3, 4, 4),
            "x_shift": torch.empty(0, 3, 4, 4),
            "x1": torch.empty(0, 3, 4, 4),
        }

        with self.assertRaises(ValueError):
            projection_preview_grid_tensor(preview)

    def test_build_projection_preview_can_use_distance_gradient_source(self):
        xt = torch.randn(2, 3, 2, 2, requires_grad=True)
        x1 = torch.zeros_like(xt)
        distance = (xt**2).sum(dim=1, keepdim=True)

        preview = build_projection_preview(
            distance,
            xt,
            x1,
            direction_head=False,
            direction_source="distance_gradient",
        )

        self.assertEqual(preview["x_shift"].shape, xt.shape)
        self.assertFalse(preview["x_shift"].requires_grad)


if __name__ == "__main__":
    unittest.main()
