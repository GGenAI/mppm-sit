import unittest

import torch

from mppm.distance_direction import (
    distance_direction_loss,
    make_projection_targets,
    normalize_direction,
    parse_distance_direction_output,
)


class DistanceDirectionHelperTests(unittest.TestCase):
    def test_parse_tensor_and_tuple_outputs(self):
        output = torch.randn(2, 5, 4, 4)
        direction, distance = parse_distance_direction_output(output, in_channels=4)
        self.assertEqual(direction.shape, (2, 4, 4, 4))
        self.assertEqual(distance.shape, (2, 1, 4, 4))

        tuple_direction, tuple_distance = parse_distance_direction_output(
            (direction, distance),
            in_channels=4,
        )
        self.assertIs(tuple_direction, direction)
        self.assertIs(tuple_distance, distance)

    def test_normalize_and_targets(self):
        direction = torch.randn(2, 3, 4, 4)
        normalized = normalize_direction(direction)
        norms = torch.linalg.vector_norm(normalized, dim=1)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

        xt = torch.zeros(2, 3, 4, 4)
        x1 = torch.zeros_like(xt)
        distance, target_direction = make_projection_targets(xt, x1)
        self.assertTrue(torch.equal(distance, torch.zeros_like(distance)))
        self.assertTrue(torch.equal(target_direction, torch.zeros_like(target_direction)))

    def test_loss_is_per_sample_and_has_gradients(self):
        xt = torch.zeros(2, 3, 4, 4)
        x1 = torch.ones_like(xt)
        direction = torch.ones_like(xt, requires_grad=True)
        distance = torch.ones(2, 1, 4, 4, requires_grad=True)
        terms = distance_direction_loss((direction, distance), xt, x1)

        self.assertEqual(terms["loss"].shape, (2,))
        terms["loss"].mean().backward()
        self.assertIsNotNone(direction.grad)
        self.assertIsNotNone(distance.grad)


if __name__ == "__main__":
    unittest.main()
