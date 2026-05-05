import unittest

import torch

from mppm.distance_direction import (
    apply_distance_parameterization,
    distance_gradient_direction,
    distance_direction_loss,
    make_projection_targets,
    normalize_direction,
    parse_distance_direction_output,
    projection_vector_from_output,
    transform_distance_prediction,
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

    def test_softplus_distance_parameterization(self):
        raw = torch.tensor([[[[-2.0, 0.0], [1.0, 3.0]]]])
        transformed = apply_distance_parameterization(raw, "softplus")
        self.assertTrue(torch.all(transformed > 0))
        self.assertTrue(torch.allclose(transformed, torch.nn.functional.softplus(raw)))
        self.assertIs(apply_distance_parameterization(raw, "none"), raw)
        self.assertTrue(torch.allclose(transform_distance_prediction(raw, "none", scale=2.0), raw * 2))

    def test_distance_gradient_direction_shape_and_create_graph(self):
        xt = torch.randn(2, 3, 2, 2, requires_grad=True)
        distance = (xt**2).sum(dim=1, keepdim=True)

        direction = distance_gradient_direction(distance, xt, create_graph=True)
        self.assertEqual(direction.shape, xt.shape)
        self.assertTrue(direction.requires_grad)

        direction.sum().backward()
        self.assertIsNotNone(xt.grad)

        sampling_xt = torch.randn(2, 3, 2, 2, requires_grad=True)
        sampling_distance = (sampling_xt**2).sum(dim=1, keepdim=True)
        sampling_direction = distance_gradient_direction(sampling_distance, sampling_xt, create_graph=False)
        self.assertEqual(sampling_direction.shape, sampling_xt.shape)
        self.assertFalse(sampling_direction.requires_grad)

    def test_both_mode_loss_runs_with_second_order_gradients(self):
        xt = torch.randn(2, 3, 2, 2, requires_grad=True)
        x1 = xt.detach() + 0.25
        direction = torch.randn_like(xt, requires_grad=True)
        distance = (xt**2).sum(dim=1, keepdim=True)

        terms = distance_direction_loss(
            (direction, distance),
            xt,
            x1,
            train_direction_source="both",
        )

        self.assertEqual(terms["loss"].shape, (2,))
        self.assertEqual(terms["loss_dir_pred"].shape, (2,))
        self.assertEqual(terms["loss_dir_grad"].shape, (2,))
        self.assertEqual(terms["x_shift_pred"].shape, xt.shape)
        self.assertEqual(terms["x_shift_grad"].shape, xt.shape)

        terms["loss"].mean().backward()
        self.assertIsNotNone(direction.grad)
        self.assertIsNotNone(xt.grad)

    def test_boundary_loss_uses_distance_parameterization(self):
        xt = torch.zeros(2, 3, 2, 2)
        x1 = torch.ones_like(xt)
        direction = torch.ones_like(xt, requires_grad=True)
        distance = torch.zeros(2, 1, 2, 2, requires_grad=True)
        boundary_distance = torch.full_like(distance, -2.0, requires_grad=True)

        terms = distance_direction_loss(
            (direction, distance),
            xt,
            x1,
            boundary_output=(direction, boundary_distance),
            lambda_boundary=0.5,
            distance_parameterization="softplus",
            distance_scale=2.0,
        )

        self.assertIn("loss_boundary", terms)
        self.assertTrue(torch.all(terms["boundary_distance"] > 0))
        terms["loss"].mean().backward()
        self.assertIsNotNone(boundary_distance.grad)

    def test_projection_vector_supports_prediction_and_gradient_sources(self):
        xt = torch.randn(2, 3, 2, 2, requires_grad=True)
        direction = torch.ones_like(xt)
        distance = torch.ones(2, 1, 2, 2)

        vector, parsed_distance, parsed_direction = projection_vector_from_output(
            (direction, distance),
            xt,
            direction_source="prediction",
            distance_scale=2.0,
        )
        self.assertEqual(vector.shape, xt.shape)
        self.assertTrue(torch.allclose(parsed_distance, distance * 2))
        self.assertEqual(parsed_direction.shape, xt.shape)

        gradient_distance = (xt**2).sum(dim=1, keepdim=True)
        gradient_vector, _, gradient_direction = projection_vector_from_output(
            gradient_distance,
            xt,
            direction_head=False,
            direction_source="distance_gradient",
        )
        self.assertEqual(gradient_vector.shape, xt.shape)
        self.assertEqual(gradient_direction.shape, xt.shape)


if __name__ == "__main__":
    unittest.main()
