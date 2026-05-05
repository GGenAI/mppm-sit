import unittest

import torch
import torch.nn as nn

from SiT.transport import ModelType, Sampler, create_transport


class TinyDistanceDirectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, x, t):
        del t
        direction = torch.ones_like(x) * self.scale
        distance = torch.ones(x.shape[0], 1, x.shape[2], x.shape[3], device=x.device) * self.scale
        return direction, distance


class TinyInputDistanceModel(nn.Module):
    def __init__(self, direction_head=False):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.direction_head = direction_head

    def forward(self, x, t):
        del t
        distance = self.scale * (x**2).sum(dim=1, keepdim=True)
        if not self.direction_head:
            return distance
        return torch.ones_like(x) * self.scale, distance


class TransportDistanceDirectionTests(unittest.TestCase):
    def test_create_transport_maps_prediction_explicitly(self):
        transport = create_transport(prediction="distance_direction")
        self.assertEqual(transport.model_type, ModelType.DISTANCE_DIRECTION)
        with self.assertRaises(ValueError):
            create_transport(prediction="bogus")

    def test_training_loss_runs_before_standard_shape_assertion(self):
        transport = create_transport(prediction="distance_direction")
        model = TinyDistanceDirectionModel()
        x1 = torch.randn(2, 3, 8, 8)

        terms = transport.training_losses(model, x1)
        self.assertEqual(terms["loss"].shape, (2,))
        terms["loss"].mean().backward()
        self.assertIsNotNone(model.scale.grad)

    def test_training_loss_runs_with_gradient_direction_source(self):
        transport = create_transport(
            prediction="distance_direction",
            direction_head=False,
            train_direction_source="distance_gradient",
        )
        model = TinyInputDistanceModel(direction_head=False)
        x1 = torch.randn(2, 3, 4, 4)

        terms = transport.training_losses(model, x1)

        self.assertEqual(terms["loss"].shape, (2,))
        self.assertIn("loss_dir_grad", terms)
        terms["loss"].mean().backward()
        self.assertIsNotNone(model.scale.grad)

    def test_training_loss_runs_with_both_direction_sources(self):
        transport = create_transport(prediction="distance_direction", train_direction_source="both")
        model = TinyInputDistanceModel(direction_head=True)
        x1 = torch.randn(2, 3, 4, 4)

        terms = transport.training_losses(model, x1)

        self.assertIn("loss_dir_pred", terms)
        self.assertIn("loss_dir_grad", terms)
        terms["loss"].mean().backward()
        self.assertIsNotNone(model.scale.grad)

    def test_sampler_prediction_projection_drift_runs(self):
        transport = create_transport(prediction="distance_direction", mppm_alpha=0.5)
        sampler = Sampler(transport)
        model = TinyDistanceDirectionModel()
        x = torch.randn(2, 3, 4, 4)
        t = torch.zeros(2)

        with torch.no_grad():
            drift = sampler.drift(x, t, model)

        self.assertEqual(drift.shape, x.shape)
        self.assertFalse(drift.requires_grad)

    def test_sampler_ode_accepts_uppercase_euler_alias(self):
        transport = create_transport(prediction="distance_direction", mppm_alpha=0.1)
        sampler = Sampler(transport)
        model = TinyDistanceDirectionModel()
        x = torch.zeros(2, 3, 4, 4)

        with torch.no_grad():
            samples = sampler.sample_ode(sampling_method="Euler", num_steps=3)(x, model)

        self.assertEqual(samples.shape, (3, 2, 3, 4, 4))

    def test_sampler_gradient_projection_enables_scoped_gradients(self):
        transport = create_transport(
            prediction="distance_direction",
            direction_head=False,
            sample_direction_source="distance_gradient",
        )
        sampler = Sampler(transport)
        model = TinyInputDistanceModel(direction_head=False)
        x = torch.randn(2, 3, 4, 4)
        t = torch.zeros(2)

        was_enabled = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        try:
            drift = sampler.drift(x, t, model)
        finally:
            torch.set_grad_enabled(was_enabled)

        self.assertEqual(drift.shape, x.shape)
        self.assertFalse(drift.requires_grad)

    def test_distance_direction_sde_and_likelihood_are_guarded(self):
        transport = create_transport(prediction="distance_direction")
        sampler = Sampler(transport)

        with self.assertRaises(NotImplementedError):
            sampler.sample_sde()
        with self.assertRaises(NotImplementedError):
            sampler.sample_ode_likelihood()


if __name__ == "__main__":
    unittest.main()
