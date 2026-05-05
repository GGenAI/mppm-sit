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

    def test_sampler_conversion_is_explicitly_unimplemented(self):
        transport = create_transport(prediction="distance_direction")
        with self.assertRaises(NotImplementedError):
            Sampler(transport)


if __name__ == "__main__":
    unittest.main()
