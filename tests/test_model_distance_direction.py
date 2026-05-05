import unittest

import torch

from SiT.models import SiT
from mppm.backbones import UNetBackboneAdapter
from UNet.models.model_configs import MODEL_CONFIGS
from UNet.models.unet import UNetModel


class ModelDistanceDirectionTests(unittest.TestCase):
    def test_sit_distance_direction_shapes(self):
        model = SiT(
            input_size=4,
            patch_size=2,
            in_channels=4,
            hidden_size=32,
            depth=1,
            num_heads=4,
            num_classes=10,
            output_mode="distance_direction",
            direction_head=True,
        )
        x = torch.randn(2, 4, 4, 4)
        t = torch.zeros(2)
        y = torch.zeros(2, dtype=torch.long)
        direction, distance = model(x, t, y)
        self.assertEqual(direction.shape, (2, 4, 4, 4))
        self.assertEqual(distance.shape, (2, 1, 4, 4))

    def test_sit_distance_direction_cfg_guides_direction_tuple(self):
        model = SiT(
            input_size=4,
            patch_size=2,
            in_channels=4,
            hidden_size=32,
            depth=1,
            num_heads=4,
            num_classes=10,
            output_mode="distance_direction",
            direction_head=True,
        )
        x = torch.randn(4, 4, 4, 4)
        t = torch.zeros(4)
        y = torch.tensor([1, 2, 10, 10])
        direction, distance = model.forward_with_cfg(x, t, y, cfg_scale=1.5)
        self.assertEqual(direction.shape, (4, 4, 4, 4))
        self.assertEqual(distance.shape, (4, 1, 4, 4))

    def test_sit_standard_still_honors_learn_sigma(self):
        model = SiT(
            input_size=4,
            patch_size=2,
            in_channels=4,
            hidden_size=32,
            depth=1,
            num_heads=4,
            num_classes=10,
            learn_sigma=True,
        )
        x = torch.randn(2, 4, 4, 4)
        t = torch.zeros(2)
        y = torch.zeros(2, dtype=torch.long)
        self.assertEqual(model(x, t, y).shape, (2, 4, 4, 4))

    def test_unet_standard_config_is_unchanged(self):
        config = MODEL_CONFIGS["cifar10"]
        model = UNetModel(**config)
        self.assertEqual(model.output_mode, "standard")
        self.assertEqual(model.data_channels, 3)
        self.assertEqual(model.out_channels, 3)

    def test_unet_distance_direction_shapes(self):
        model = UNetModel(
            in_channels=3,
            model_channels=32,
            out_channels=3,
            num_res_blocks=1,
            attention_resolutions=(),
            channel_mult=(1,),
            num_classes=None,
            output_mode="distance_direction",
            direction_head=True,
            ignore_time=True,
        )
        x = torch.randn(2, 3, 8, 8)
        t = torch.zeros(2)
        direction, distance = model(x, t, {})
        self.assertEqual(direction.shape, (2, 3, 8, 8))
        self.assertEqual(distance.shape, (2, 1, 8, 8))

    def test_unet_adapter_distance_direction_cfg_for_class_conditional_cifar(self):
        model = UNetBackboneAdapter(
            UNetModel(
                in_channels=3,
                model_channels=32,
                out_channels=3,
                num_res_blocks=1,
                attention_resolutions=(),
                channel_mult=(1,),
                num_classes=10,
                output_mode="distance_direction",
                direction_head=True,
                ignore_time=True,
            )
        )
        x = torch.randn(4, 3, 8, 8)
        t = torch.zeros(4)
        y = torch.tensor([1, 2, 10, 10])
        direction, distance = model.forward_with_cfg(x, t, y=y, cfg_scale=1.5)
        self.assertEqual(direction.shape, (4, 3, 8, 8))
        self.assertEqual(distance.shape, (4, 1, 8, 8))


if __name__ == "__main__":
    unittest.main()
