import copy

import torch.nn as nn


class UNetBackboneAdapter(nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet
        self.in_channels = getattr(unet, "data_channels", getattr(unet, "in_channels", None))
        self.output_mode = getattr(unet, "output_mode", "standard")
        self.direction_head = getattr(unet, "direction_head", True)

    def forward(self, x, t, y=None, **kwargs):
        extra = dict(kwargs.pop("extra", {}) or {})
        if y is not None:
            extra["label"] = y
        if "label" in kwargs:
            extra["label"] = kwargs.pop("label")
        if kwargs:
            extra.update(kwargs)
        return self.unet(x, t, extra)


def validate_backbone_args(args):
    valid = {
        ("sit", "imagenet", "latent"),
        ("unet", "cifar10", "pixel"),
    }
    combo = (args.backbone, args.dataset, args.representation)
    if combo not in valid:
        raise ValueError(
            "Unsupported backbone/dataset/representation combination: "
            f"{args.backbone}/{args.dataset}/{args.representation}"
        )

    if args.prediction == "distance_direction":
        if args.train_direction_source in {"prediction", "both"} and not args.direction_head:
            raise ValueError("train_direction_source requires --direction-head")
        if args.sample_direction_source == "prediction" and not args.direction_head:
            raise ValueError("sample_direction_source=prediction requires --direction-head")
        if args.train_direction_source != "prediction":
            raise NotImplementedError(
                "Only train_direction_source=prediction is implemented for distance_direction phase 1"
            )


def validate_checkpoint_args(args, checkpoint_args):
    if checkpoint_args is None:
        return

    for name in ["backbone", "dataset", "representation", "prediction", "direction_head"]:
        if hasattr(checkpoint_args, name) and hasattr(args, name):
            expected = getattr(checkpoint_args, name)
            actual = getattr(args, name)
            if expected != actual:
                raise ValueError(
                    f"Checkpoint was saved with {name}={expected!r}, "
                    f"but current args use {name}={actual!r}"
                )


def build_backbone(args, *, SiT_models, latent_size=None, learn_sigma=None):
    output_mode = "distance_direction" if args.prediction == "distance_direction" else "standard"

    if args.backbone == "sit":
        if latent_size is None:
            raise ValueError("latent_size is required for the SiT backbone")
        kwargs = dict(
            input_size=latent_size,
            num_classes=args.num_classes,
            output_mode=output_mode,
            direction_head=args.direction_head,
        )
        if learn_sigma is not None:
            kwargs["learn_sigma"] = learn_sigma
        model = SiT_models[args.model](**kwargs)
        return model

    if args.backbone == "unet":
        from UNet.models.model_configs import MODEL_CONFIGS
        from UNet.models.unet import UNetModel

        unet_config = copy.deepcopy(MODEL_CONFIGS[args.unet_arch])
        unet_config.update(
            output_mode=output_mode,
            direction_head=args.direction_head,
            ignore_time=args.prediction == "distance_direction",
        )
        return UNetBackboneAdapter(UNetModel(**unet_config))

    raise ValueError(f"Unknown backbone: {args.backbone}")
