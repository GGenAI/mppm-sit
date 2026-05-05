import torch


def _mean_flat(tensor):
    return tensor.mean(dim=list(range(1, tensor.ndim)))


def _require_nchw(name, tensor):
    if not torch.is_tensor(tensor) or tensor.ndim != 4:
        raise ValueError(f"{name} must be an NCHW tensor")


def parse_distance_direction_output(model_output, *, in_channels, direction_head=True):
    if direction_head:
        if isinstance(model_output, (tuple, list)):
            if len(model_output) != 2:
                raise ValueError("distance/direction tuple output must contain exactly two tensors")
            direction, distance = model_output
        else:
            _require_nchw("model_output", model_output)
            expected_channels = in_channels + 1
            if model_output.shape[1] != expected_channels:
                raise ValueError(
                    f"distance/direction tensor must have {expected_channels} channels, "
                    f"got {model_output.shape[1]}"
                )
            direction, distance = model_output[:, :in_channels], model_output[:, in_channels:]

        _require_nchw("direction", direction)
        _require_nchw("distance", distance)
        if direction.shape[1] != in_channels:
            raise ValueError(f"direction must have {in_channels} channels, got {direction.shape[1]}")
        if distance.shape[1] != 1:
            raise ValueError(f"distance must have one channel, got {distance.shape[1]}")
        return direction, distance

    if isinstance(model_output, (tuple, list)):
        if len(model_output) == 2:
            distance = model_output[1]
        elif len(model_output) == 1:
            distance = model_output[0]
        else:
            raise ValueError("distance-only tuple output must contain one tensor or (direction, distance)")
    else:
        distance = model_output

    _require_nchw("distance", distance)
    if distance.shape[1] != 1:
        raise ValueError(f"distance-only output must have one channel, got {distance.shape[1]}")
    return distance


def normalize_direction(direction, eps=1e-6):
    _require_nchw("direction", direction)
    norm = torch.linalg.vector_norm(direction, dim=1, keepdim=True)
    return direction / (norm + eps)


def make_projection_targets(xt, x1, eps=1e-6):
    _require_nchw("xt", xt)
    _require_nchw("x1", x1)
    if xt.shape != x1.shape:
        raise ValueError(f"xt and x1 must have the same shape, got {xt.shape} and {x1.shape}")

    residual = x1 - xt
    distance = torch.linalg.vector_norm(residual, dim=1, keepdim=True)
    direction = residual / (distance + eps)
    return distance, direction


def make_dummy_t(t, value=0.0):
    return torch.full_like(t, float(value))


def distance_direction_loss(
    model_output,
    xt,
    x1,
    *,
    in_channels=None,
    direction_head=True,
    train_direction_source="prediction",
    lambda_dist=1.0,
    lambda_dir=1.0,
    lambda_shift=1.0,
    eps=1e-6,
):
    if in_channels is None:
        in_channels = xt.shape[1]

    if train_direction_source != "prediction":
        raise NotImplementedError(
            "Only train_direction_source='prediction' is implemented for distance_direction phase 1"
        )
    if not direction_head:
        raise ValueError("train_direction_source='prediction' requires direction_head=True")

    direction_pred, distance_pred = parse_distance_direction_output(
        model_output,
        in_channels=in_channels,
        direction_head=True,
    )
    direction = normalize_direction(direction_pred, eps=eps)
    distance_target, direction_target = make_projection_targets(xt, x1, eps=eps)
    x_shift = xt + distance_pred * direction

    loss_dist = _mean_flat((distance_pred - distance_target) ** 2)
    loss_dir = _mean_flat((direction - direction_target) ** 2)
    loss_shift = _mean_flat((x_shift - x1) ** 2)
    loss = lambda_dist * loss_dist + lambda_dir * loss_dir + lambda_shift * loss_shift

    return {
        "loss": loss,
        "loss_dist": loss_dist,
        "loss_dir": loss_dir,
        "loss_shift": loss_shift,
        "pred_direction": direction,
        "pred_distance": distance_pred,
        "target_direction": direction_target,
        "target_distance": distance_target,
        "x_shift": x_shift,
    }
