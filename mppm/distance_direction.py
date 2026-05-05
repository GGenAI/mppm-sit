import torch
import torch.nn.functional as F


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


def apply_distance_parameterization(d_pred, mode="none"):
    if mode == "none":
        return d_pred
    if mode == "softplus":
        return F.softplus(d_pred)
    raise ValueError(f"unsupported distance_parameterization: {mode}")


def transform_distance_prediction(d_pred, parameterization="none", scale=1.0):
    return float(scale) * apply_distance_parameterization(d_pred, parameterization)


def distance_gradient_direction(d_pred, x, reduction="sum", create_graph=False, eps=1e-6):
    _require_nchw("d_pred", d_pred)
    _require_nchw("x", x)
    if not x.requires_grad:
        raise ValueError("x must require gradients to compute distance-gradient direction")
    if d_pred.shape[0] != x.shape[0]:
        raise ValueError(f"d_pred and x batch sizes must match, got {d_pred.shape[0]} and {x.shape[0]}")

    if reduction == "sum":
        scalar_distance = d_pred.flatten(1).sum(dim=1)
    elif reduction == "mean":
        scalar_distance = d_pred.flatten(1).mean(dim=1)
    else:
        raise ValueError(f"unsupported reduction: {reduction}")

    # Each batch item contributes one scalar distance; autograd aggregates those
    # scalars while preserving the per-sample gradient when samples are independent.
    grad = torch.autograd.grad(
        scalar_distance,
        x,
        grad_outputs=torch.ones_like(scalar_distance),
        create_graph=create_graph,
        retain_graph=create_graph,
        only_inputs=True,
    )[0]
    return normalize_direction(-grad, eps=eps)


def projection_vector_from_output(
    model_output,
    x,
    *,
    in_channels=None,
    direction_head=True,
    direction_source="prediction",
    distance_parameterization="none",
    distance_scale=1.0,
    gradient_reduction="sum",
    create_graph=False,
    eps=1e-6,
):
    if in_channels is None:
        in_channels = x.shape[1]
    if direction_source not in {"prediction", "distance_gradient"}:
        raise ValueError(f"unsupported direction_source: {direction_source}")

    if direction_head:
        direction_pred, raw_distance_pred = parse_distance_direction_output(
            model_output,
            in_channels=in_channels,
            direction_head=True,
        )
    else:
        direction_pred = None
        raw_distance_pred = parse_distance_direction_output(
            model_output,
            in_channels=in_channels,
            direction_head=False,
        )

    distance_pred = transform_distance_prediction(raw_distance_pred, distance_parameterization, distance_scale)
    if direction_source == "prediction":
        if direction_pred is None:
            raise ValueError("direction_source='prediction' requires direction_head=True")
        direction = normalize_direction(direction_pred, eps=eps)
    else:
        direction = distance_gradient_direction(
            distance_pred,
            x,
            reduction=gradient_reduction,
            create_graph=create_graph,
            eps=eps,
        )

    projection_vector = distance_pred * direction
    return projection_vector, distance_pred, direction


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
    lambda_boundary=0.0,
    distance_parameterization="none",
    distance_scale=1.0,
    boundary_output=None,
    gradient_reduction="sum",
    eps=1e-6,
):
    if in_channels is None:
        in_channels = xt.shape[1]

    if train_direction_source not in {"prediction", "distance_gradient", "both"}:
        raise ValueError(f"unsupported train_direction_source: {train_direction_source}")
    if train_direction_source in {"prediction", "both"} and not direction_head:
        raise ValueError(f"train_direction_source='{train_direction_source}' requires direction_head=True")
    if train_direction_source in {"distance_gradient", "both"} and not xt.requires_grad:
        raise ValueError(f"train_direction_source='{train_direction_source}' requires xt.requires_grad=True")

    if direction_head:
        direction_pred, raw_distance_pred = parse_distance_direction_output(
            model_output,
            in_channels=in_channels,
            direction_head=True,
        )
    else:
        direction_pred = None
        raw_distance_pred = parse_distance_direction_output(
            model_output,
            in_channels=in_channels,
            direction_head=False,
        )

    distance_pred = transform_distance_prediction(raw_distance_pred, distance_parameterization, distance_scale)
    distance_target, direction_target = make_projection_targets(xt, x1, eps=eps)

    loss_dist = _mean_flat((distance_pred - distance_target) ** 2)
    loss = lambda_dist * loss_dist
    terms = {
        "loss_dist": loss_dist,
        "pred_distance": distance_pred,
        "raw_pred_distance": raw_distance_pred,
        "target_direction": direction_target,
        "target_distance": distance_target,
    }

    if train_direction_source in {"prediction", "both"}:
        direction = normalize_direction(direction_pred, eps=eps)
        x_shift = xt + distance_pred * direction
        loss_dir = _mean_flat((direction - direction_target) ** 2)
        loss_shift = _mean_flat((x_shift - x1) ** 2)
        loss = loss + lambda_dir * loss_dir + lambda_shift * loss_shift
        terms.update(
            {
                "loss_dir_pred": loss_dir,
                "loss_shift_pred": loss_shift,
                "pred_direction": direction,
                "x_shift_pred": x_shift,
            }
        )
        if train_direction_source == "prediction":
            terms.update(
                {
                    "loss_dir": loss_dir,
                    "loss_shift": loss_shift,
                    "x_shift": x_shift,
                }
            )

    if train_direction_source in {"distance_gradient", "both"}:
        gradient_direction = distance_gradient_direction(
            distance_pred,
            xt,
            reduction=gradient_reduction,
            create_graph=True,
            eps=eps,
        )
        gradient_x_shift = xt + distance_pred * gradient_direction
        gradient_loss_dir = _mean_flat((gradient_direction - direction_target) ** 2)
        gradient_loss_shift = _mean_flat((gradient_x_shift - x1) ** 2)
        loss = loss + lambda_dir * gradient_loss_dir + lambda_shift * gradient_loss_shift
        terms.update(
            {
                "loss_dir_grad": gradient_loss_dir,
                "loss_shift_grad": gradient_loss_shift,
                "grad_direction": gradient_direction,
                "x_shift_grad": gradient_x_shift,
            }
        )
        if train_direction_source == "distance_gradient":
            terms.update(
                {
                    "loss_dir": gradient_loss_dir,
                    "loss_shift": gradient_loss_shift,
                    "pred_direction": gradient_direction,
                    "x_shift": gradient_x_shift,
                }
            )

    if boundary_output is not None:
        if direction_head:
            _, raw_boundary_distance = parse_distance_direction_output(
                boundary_output,
                in_channels=in_channels,
                direction_head=True,
            )
        else:
            raw_boundary_distance = parse_distance_direction_output(
                boundary_output,
                in_channels=in_channels,
                direction_head=False,
            )
        boundary_distance = transform_distance_prediction(
            raw_boundary_distance,
            distance_parameterization,
            distance_scale,
        )
        loss_boundary = _mean_flat(boundary_distance**2)
        loss = loss + lambda_boundary * loss_boundary
        terms.update(
            {
                "loss_boundary": loss_boundary,
                "boundary_distance": boundary_distance,
                "raw_boundary_distance": raw_boundary_distance,
            }
        )

    terms["loss"] = loss
    return terms
