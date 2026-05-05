import torch

from .distance_direction import projection_vector_from_output


def build_projection_preview(
    model_output,
    xt,
    x1,
    *,
    count=None,
    direction_head=True,
    direction_source="prediction",
    distance_parameterization="none",
    distance_scale=1.0,
    gradient_reduction="sum",
    eps=1e-6,
):
    if xt.ndim != 4 or x1.ndim != 4:
        raise ValueError("xt and x1 must be NCHW tensors")
    if xt.shape != x1.shape:
        raise ValueError(f"xt and x1 must have the same shape, got {xt.shape} and {x1.shape}")

    projection_vector, distance_pred, direction = projection_vector_from_output(
        model_output,
        xt,
        in_channels=xt.shape[1],
        direction_head=direction_head,
        direction_source=direction_source,
        distance_parameterization=distance_parameterization,
        distance_scale=distance_scale,
        gradient_reduction=gradient_reduction,
        create_graph=False,
        eps=eps,
    )
    if projection_vector.shape != xt.shape:
        raise ValueError(f"projection vector shape must match xt, got {projection_vector.shape} and {xt.shape}")
    expected_distance_shape = (xt.shape[0], 1, xt.shape[2], xt.shape[3])
    if distance_pred.shape != expected_distance_shape:
        raise ValueError(
            f"distance shape must be {expected_distance_shape}, got {distance_pred.shape}"
        )

    if count is None:
        count = xt.shape[0]
    count = max(0, min(int(count), xt.shape[0]))

    x_shift = xt + projection_vector
    return {
        "xt": xt[:count].detach(),
        "x_shift": x_shift[:count].detach(),
        "x1": x1[:count].detach(),
        "pred_direction": direction[:count].detach(),
        "pred_distance": distance_pred[:count].detach(),
    }


def projection_preview_grid_tensor(preview):
    required = ("xt", "x_shift", "x1")
    missing = [name for name in required if name not in preview]
    if missing:
        raise ValueError(f"projection preview is missing keys: {missing}")
    tensors = [preview[name] for name in required]
    if not tensors or tensors[0].shape[0] == 0:
        raise ValueError("projection preview must contain at least one sample")
    base_shape = tensors[0].shape
    for name, tensor in zip(required, tensors):
        if tensor.shape != base_shape:
            raise ValueError(f"{name} shape must match xt shape, got {tensor.shape} and {base_shape}")
    return torch.cat(tensors, dim=0)
