from .transport import Transport, ModelType, WeightType, PathType, Sampler

def create_transport(
    path_type='Linear',
    prediction="velocity",
    loss_weight=None,
    train_eps=None,
    sample_eps=None,
    direction_head=True,
    train_direction_source="prediction",
    sample_direction_source="prediction",
    mppm_dummy_t=0.0,
    mppm_alpha=1.0,
    lambda_dist=1.0,
    lambda_dir=1.0,
    lambda_shift=1.0,
    lambda_boundary=0.0,
    distance_parameterization="none",
    distance_scale=1.0,
    distance_gradient_reduction="sum",
):
    """function for creating Transport object
    **Note**: model prediction defaults to velocity
    Args:
    - path_type: type of path to use; default to linear
    - learn_score: set model prediction to score
    - learn_noise: set model prediction to noise
    - velocity_weighted: weight loss by velocity weight
    - likelihood_weighted: weight loss by likelihood weight
    - train_eps: small epsilon for avoiding instability during training
    - sample_eps: small epsilon for avoiding instability during sampling
    """

    prediction_choice = {
        "noise": ModelType.NOISE,
        "score": ModelType.SCORE,
        "velocity": ModelType.VELOCITY,
        "distance_direction": ModelType.DISTANCE_DIRECTION,
    }
    if prediction not in prediction_choice:
        raise ValueError(f"Unknown prediction type: {prediction}")
    model_type = prediction_choice[prediction]

    if loss_weight == "velocity":
        loss_type = WeightType.VELOCITY
    elif loss_weight == "likelihood":
        loss_type = WeightType.LIKELIHOOD
    else:
        loss_type = WeightType.NONE

    path_choice = {
        "Linear": PathType.LINEAR,
        "GVP": PathType.GVP,
        "VP": PathType.VP,
    }

    if path_type not in path_choice:
        raise ValueError(f"Unknown path type: {path_type}")
    path_type = path_choice[path_type]

    if model_type == ModelType.DISTANCE_DIRECTION:
        if path_type in [PathType.VP]:
            train_eps = 1e-5 if train_eps is None else train_eps
            sample_eps = 1e-3 if sample_eps is None else sample_eps
        else:
            train_eps = 0 if train_eps is None else train_eps
            sample_eps = 0 if sample_eps is None else sample_eps
    elif (path_type in [PathType.VP]):
        train_eps_new = 1e-5 if train_eps is None else train_eps
        sample_eps_new = 1e-3 if sample_eps is None else sample_eps
        train_eps, sample_eps = train_eps_new, sample_eps_new
    elif (path_type in [PathType.GVP, PathType.LINEAR] and model_type != ModelType.VELOCITY):
        train_eps_new = 1e-3 if train_eps is None else train_eps
        sample_eps_new = 1e-3 if sample_eps is None else sample_eps
        train_eps, sample_eps = train_eps_new, sample_eps_new
    else: # velocity & [GVP, LINEAR] is stable everywhere
        train_eps = 0
        sample_eps = 0
    
    # create flow state
    state = Transport(
        model_type=model_type,
        path_type=path_type,
        loss_type=loss_type,
        train_eps=train_eps,
        sample_eps=sample_eps,
        direction_head=direction_head,
        train_direction_source=train_direction_source,
        sample_direction_source=sample_direction_source,
        mppm_dummy_t=mppm_dummy_t,
        mppm_alpha=mppm_alpha,
        lambda_dist=lambda_dist,
        lambda_dir=lambda_dir,
        lambda_shift=lambda_shift,
        lambda_boundary=lambda_boundary,
        distance_parameterization=distance_parameterization,
        distance_scale=distance_scale,
        distance_gradient_reduction=distance_gradient_reduction,
    )
    
    return state
