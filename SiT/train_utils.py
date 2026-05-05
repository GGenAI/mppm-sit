def none_or_str(value):
    if value == 'None':
        return None
    return value

def parse_transport_args(parser):
    group = parser.add_argument_group("Transport arguments")
    group.add_argument("--path-type", type=str, default="Linear", choices=["Linear", "GVP", "VP"])
    group.add_argument("--prediction", type=str, default="velocity", choices=["velocity", "score", "noise", "distance_direction"])
    group.add_argument("--loss-weight", type=none_or_str, default=None, choices=[None, "velocity", "likelihood"])
    group.add_argument("--sample-eps", type=float)
    group.add_argument("--train-eps", type=float)
    group.add_argument("--direction-head", dest="direction_head", action="store_true", default=True)
    group.add_argument("--no-direction-head", dest="direction_head", action="store_false")
    group.add_argument(
        "--train-direction-source",
        type=str,
        default="prediction",
        choices=["prediction", "distance_gradient", "both"],
    )
    group.add_argument(
        "--sample-direction-source",
        type=str,
        default="prediction",
        choices=["prediction", "distance_gradient"],
    )
    group.add_argument("--mppm-dummy-t", type=float, default=0.0)
    group.add_argument("--mppm-alpha", type=float, default=1.0)
    group.add_argument("--lambda-dist", type=float, default=1.0)
    group.add_argument("--lambda-dir", type=float, default=1.0)
    group.add_argument("--lambda-shift", type=float, default=1.0)
    group.add_argument("--lambda-boundary", type=float, default=0.0)
    group.add_argument("--distance-parameterization", type=str, default="none", choices=["none", "softplus"])
    group.add_argument("--distance-scale", type=float, default=1.0)
    group.add_argument("--distance-gradient-reduction", type=str, default="sum", choices=["sum", "mean"])

def parse_backbone_args(parser):
    group = parser.add_argument_group("Backbone/data arguments")
    group.add_argument("--backbone", type=str, default="sit", choices=["sit", "unet"])
    group.add_argument("--dataset", type=str, default="imagenet", choices=["imagenet", "cifar10"])
    group.add_argument("--representation", type=str, default="latent", choices=["latent", "pixel"])
    group.add_argument("--unet-arch", type=str, default="cifar10", choices=["cifar10"])
    group.add_argument("--cifar-class-conditional", action="store_true")

def parse_ode_args(parser):
    group = parser.add_argument_group("ODE arguments")
    group.add_argument("--sampling-method", type=str, default="dopri5", help="blackbox ODE solver methods; for full list check https://github.com/rtqichen/torchdiffeq")
    group.add_argument("--atol", type=float, default=1e-6, help="Absolute tolerance")
    group.add_argument("--rtol", type=float, default=1e-3, help="Relative tolerance")
    group.add_argument("--reverse", action="store_true")
    group.add_argument("--likelihood", action="store_true")

def parse_sde_args(parser):
    group = parser.add_argument_group("SDE arguments")
    group.add_argument("--sampling-method", type=str, default="Euler", choices=["Euler", "Heun"])
    group.add_argument("--diffusion-form", type=str, default="sigma", \
                        choices=["constant", "SBDM", "sigma", "linear", "decreasing", "increasing-decreasing"],\
                        help="form of diffusion coefficient in the SDE")
    group.add_argument("--diffusion-norm", type=float, default=1.0)
    group.add_argument("--last-step", type=none_or_str, default="Mean", choices=[None, "Mean", "Tweedie", "Euler"],\
                        help="form of last step taken in the SDE")
    group.add_argument("--last-step-size", type=float, default=0.04, \
                        help="size of the last step taken")
