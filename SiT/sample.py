# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
Sample new images from a pre-trained SiT.
"""
import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
from torchvision.utils import save_image
from diffusers.models import AutoencoderKL
from download import find_model
from models import SiT_models
from train_utils import parse_backbone_args, parse_ode_args, parse_sde_args, parse_transport_args
from transport import create_transport, Sampler
import argparse
import os
import sys
from time import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from mppm.backbones import build_backbone, validate_backbone_args, validate_checkpoint_args


def load_sample_state(ckpt_path, *, use_ema=True):
    if os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location=lambda storage, loc: storage, weights_only=False)
    else:
        state = find_model(ckpt_path)
    if isinstance(state, dict) and "model" in state:
        checkpoint_args = state.get("args")
        state_dict = state["ema"] if use_ema and "ema" in state else state["model"]
    else:
        checkpoint_args = None
        state_dict = state
    return state_dict, checkpoint_args


def main(mode, args):
    # Setup PyTorch:
    torch.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validate_backbone_args(args)
    is_distance_direction = args.prediction == "distance_direction"
    if is_distance_direction and mode == "SDE":
        raise NotImplementedError("distance_direction currently supports ODE sampling only")
    if is_distance_direction and args.likelihood:
        raise NotImplementedError("distance_direction likelihood sampling is not implemented")

    transport = create_transport(
        args.path_type,
        args.prediction,
        args.loss_weight,
        args.train_eps,
        args.sample_eps,
        direction_head=args.direction_head,
        train_direction_source=args.train_direction_source,
        sample_direction_source=args.sample_direction_source,
        mppm_dummy_t=args.mppm_dummy_t,
        mppm_alpha=args.mppm_alpha,
        lambda_dist=args.lambda_dist,
        lambda_dir=args.lambda_dir,
        lambda_shift=args.lambda_shift,
        lambda_boundary=args.lambda_boundary,
        distance_parameterization=args.distance_parameterization,
        distance_scale=args.distance_scale,
        distance_gradient_reduction=args.distance_gradient_reduction,
    )
    if not is_distance_direction and (args.backbone != "sit" or args.representation != "latent"):
        raise NotImplementedError("Only SiT latent-space sampling is implemented")
    if is_distance_direction and args.ckpt is None:
        raise ValueError("distance_direction sampling requires --ckpt")

    if args.ckpt is None:
        assert args.model == "SiT-XL/2", "Only SiT-XL/2 models are available for auto-download."
        assert args.image_size in [256, 512]
        assert args.num_classes == 1000
        assert args.image_size == 256, "512x512 models are not yet available for auto-download." # remove this line when 512x512 models are available
        learn_sigma = args.image_size == 256
    else:
        learn_sigma = False

    # Load model:
    latent_size = args.image_size // 8 if args.representation == "latent" else None
    model = build_backbone(args, SiT_models=SiT_models, latent_size=latent_size, learn_sigma=learn_sigma).to(device)
    # Auto-download a pre-trained model or load a custom SiT checkpoint from train.py:
    ckpt_path = args.ckpt or f"SiT-XL-2-{args.image_size}x{args.image_size}.pt"
    state_dict, checkpoint_args = load_sample_state(ckpt_path, use_ema=args.use_ema)
    validate_checkpoint_args(args, checkpoint_args)
    model.load_state_dict(state_dict)
    model.eval()  # important!
    sampler = Sampler(transport)
    if mode == "ODE":
        if args.likelihood:
            assert args.cfg_scale == 1, "Likelihood is incompatible with guidance"
            sample_fn = sampler.sample_ode_likelihood(
                sampling_method=args.sampling_method,
                num_steps=args.num_sampling_steps,
                atol=args.atol,
                rtol=args.rtol,
            )
        else:
            sample_fn = sampler.sample_ode(
                sampling_method=args.sampling_method,
                num_steps=args.num_sampling_steps,
                atol=args.atol,
                rtol=args.rtol,
                reverse=args.reverse
            )
            
    elif mode == "SDE":
        sample_fn = sampler.sample_sde(
            sampling_method=args.sampling_method,
            diffusion_form=args.diffusion_form,
            diffusion_norm=args.diffusion_norm,
            last_step=args.last_step,
            last_step_size=args.last_step_size,
            num_steps=args.num_sampling_steps,
        )
    

    vae = None
    if args.representation == "latent":
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)

    using_cfg = args.cfg_scale > 1.0
    if is_distance_direction and args.sample_direction_source == "distance_gradient" and using_cfg:
        print("CFG disabled for distance-gradient sampling.")
        using_cfg = False
    if args.backbone == "unet" and not args.cifar_class_conditional and using_cfg:
        print("CFG disabled for unconditional CIFAR UNet sampling.")
        using_cfg = False

    if args.representation == "pixel":
        n = args.sample_batch_size
        z = torch.randn(n, model.in_channels, args.image_size, args.image_size, device=device)
        if args.cifar_class_conditional:
            y = torch.randint(0, 10, (n,), device=device)
            if using_cfg:
                z = torch.cat([z, z], 0)
                y_null = torch.full((n,), 10, device=device, dtype=torch.long)
                y = torch.cat([y, y_null], 0)
                model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
                model_fn = model.forward_with_cfg
            else:
                model_kwargs = dict(y=y)
                model_fn = model.forward
        else:
            model_kwargs = {}
            model_fn = model.forward

        start_time = time()
        samples = sample_fn(z, model_fn, **model_kwargs)[-1]
        if using_cfg:
            samples, _ = samples.chunk(2, dim=0)
        print(f"Sampling took {time() - start_time:.2f} seconds.")
        save_image(samples, "sample.png", nrow=4, normalize=True, value_range=(-1, 1))
        return

    # Labels to condition the model with (feel free to change):
    class_labels = [207, 360, 387, 974, 88, 979, 417, 279]
    
    # Create sampling noise:
    n = len(class_labels)
    z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
    y = torch.tensor(class_labels, device=device)

    # Setup classifier-free guidance:
    if using_cfg:
        z = torch.cat([z, z], 0)
        y_null = torch.tensor([args.num_classes] * n, device=device)
        y = torch.cat([y, y_null], 0)
        model_kwargs = dict(y=y, cfg_scale=args.cfg_scale)
        model_fn = model.forward_with_cfg
    else:
        model_kwargs = dict(y=y)
        model_fn = model.forward

    # Sample images:
    start_time = time()
    samples = sample_fn(z, model_fn, **model_kwargs)[-1]
    if using_cfg:
        samples, _ = samples.chunk(2, dim=0)  # Remove null class samples
    samples = vae.decode(samples / 0.18215).sample
    print(f"Sampling took {time() - start_time:.2f} seconds.")

    # Save and display images:
    save_image(samples, "sample.png", nrow=4, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    if len(sys.argv) < 2:
        print("Usage: program.py <mode> [options]")
        sys.exit(1)
    
    mode = sys.argv[1]

    assert mode[:2] != "--", "Usage: program.py <mode> [options]"
    assert mode in ["ODE", "SDE"], "Invalid mode. Please choose 'ODE' or 'SDE'"
    
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="mse")
    parser.add_argument("--image-size", type=int, choices=[32, 256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--num-sampling-steps", type=int, default=250)
    parser.add_argument("--sample-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--use-ema", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a SiT checkpoint (default: auto-download a pre-trained SiT-XL/2 model).")


    parse_backbone_args(parser)
    parse_transport_args(parser)
    if mode == "ODE":
        parse_ode_args(parser)
        # Further processing for ODE
    elif mode == "SDE":
        parse_sde_args(parser)
        # Further processing for SDE
    
    args = parser.parse_known_args()[0]
    main(mode, args)
