# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""
A minimal training script for SiT using PyTorch DDP.
"""
import torch
# the first flag below was False when we tested this script but True makes A100 training a lot faster:
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.datasets import CIFAR10, ImageFolder
from torchvision import transforms
from torchvision.utils import save_image
import numpy as np
from collections import OrderedDict
from PIL import Image
from copy import deepcopy
from glob import glob
from time import time
import argparse
import logging
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.append(REPO_ROOT)

from models import SiT_models
from transport import create_transport, Sampler
from diffusers.models import AutoencoderKL
from train_utils import parse_backbone_args, parse_transport_args
from mppm.backbones import build_backbone, validate_backbone_args, validate_checkpoint_args
from mppm.distance_direction import make_dummy_t
from mppm.visualization import build_projection_preview, projection_preview_grid_tensor
import wandb_utils


#################################################################################
#                             Training Helper Functions                         #
#################################################################################

@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    """
    Step the EMA model towards the current model.
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())

    for name, param in model_params.items():
        # TODO: Consider applying only to params that require_grad to avoid small numerical changes of pos_embed
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def requires_grad(model, flag=True):
    """
    Set requires_grad flag for all parameters in a model.
    """
    for p in model.parameters():
        p.requires_grad = flag


def cleanup():
    """
    End DDP training.
    """
    dist.destroy_process_group()


def create_logger(logging_dir):
    """
    Create a logger that writes to a log file and stdout.
    """
    if dist.get_rank() == 0:  # real logger
        logging.basicConfig(
            level=logging.INFO,
            format='[\033[34m%(asctime)s\033[0m] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S',
            handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
        )
        logger = logging.getLogger(__name__)
    else:  # dummy logger (does nothing)
        logger = logging.getLogger(__name__)
        logger.addHandler(logging.NullHandler())
    return logger


def center_crop_arr(pil_image, image_size):
    """
    Center cropping implementation from ADM.
    https://github.com/openai/guided-diffusion/blob/8fb3ad9197f16bbc40620447b2742e13458d2831/guided_diffusion/image_datasets.py#L126
    """
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(
            tuple(x // 2 for x in pil_image.size), resample=Image.BOX
        )

    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(
        tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
    )

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


def load_training_checkpoint(ckpt_path):
    checkpoint = torch.load(ckpt_path, map_location=lambda storage, loc: storage, weights_only=False)
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        return checkpoint
    return {"model": checkpoint}


def build_dataset(args, rank):
    if args.dataset == "imagenet":
        transform = transforms.Compose([
            transforms.Lambda(lambda pil_image: center_crop_arr(pil_image, args.image_size)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        return ImageFolder(args.data_path, transform=transform)

    if args.dataset == "cifar10":
        transform = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], inplace=True)
        ])
        if rank == 0:
            CIFAR10(args.data_path, train=True, download=True)
        dist.barrier()
        return CIFAR10(args.data_path, train=True, download=False, transform=transform)

    raise ValueError(f"Unknown dataset: {args.dataset}")


def prepare_representation(images, vae, args):
    if args.representation == "latent":
        return vae.encode(images).latent_dist.sample().mul_(0.18215)
    if args.representation == "pixel":
        return images
    raise ValueError(f"Unknown representation: {args.representation}")


def model_kwargs_for_batch(args, labels):
    if args.backbone == "sit":
        return dict(y=labels)
    if args.backbone == "unet" and getattr(args, "cifar_class_conditional", False):
        return dict(y=labels)
    return {}


def save_projection_preview(model, transport, x1, model_kwargs, args, preview_dir, train_steps):
    t, x0, x1 = transport.sample(x1)
    t, xt, _ = transport.path_sampler.plan(t, x0, x1)
    t_model = make_dummy_t(t, args.mppm_dummy_t)

    if args.sample_direction_source == "distance_gradient":
        with torch.enable_grad():
            xt = xt.detach().requires_grad_(True)
            model_output = model(xt, t_model, **model_kwargs)
            preview = build_projection_preview(
                model_output,
                xt,
                x1,
                count=args.preview_count,
                direction_head=args.direction_head,
                direction_source=args.sample_direction_source,
                distance_parameterization=args.distance_parameterization,
                distance_scale=args.distance_scale,
                gradient_reduction=args.distance_gradient_reduction,
            )
    else:
        with torch.no_grad():
            model_output = model(xt, t_model, **model_kwargs)
            preview = build_projection_preview(
                model_output,
                xt,
                x1,
                count=args.preview_count,
                direction_head=args.direction_head,
                direction_source=args.sample_direction_source,
                distance_parameterization=args.distance_parameterization,
                distance_scale=args.distance_scale,
                gradient_reduction=args.distance_gradient_reduction,
            )
    grid_tensor = projection_preview_grid_tensor(preview)
    preview_count = preview["xt"].shape[0]
    path = f"{preview_dir}/projection_preview_{train_steps:07d}.png"
    save_image(
        grid_tensor,
        path,
        nrow=preview_count,
        normalize=True,
        value_range=(-1, 1),
    )
    return path


#################################################################################
#                                  Training Loop                                #
#################################################################################

def main(args):
    """
    Trains a new SiT model.
    """
    assert torch.cuda.is_available(), "Training currently requires at least one GPU."
    validate_backbone_args(args)

    # Setup DDP:
    dist.init_process_group("nccl")
    assert args.global_batch_size % dist.get_world_size() == 0, f"Batch size must be divisible by world size."
    rank = dist.get_rank()
    device = rank % torch.cuda.device_count()
    seed = args.global_seed * dist.get_world_size() + rank
    torch.manual_seed(seed)
    torch.cuda.set_device(device)
    print(f"Starting rank={rank}, seed={seed}, world_size={dist.get_world_size()}.")
    local_batch_size = int(args.global_batch_size // dist.get_world_size())

    # Setup an experiment folder:
    if rank == 0:
        os.makedirs(args.results_dir, exist_ok=True)  # Make results folder (holds all experiment subfolders)
        experiment_index = len(glob(f"{args.results_dir}/*"))
        model_name = args.model if args.backbone == "sit" else args.unet_arch
        model_string_name = model_name.replace("/", "-")  # e.g., SiT-XL/2 --> SiT-XL-2
        experiment_name = f"{experiment_index:03d}-{model_string_name}-" \
                        f"{args.backbone}-{args.dataset}-{args.path_type}-{args.prediction}-{args.loss_weight}"
        experiment_dir = f"{args.results_dir}/{experiment_name}"  # Create an experiment folder
        checkpoint_dir = f"{experiment_dir}/checkpoints"  # Stores saved model checkpoints
        preview_dir = f"{experiment_dir}/previews"
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(preview_dir, exist_ok=True)
        logger = create_logger(experiment_dir)
        logger.info(f"Experiment directory created at {experiment_dir}")

        if args.wandb:
            entity = os.environ["ENTITY"]
            project = os.environ["PROJECT"]
            wandb_utils.initialize(args, entity, experiment_name, project)
    else:
        logger = create_logger(None)
        preview_dir = None

    # Create model:
    if args.representation == "latent":
        assert args.image_size % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
        latent_size = args.image_size // 8
    else:
        latent_size = None
        assert args.image_size == 32, "The first pixel-space CIFAR setup expects --image-size 32."

    model = build_backbone(args, SiT_models=SiT_models, latent_size=latent_size)

    # Note that parameter initialization is done within the SiT constructor
    ema = deepcopy(model).to(device)  # Create an EMA of the model for use after training

    checkpoint = None
    if args.ckpt is not None:
        checkpoint = load_training_checkpoint(args.ckpt)
        validate_checkpoint_args(args, checkpoint.get("args"))
        model.load_state_dict(checkpoint["model"])
        if "ema" in checkpoint:
            ema.load_state_dict(checkpoint["ema"])

    requires_grad(ema, False)
    
    model = DDP(model.to(device), device_ids=[device])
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
    )  # default: velocity;
    transport_sampler = Sampler(transport)
    vae = None
    if args.representation == "latent":
        vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-{args.vae}").to(device)
    logger.info(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Setup optimizer (we used default Adam betas=(0.9, 0.999) and a constant learning rate of 1e-4 in our paper):
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
    if checkpoint is not None and "opt" in checkpoint:
        opt.load_state_dict(checkpoint["opt"])

    # Setup data:
    dataset = build_dataset(args, rank)
    sampler = DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=rank,
        shuffle=True,
        seed=args.global_seed
    )
    loader = DataLoader(
        dataset,
        batch_size=local_batch_size,
        shuffle=False,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True
    )
    logger.info(f"Dataset contains {len(dataset):,} images ({args.data_path})")

    # Prepare models for training:
    update_ema(ema, model.module, decay=0)  # Ensure EMA is initialized with synced weights
    model.train()  # important! This enables embedding dropout for classifier-free guidance
    ema.eval()  # EMA model should always be in eval mode

    # Variables for monitoring/logging purposes:
    train_steps = 0
    log_steps = 0
    running_loss = 0
    start_time = time()

    can_sample_during_training = (
        transport_sampler is not None
        and args.backbone == "sit"
        and args.representation == "latent"
    )
    if can_sample_during_training:
        # Labels to condition the model with (feel free to change):
        ys = torch.randint(1000, size=(local_batch_size,), device=device)
        use_cfg = args.cfg_scale > 1.0
        if args.prediction == "distance_direction" and args.sample_direction_source == "distance_gradient":
            use_cfg = False
            logger.info("Training-time CFG samples disabled for distance-gradient sampling.")
        # Create sampling noise:
        n = ys.size(0)
        zs = torch.randn(n, 4, latent_size, latent_size, device=device)

        # Setup classifier-free guidance:
        if use_cfg:
            zs = torch.cat([zs, zs], 0)
            y_null = torch.tensor([1000] * n, device=device)
            ys = torch.cat([ys, y_null], 0)
            sample_model_kwargs = dict(y=ys, cfg_scale=args.cfg_scale)
            model_fn = ema.forward_with_cfg
        else:
            sample_model_kwargs = dict(y=ys)
            model_fn = ema.forward
    else:
        use_cfg = False
        zs = None
        sample_model_kwargs = {}
        model_fn = None

    can_save_projection_previews = (
        args.preview_every > 0
        and args.preview_count > 0
        and args.prediction == "distance_direction"
        and args.representation == "pixel"
    )
    if args.preview_every > 0 and not can_save_projection_previews:
        if args.preview_count <= 0:
            logger.info("Projection previews skipped: --preview-count must be positive.")
        elif args.prediction != "distance_direction":
            logger.info("Projection previews skipped: --preview-every is only used with distance_direction.")
        elif args.representation == "latent":
            logger.info(
                "Projection previews skipped for latent representation; safe VAE decoding is not wired for previews."
            )
        else:
            logger.info(
                "Projection previews skipped for representation=%s; only CIFAR pixel-space previews are supported.",
                args.representation,
            )

    logger.info(f"Training for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        sampler.set_epoch(epoch)
        logger.info(f"Beginning epoch {epoch}...")
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            with torch.no_grad():
                x = prepare_representation(x, vae, args)
            model_kwargs = model_kwargs_for_batch(args, y)
            loss_dict = transport.training_losses(model, x, model_kwargs)
            loss = loss_dict["loss"].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            update_ema(ema, model.module)

            # Log loss values:
            running_loss += loss.item()
            log_steps += 1
            train_steps += 1
            if (
                can_save_projection_previews
                and train_steps % args.preview_every == 0
                and rank == 0
            ):
                was_training = ema.training
                ema.eval()
                preview_path = save_projection_preview(
                    ema,
                    transport,
                    x,
                    model_kwargs,
                    args,
                    preview_dir,
                    train_steps,
                )
                if was_training:
                    ema.train()
                logger.info(f"Saved projection preview to {preview_path}")
            if train_steps % args.log_every == 0:
                # Measure training speed:
                torch.cuda.synchronize()
                end_time = time()
                steps_per_sec = log_steps / (end_time - start_time)
                # Reduce loss history over all processes:
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                avg_loss = avg_loss.item() / dist.get_world_size()
                logger.info(f"(step={train_steps:07d}) Train Loss: {avg_loss:.4f}, Train Steps/Sec: {steps_per_sec:.2f}")
                if args.wandb:
                    wandb_utils.log(
                        { "train loss": avg_loss, "train steps/sec": steps_per_sec },
                        step=train_steps
                    )
                # Reset monitoring variables:
                running_loss = 0
                log_steps = 0
                start_time = time()

            # Save SiT checkpoint:
            if train_steps % args.ckpt_every == 0 and train_steps > 0:
                if rank == 0:
                    checkpoint = {
                        "model": model.module.state_dict(),
                        "ema": ema.state_dict(),
                        "opt": opt.state_dict(),
                        "args": args
                    }
                    checkpoint_path = f"{checkpoint_dir}/{train_steps:07d}.pt"
                    torch.save(checkpoint, checkpoint_path)
                    logger.info(f"Saved checkpoint to {checkpoint_path}")
                dist.barrier()
            
            if can_sample_during_training and train_steps % args.sample_every == 0 and train_steps > 0:
                logger.info("Generating EMA samples...")
                with torch.no_grad():
                    sample_fn = transport_sampler.sample_ode() # default to ode sampling
                    samples = sample_fn(zs, model_fn, **sample_model_kwargs)[-1]
                    dist.barrier()

                    if use_cfg: #remove null samples
                        samples, _ = samples.chunk(2, dim=0)
                    samples = vae.decode(samples / 0.18215).sample
                    out_samples = torch.zeros((args.global_batch_size, 3, args.image_size, args.image_size), device=device)
                    dist.all_gather_into_tensor(out_samples, samples)

                if args.wandb:
                    wandb_utils.log_image(out_samples, train_steps)
                logging.info("Generating EMA samples done.")

    model.eval()  # important! This disables randomized embedding dropout
    # do any sampling/FID calculation/etc. with ema (or model) in eval mode ...

    logger.info("Done!")
    cleanup()


if __name__ == "__main__":
    # Default args here will train SiT-XL/2 with the hyperparameters we used in our paper (except training iters).
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, required=True)
    parser.add_argument("--results-dir", type=str, default="results")
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-XL/2")
    parser.add_argument("--image-size", type=int, choices=[32, 256, 512], default=256)
    parser.add_argument("--num-classes", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--vae", type=str, choices=["ema", "mse"], default="ema")  # Choice doesn't affect training
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=50_000)
    parser.add_argument("--sample-every", type=int, default=10_000)
    parser.add_argument("--preview-every", type=int, default=0)
    parser.add_argument("--preview-count", type=int, default=8)
    parser.add_argument("--cfg-scale", type=float, default=4.0)
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Optional path to a custom SiT checkpoint")

    parse_backbone_args(parser)
    parse_transport_args(parser)
    args = parser.parse_args()
    main(args)
