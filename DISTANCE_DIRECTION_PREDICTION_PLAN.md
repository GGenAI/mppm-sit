# Distance + Direction Prediction Plan

## Goal

Add an MPPM-inspired projection prediction mode to the existing SiT transport/diffusion stack, while making the backbone pluggable:

- **SiT backbone on ImageNet**: train and predict in VAE latent tensor space.
- **UNet backbone on CIFAR**: train and predict directly in image/pixel tensor space.

The model should learn a scalar distance-to-projection target and a direct direction field toward that target. The representation space is dataset dependent, but the transport engine, prediction contract, and loss dispatch should be shared.

The projection update is represented as:

```text
target vector = distance * direction
```

The direction used during training and the direction used during inference should be configurable independently:

```text
training direction:  predicted direction | distance-gradient direction | both
inference direction: predicted direction | distance-gradient direction
```

This plan covers the logical API/model changes, the backbone interface, the shared MPPM-style training loss, and ODE projection sampling. Loss weights, distance positivity/scale calibration, and projection step size are exposed as CLI flags.

## Implementation Status (2026-05-05)

All direct projection phases in this plan are implemented in this checkout for the shared ODE projection path.

Implemented:

- Shared MPPM helper package `mppm/` with output parsing, direction normalization, target construction, dummy-time creation, distance parameterization/scaling, projection-vector construction, and distance/direction/shift loss.
- `ModelType.DISTANCE_DIRECTION` in the SiT transport layer, with a training-loss branch that runs before the standard tensor shape assertion.
- Constant dummy timestep conditioning for MPPM mode via `--mppm-dummy-t`.
- Training support for `train_direction_source="prediction"`, `"distance_gradient"`, and `"both"`. Gradient-derived direction mode uses second-order gradients by design.
- Optional distance positivity and scale calibration through `--distance-parameterization {none,softplus}` and `--distance-scale`.
- Optional clean-target boundary loss through `--lambda-boundary`.
- ODE projection sampling for `sample_direction_source="prediction"` and `"distance_gradient"`, with `--mppm-alpha` as the projection drift/update scale.
- Scoped gradient-enabled sampling for `sample_direction_source="distance_gradient"` even when the outer sampling script runs under no-grad mode.
- Explicit SDE/likelihood guards for distance/direction mode. The plan does not define a valid distance/direction-to-score conversion, so these paths fail clearly instead of silently using an invalid score.
- SiT `output_mode="distance_direction"` with `(direction, distance)` or distance-only outputs, while preserving standard `learn_sigma` behavior.
- SiT distance/direction classifier-free guidance for direct prediction sampling, guiding the direction tuple output while leaving distance unguided.
- Continuous UNet `output_mode="distance_direction"` with data-channel-aware output splitting.
- Optional class-conditional CIFAR through `--cifar-class-conditional`, including UNet adapter label plumbing and direction-only CFG for class-conditional distance/direction outputs.
- Package-relative UNet imports under `UNet/` to avoid the `models` module-name collision with `SiT/models.py`.
- Shared backbone/data CLI flags for `--backbone`, `--dataset`, `--representation`, and `--unet-arch`.
- CIFAR10 pixel-space training path through `SiT/train.py`, without VAE loading or VAE encoding.
- CIFAR pixel-space sampling path through `SiT/sample.py` and `SiT/sample_ddp.py`, saving normalized image tensors directly without loading a VAE.
- Projection previews during CIFAR pixel training through `--preview-every` and `--preview-count`.
- Checkpoint argument validation for backbone, dataset, representation, prediction mode, `direction_head`, `distance_parameterization`, `distance_scale`, and CIFAR class-conditioning.
- Focused tests for helpers, SiT output mode, UNet output mode, CFG tuple handling, transport loss dispatch, ODE sampler conversion, gradient-source sampling, and previews.

Current validation:

```bash
/home/sz_dev/mppm-sit/.venv/bin/python -m unittest discover -s tests -v
/home/sz_dev/mppm-sit/.venv/bin/python -m py_compile \
  SiT/sample.py SiT/sample_ddp.py SiT/train.py \
  SiT/transport/transport.py SiT/transport/__init__.py \
  mppm/backbones.py mppm/distance_direction.py mppm/visualization.py SiT/models.py
/home/sz_dev/mppm-sit/.venv/bin/python -m compileall mppm SiT UNet tests
/home/sz_dev/mppm-sit/.venv/bin/python /home/sz_dev/mppm-sit/SiT/sample.py ODE \
  --ckpt /data/cloudnn/ShaiZucker/mppm-dist-data/tmp/dd_cifar_unet_smoke.pt \
  --backbone unet \
  --dataset cifar10 \
  --representation pixel \
  --image-size 32 \
  --prediction distance_direction \
  --cfg-scale 1.0 \
  --sample-batch-size 1 \
  --num-sampling-steps 2 \
  --sampling-method Euler
```

ODE sampler smoke tests were also run for direct predicted direction and distance-gradient direction.

Ready CIFAR training experiment:

```bash
cd /home/sz_dev/mppm-sit/SiT
torchrun --standalone --nnodes=1 --nproc_per_node=1 train.py \
  --backbone unet \
  --dataset cifar10 \
  --representation pixel \
  --unet-arch cifar10 \
  --image-size 32 \
  --data-path /data/cloudnn/ShaiZucker/mppm-dist-data/cifar10 \
  --results-dir /data/cloudnn/ShaiZucker/mppm-dist-data/results \
  --prediction distance_direction \
  --direction-head \
  --train-direction-source prediction \
  --sample-direction-source prediction \
  --mppm-dummy-t 0.0 \
  --mppm-alpha 1.0 \
  --distance-parameterization none \
  --distance-scale 1.0 \
  --global-batch-size 128 \
  --num-workers 4 \
  --preview-every 1000 \
  --preview-count 8
```

## Following The CIFAR Experiment

Use the rank-0 projection preview grids as the main visual signal during CIFAR distance/direction training.

Enable previews with:

```bash
--preview-every 1000 \
--preview-count 8
```

Preview PNGs are written under:

```text
<results-dir>/<experiment>/previews/projection_preview_<step>.png
```

Each preview image is a three-row grid:

```text
row 1: xt       interpolated/noisy input sampled by the transport path
row 2: x_shift  one predicted projection update, xt + d_pred * direction
row 3: x1       clean CIFAR target
```

Healthy early progress means `x_shift` becomes less noise-like than `xt` and begins moving toward the structure and color distribution of `x1`. If `x_shift` stays identical to `xt`, explodes/saturates, or collapses to a constant color while scalar loss improves, inspect `distance_scale`, `distance_parameterization`, `mppm_alpha`, and the balance between `lambda_dist`, `lambda_dir`, and `lambda_shift`.

Loss logs remain the numerical tracking path. For CIFAR/DD, projection previews are the first visual tracking path; full generation grids should be produced from checkpoints with `sample.py ODE` after training has made visible progress.

After a checkpoint exists, CIFAR ODE sampling can run with:

```bash
cd /home/sz_dev/mppm-sit/SiT
python sample.py ODE \
  --ckpt /data/cloudnn/ShaiZucker/mppm-dist-data/results/<experiment>/checkpoints/<step>.pt \
  --backbone unet \
  --dataset cifar10 \
  --representation pixel \
  --image-size 32 \
  --prediction distance_direction \
  --cfg-scale 1.0 \
  --sampling-method Euler \
  --num-sampling-steps 50
```

Explicit non-goal still guarded:

- Distance/direction SDE and likelihood sampling, because this plan does not define a mathematically valid distance/direction-to-score conversion.

## Scope: MPPM, Not LMPPM

This plan should not implement the full LMPPM method from the paper.

In particular, do not add:

- a trainable encoder `F`
- a trainable decoder/generator `G`
- a separate learned distance network `D_S`
- latent kernel density estimation
- `z_bar` / `G_bar` inference terms
- the full LMPPM composite autoencoder loss

The only idea being borrowed from MPPM is the projection decomposition:

```text
projection vector = distance to target * direction toward target
```

For SiT/ImageNet runs, training already happens in VAE latent tensor space. That does not mean we are implementing LMPPM. The VAE is fixed infrastructure, and the backbone still learns a transport/projection field.

For UNet/CIFAR runs, training happens directly in image/pixel tensor space. There is no trainable encoder or decoder in the MPPM sense. The same projection decomposition is applied to CIFAR tensors instead of ImageNet latents.

## Shared Representation Contract

Use the same notation for both backbones:

```text
x0: noise sample in the active representation space
x1: clean data sample in the active representation space
xt: interpolated sample along the path from x0 to x1
```

The active representation space is:

| Backbone | Dataset | Representation | Typical channels |
| --- | --- | --- | --- |
| SiT | ImageNet | VAE latent tensor | `C = 4` |
| UNet | CIFAR | image/pixel tensor | `C = 3` |

The shared transport/loss code should not depend on whether `xt` is a VAE latent or a pixel image. Representation-specific code prepares `x1`; backbone-specific code produces the shared output contract:

```text
direction/vector field: [B, C, H, W]
distance/scalar field: [B, 1, H, W]
```

## What Is Shared

Use the existing SiT transport/diffusion code as the shared engine. The UNet should plug into that engine as an alternative backbone, instead of getting a separate diffusion/training stack.

Shared across SiT/ImageNet and UNet/CIFAR:

- SiT training loop shell, after adding dataset/representation adapters
- `Transport` path sampling and loss dispatch
- model prediction type selection through `ModelType`
- distance/direction output parsing from either `(direction, distance)` or `[B, C + 1, H, W]`
- direction normalization
- target construction from `xt` and `x1`
- distance, direction, and shift losses
- dummy-time helper logic
- checkpoint/config naming for prediction mode and loss weights
- SiT sampling script interface once distance/direction sampler conversion exists

Still dataset/representation specific:

- ImageNet `ImageFolder` loading
- CIFAR image loading
- SiT/ImageNet VAE encode/decode pipeline
- UNet/CIFAR pixel-space preprocessing and deprocessing
- label conventions, including SiT classifier-free guidance labels

Still backbone specific:

- SiT patchify/unpatchify and transformer blocks
- UNet convolutional architecture code
- the wrapper that adapts `UNetModel.forward(x, timesteps, extra)` to the SiT-style backbone call

The intended code shape is:

```text
mppm/
  __init__.py
  distance_direction.py
  backbones.py
```

`mppm/distance_direction.py` should provide functions such as:

```python
parse_distance_direction_output(...)
normalize_direction(...)
make_projection_targets(...)
distance_direction_loss(...)
make_dummy_t(...)
```

`mppm/backbones.py` should provide:

```python
UNetBackboneAdapter
build_backbone(...)
```

The SiT transport engine then calls the shared helper regardless of backbone:

```text
SiT/transport/transport.py calls the shared loss on ImageNet VAE latents or CIFAR pixels.
```

Do not make UNet depend on SiT transformer internals. The sharing boundary is the backbone call interface: a model receives `(x, t, labels/extra)` and returns distance/direction predictions.

## Backbone Selection

Backbone selection should happen in the shared SiT training/sampling entrypoints through an explicit backbone flag.

Add:

```text
--backbone sit | unet
```

The entrypoint uses this flag to build a backbone through a model factory. The shared distance/direction helper still must not inspect the model class, file path, dataset name, or tensor shape to decide whether it is handling SiT or UNet. It should only receive:

```python
model_output
xt
x1
in_channels
direction_head
loss weights
```

The training/sampling engine is shared, but backbone construction and representation preparation are explicit:

SiT backbone:

```python
model = SiT_models[args.model](
    input_size=latent_size,
    num_classes=args.num_classes,
    output_mode="distance_direction" if args.prediction == "distance_direction" else "standard",
    direction_head=args.direction_head,
)
```

UNet backbone:

```python
unet = UNetModel(
    **cifar_config,
    output_mode="distance_direction" if args.prediction == "distance_direction" else "standard",
    direction_head=args.direction_head,
    ignore_time=True,
)
model = UNetBackboneAdapter(unet)
```

The `UNetBackboneAdapter` wrapper adapts UNet to the SiT-style backbone call interface:

```python
class UNetBackboneAdapter(nn.Module):
    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x, t, y=None):
        extra = {}
        if y is not None:
            extra["label"] = y
        return self.unet(x, t, extra)
```

This lets `Transport.training_losses()` call both backbones the same way:

```python
model_output = model(xt, t_model, **model_kwargs)
```

For unconditional CIFAR, `model_kwargs` can be empty. For class-conditional CIFAR, pass labels through the same `y` keyword and let the wrapper translate it to UNet's `extra["label"]`.

In this checkout, the relevant code lives in:

| Area | Existing files |
| --- | --- |
| SiT model | `SiT/models.py` |
| SiT transport/loss/sampler | `SiT/transport/transport.py`, `SiT/transport/__init__.py`, `SiT/transport/path.py` |
| SiT CLI/training/sampling | `SiT/train_utils.py`, `SiT/train.py`, `SiT/sample.py`, `SiT/sample_ddp.py` |
| UNet model/configs | `UNet/models/unet.py`, `UNet/models/model_configs.py`, `UNet/models/discrete_unet.py` |

There is no `unet_lipman_2024/` tree in this repository. The Lipman UNet sources are under `UNet/`.

## Current Transport Setup

The SiT tree currently has one configurable `Transport` abstraction:

- `ModelType.NOISE`
- `ModelType.SCORE`
- `ModelType.VELOCITY`

It supports these path/interpolant types:

- `PathType.LINEAR`, implemented by `ICPlan`
- `PathType.GVP`, implemented by `GVPCPlan`
- `PathType.VP`, implemented by `VPCPlan`

The default training setup is:

```text
Linear path + velocity prediction + no loss weighting
```

Sampling supports ODE and SDE. DDIM is not currently implemented as a named sampler.

The UNet tree in this checkout contains model definitions and configs only. It does not currently include a CIFAR training script. Instead of adding a separate UNet diffusion trainer, extend the SiT training/sampling entrypoints so the existing transport engine can use either a SiT backbone or a UNet backbone.

Put the shared loss/output helpers and backbone wrappers somewhere importable from the SiT entrypoints, for example a small root-level package such as `mppm/`. Because `pyproject.toml` currently has `package = false` and the copied code trees use local import styles, also make the import path explicit. The README examples run SiT scripts from inside `SiT/`, so a root-level helper will require one of:

```bash
PYTHONPATH=/home/sz_dev/mppm-sit:$PYTHONPATH
```

or a small local shim inside `SiT/`. Do not assume a root-level helper is automatically importable when running `python train.py` from `SiT/`.

The UNet files also use local imports such as `from models.unet import UNetModel`, while the SiT tree has `SiT/models.py`. That creates a real module-name collision if `SiT/train.py` tries to import UNet code by simply adding `UNet/` to `PYTHONPATH`: Python may resolve `models` to `SiT/models.py`, which is a module, not the UNet `models` package.

Do not rely on raw `PYTHONPATH` ordering for this. This is a prerequisite for any shared backbone factory that imports UNet from the SiT entrypoints. For the first implementation, use the package-relative import strategy:

- Make `UNet/` and `UNet/models/` importable packages by adding `__init__.py` files.
- Change UNet local imports to package-relative imports, for example `from .unet import UNetModel`, `from .nn import ...`, and `from .discrete_unet import DiscreteUNetModel`.
- Import UNet through a non-conflicting package name from SiT entrypoints.

Only use a controlled `importlib` loader in `mppm/backbones.py` as a fallback if the package-relative refactor proves impossible. Do not leave the first implementation dependent on raw `PYTHONPATH` ordering.

After that, the SiT entrypoint should import UNet through a non-conflicting name such as:

```python
from UNet.models.unet import UNetModel
from UNet.models.model_configs import MODEL_CONFIGS
```

## Proposed New Prediction Type

Add a new model prediction type:

```python
ModelType.DISTANCE_DIRECTION
```

Expose it from the CLI as:

```bash
--prediction distance_direction
```

This should be treated as a new prediction parameterization, parallel to `velocity`, `score`, and `noise`.

Within this prediction type, separate the model heads from the direction source used during training and inference:

```text
direction_head = true | false
train_direction_source = "prediction" | "distance_gradient" | "both"
sample_direction_source = "prediction" | "distance_gradient"
```

- `direction_head`: whether the backbone directly outputs a direction field in addition to distance.
- `prediction`: use the directly predicted direction field.
- `distance_gradient`: compute direction as the normalized negative gradient of the predicted distance with respect to the active input tensor.
- `both`: train both the direct direction head and the distance-gradient direction.

Training and inference do not have to use the same direction source. For example, training can supervise a direct direction head while inference can later test the distance-gradient direction. The distance-gradient option is closer to the paper's original MPPM formulation.

Compatibility rules:

- `train_direction_source="prediction"` requires `direction_head=true`.
- `train_direction_source="both"` requires `direction_head=true`.
- `sample_direction_source="prediction"` requires `direction_head=true`.
- `sample_direction_source="distance_gradient"` can be used with or without a direction head.

Recommended first experiment:

```text
direction_head = true
train_direction_source = "prediction"
sample_direction_source = "prediction"
```

The recommended first experiment still uses the direct direction head because it is cheaper and easier to debug.

Then test:

```text
sample_direction_source = "distance_gradient"
```

after confirming that the learned distance field has useful gradients.

Gradient-based training is implemented. If `dir_from_gradient` is used inside `L_dir` or `L_shift`, backpropagation requires second-order gradients through the backbone because the loss depends on the input-gradient of the predicted distance. This can be expensive in memory and compute, so use it deliberately.

## CLI Contract

Use the SiT training/sampling entrypoints as the shared diffusion engine and expose the backbone through CLI flags. SiT already has transport parser helpers in `SiT/train_utils.py`; extend those rather than creating a separate UNet CLI.

Backbone/data flags:

```bash
--backbone sit
--dataset imagenet
--representation latent
```

or:

```bash
--backbone unet
--dataset cifar10
--representation pixel
```

First implementation should support these valid combinations:

```text
--backbone sit  --dataset imagenet --representation latent
--backbone unet --dataset cifar10  --representation pixel
```

Core flag:

```bash
--prediction distance_direction
```

Distance/direction flags:

```bash
--direction-head / --no-direction-head
--train-direction-source prediction
--sample-direction-source prediction
--mppm-dummy-t 0.0
--mppm-alpha 1.0
--lambda-dist 1.0
--lambda-dir 1.0
--lambda-shift 1.0
--lambda-boundary 0.0
--distance-parameterization none
--distance-scale 1.0
--distance-gradient-reduction sum
--preview-every 0
--preview-count 8
--cifar-class-conditional
```

Allowed choices:

```text
--train-direction-source:  prediction | distance_gradient | both
--sample-direction-source: prediction | distance_gradient
```

Compatibility constraints:

```text
train_direction_source=prediction requires --direction-head
train_direction_source=both requires --direction-head
sample_direction_source=prediction requires --direction-head
sample_direction_source=distance_gradient may be used with or without --direction-head
```

SiT/ImageNet example:

```bash
cd SiT
PYTHONPATH=/home/sz_dev/mppm-sit:$PYTHONPATH \
torchrun --nnodes=1 --nproc_per_node=N train.py \
  --backbone sit \
  --dataset imagenet \
  --representation latent \
  --model SiT-XL/2 \
  --data-path /path/to/imagenet/train \
  --prediction distance_direction \
  --direction-head \
  --train-direction-source prediction \
  --sample-direction-source prediction \
  --mppm-dummy-t 0.0
```

UNet/CIFAR example through the same SiT transport engine:

```bash
cd SiT
PYTHONPATH=/home/sz_dev/mppm-sit:$PYTHONPATH \
torchrun --standalone --nnodes=1 --nproc_per_node=N train.py \
  --backbone unet \
  --dataset cifar10 \
  --representation pixel \
  --unet-arch cifar10 \
  --image-size 32 \
  --data-path /path/to/cifar \
  --prediction distance_direction \
  --direction-head \
  --train-direction-source prediction \
  --mppm-dummy-t 0.0
```

Use `torchrun` unless `SiT/train.py` is also refactored to support a non-DDP single-process mode. The current script initializes `torch.distributed` unconditionally.

Sampling CLI behavior:

```text
SiT/sample.py and SiT/sample_ddp.py parse --backbone and --prediction distance_direction.
ODE sampling is implemented for predicted-direction and distance-gradient directions.
SDE and likelihood sampling stay guarded because the plan does not define a score conversion.
```

Parser changes needed in `SiT/sample.py` and `SiT/sample_ddp.py`:

- Keep `--model` choices for SiT backbones.
- Add `--unet-arch` for UNet backbones.
- Allow `--image-size 32` for CIFAR pixel-space sampling.
- Build initial noise with representation-specific shape:
  - ImageNet latent: `[B, 4, image_size / 8, image_size / 8]`
  - CIFAR pixel: `[B, 3, 32, 32]`
- Load/decode with the VAE only for `representation=latent`.

Checkpoint/config behavior:

- Save the selected distance/direction CLI values in checkpoints.
- Require the same model-output flags when loading a checkpoint for sampling.
- Do not infer distance/direction mode from tensor shape alone.
- Update sampling checkpoint loading to handle both pretrained raw weight dictionaries and `train.py` checkpoint dictionaries. Training checkpoints are saved as `{"model": ..., "ema": ..., "opt": ..., "args": ...}`, while current standalone sampling code assumes `find_model()` returns a raw model `state_dict`.
- Fix the existing resume ordering bug in `SiT/train.py`: create the optimizer before calling `opt.load_state_dict(state_dict["opt"])`, or move optimizer-state loading until after optimizer construction.

Parser changes needed in `SiT/train.py`:

- `--model` is currently restricted to `SiT_models.keys()`. Keep it for `--backbone sit`.
- Add `--unet-arch`, with first supported value `cifar10`, for `--backbone unet`.
- `--image-size` is currently restricted to `[256, 512]`. Allow `32` when `--dataset cifar10`.
- `--num-classes` defaults to `1000` for ImageNet. Do not pass that default into the CIFAR UNet config. For the first unconditional CIFAR run, keep `UNetModel.num_classes=None` from the `"cifar10"` config and use empty `model_kwargs = {}`.
- For class-conditional CIFAR, pass `--cifar-class-conditional`; the UNet config sets `num_classes=10`. Do not represent unconditional CIFAR by trying to pass the string `"None"` through an integer `--num-classes` argument.

## Output Contract

Use the existing spatial grid. For SiT, this means use the existing patch grid and do not add an extra patch. For UNet, this means use the existing convolutional output grid and only change the number of output channels.

If `direction_head=true`, the output is:

```text
direction/vector field: [B, C, H, W]
distance/scalar field: [B, 1, H, W]
combined output:        [B, C + 1, H, W]
```

For the SiT/ImageNet latent setup with `in_channels=4`, this means:

```text
[B, 5, H, W] = 4 vector channels + 1 scalar channel
```

For the UNet/CIFAR pixel setup with `in_channels=3`, this means:

```text
[B, 4, H, W] = 3 vector channels + 1 scalar channel
```

For SiT, the number of patches stays the same:

```text
num_patches = (H / patch_size) * (W / patch_size)
```

Only the payload predicted inside each output patch changes.

Example with `patch_size=2`:

```text
current velocity output:       2 * 2 * 4 = 16 values per patch
distance_direction output:     2 * 2 * 5 = 20 values per patch
```

If `direction_head=false`, the model only outputs the scalar distance field:

```text
distance/scalar field: [B, 1, H, W]
```

In that case, the only available direction source is autograd:

```text
direction = - normalize(grad_x distance)
```

For the distance-gradient source, define exactly which scalar is differentiated. The paper's MPPM distance `D_M(x)` is one scalar per point. If this implementation keeps a spatial distance field `[B, 1, H, W]`, the gradient direction needs a reduction such as `sum(d_pred)` or `mean(d_pred)` before autograd, or a later redesign to predict a global distance `[B, 1, 1, 1]` for gradient mode.

Phase 1 commits to:

```text
distance target/prediction: [B, 1, H, W]
direct direction normalization: channel-norm at each spatial position
```

The global-distance design and alternative direction normalizations are phase-2 ablations, not blockers for the first direct-direction implementation.

## Backbone Model Changes

The shared training code should consume a normalized model output object or tuple:

```python
dir_pred, d_pred = parse_distance_direction_output(
    model_output,
    in_channels=C,
    direction_head=direction_head,
)
```

Backbones may internally return a tuple `(dir_pred, d_pred)` or return one `[B, C + 1, H, W]` tensor that is split by a small adapter. Prefer using one adapter/helper so the loss code is identical for SiT and UNet.

The existing SiT transport code expects tensors in `NCHW` layout. Keep the shared helpers in `NCHW` and use `mean_flat`-style reductions over all non-batch dimensions.

### SiT Model Changes

Add an explicit model output mode to `SiT/models.py` instead of reusing `learn_sigma`.

Suggested constructor argument:

```python
output_mode="standard"
direction_head=True
```

Supported values:

```text
standard
distance_direction
```

Logical behavior:

```python
if output_mode == "distance_direction":
    if direction_head:
        self.out_channels = in_channels + 1
    else:
        self.out_channels = 1
else:
    self.out_channels = in_channels * 2 if learn_sigma else in_channels
```

Store these flags on the model:

```python
self.output_mode = output_mode
self.direction_head = direction_head
```

In distance/direction mode, bypass the current `learn_sigma` chunking in `SiT.forward()`. The current code does:

```python
if self.learn_sigma:
    x, _ = x.chunk(2, dim=1)
```

That behavior is only for standard velocity/noise/score outputs and would incorrectly drop the distance channel in distance/direction mode.

If `direction_head=true`, in `SiT.forward()`, after `unpatchify()`:

```python
out = self.unpatchify(x)

if self.output_mode == "distance_direction":
    vector = out[:, :self.in_channels]
    distance = out[:, self.in_channels:]
    return vector, distance
```

If `direction_head=false`, return only:

```python
distance = self.unpatchify(x)
return distance
```

For the standard path, preserve the existing tensor return behavior.

SiT/ImageNet settings:

```text
dataset = ImageNet
representation = VAE latents
in_channels = 4
out_channels = 5 when direction_head=true
out_channels = 1 when direction_head=false
```

The patch grid is unchanged. Only the per-patch payload changes.

### UNet Model Changes

Add the same logical output mode to `UNet/models/unet.py`. `UNetModel` is a dataclass, so add fields such as:

```python
output_mode: str = "standard"
direction_head: bool = True
```

The existing UNet already ends with a convolutional output layer:

```python
self.out = nn.Sequential(
    normalization(ch),
    nn.SiLU(),
    zero_module(conv_nd(self.dims, input_ch, self.out_channels, 3, padding=1)),
)
```

For `output_mode="distance_direction"`:

```python
data_channels = in_channels

if output_mode == "distance_direction":
    if direction_head:
        self.out_channels = data_channels + 1
    else:
        self.out_channels = 1
```

Store the original data channel count before any input-channel expansion:

```python
self.data_channels = self.in_channels

if self.with_fourier_features:
    self.in_channels += 12
```

This matters because `UNetModel.__post_init__()` currently mutates `self.in_channels` when `with_fourier_features=true`. The distance/direction split must use the data channels (`3` for CIFAR), not the expanded model input channels.

If `direction_head=true`, after the final output convolution:

```python
out = self.out(h)
vector = out[:, :self.data_channels]
distance = out[:, self.data_channels:]
return vector, distance
```

If `direction_head=false`, return only:

```python
distance = self.out(h)
return distance
```

UNet/CIFAR settings:

```text
dataset = CIFAR
representation = image/pixel tensors
in_channels = 3
out_channels = 4 when direction_head=true
out_channels = 1 when direction_head=false
```

Prefer adding these values from the shared backbone factory before calling `UNetModel(**config)`:

```python
"output_mode": "distance_direction",
"direction_head": True,
"ignore_time": True,
```

Do this with a copied config object:

```python
unet_config = dict(MODEL_CONFIGS[args.unet_arch])
unet_config.update(
    output_mode=output_mode,
    direction_head=args.direction_head,
    ignore_time=True,
)
```

Do not mutate `MODEL_CONFIGS["cifar10"]` in place and do not bake distance/direction defaults into the normal `"cifar10"` config unless a separate dedicated config name is added. Plain `UNetModel(**MODEL_CONFIGS["cifar10"])` should keep its existing standard-output behavior.

For discrete or embedded UNet variants, do not apply this output contract to token logits directly. Use it first for the continuous CIFAR image UNet. If a discrete CIFAR model is added later, it needs a separate design because logits over a vocabulary are not a projection vector in pixel space.

## MPPM Loss Applied To The Active Representation

Important distinction: use the paper's MPPM loss structure, but evaluate it in the active representation space for the selected backbone. Do not use the paper's LMPPM loss.

In other words:

```text
MPPM:  x -> x_star through distance + direction/projection consistency
here:  xt -> x1     through distance + direction/projection consistency
```

The tensor `xt` plays the role of the ambient MPPM point `x`, and the clean tensor `x1` plays the role of the MPPM projection target `x_star`.

For SiT/ImageNet, `xt` and `x1` are VAE latents. For UNet/CIFAR, `xt` and `x1` are image/pixel tensors.

Original ambient MPPM loss terms:

```text
L1 = lambda_1 * sum_{x_i not in M} (D_M(x_i) - ||x_i - x_i^*||)^2
L2 = lambda_2 * sum_{x_i in M} ||x_i_clean - G(F(x_i_clean))||^2
L3 = lambda_3 * sum_{x_i in M} |D_M(x_i)|^2
L4 = lambda_4 * sum_{x_i in R^D} (D_M(x_i) - |D_M(x_i)|)^2
L5 = lambda_5 * sum_{x_i in R^D} ||x_i_shift - x_i^*||^2
```

with:

```text
x_i_shift = x_i - D_M(x_i) * normalized_gradient(D_M(x_i))
x_i^* = G(F(x_i))
```

Equivalent in this shared training setup:

```text
ambient MPPM x_i      -> xt
ambient MPPM x_i^*    -> clean target x1
D_M(x_i)              -> d_pred
projection direction  -> direction
projection shift      -> x_shift = xt + d_pred * direction
```

Original loss vs. shared representation equivalent:

<table>
<thead>
<tr>
<th>Original MPPM loss</th>
<th>Shared equivalent</th>
<th>Status</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>L1 = lambda_1 * sum (D_M(x_i) - ||x_i - x_i^*||)^2</code></td>
<td><code>L_dist = lambda_dist * ||d_pred - d_target||^2</code><br><code>d_target = ||x1 - xt||</code></td>
<td>Implemented.</td>
</tr>
<tr>
<td><code>L2 = lambda_2 * sum ||x_i_clean - G(F(x_i_clean))||^2</code></td>
<td>No transport/projection loss.</td>
<td>Omit. SiT uses a fixed VAE and UNet/CIFAR uses no encoder or decoder.</td>
</tr>
<tr>
<td><code>L3 = lambda_3 * sum |D_M(x_i)|^2</code> for <code>x_i in M</code></td>
<td><code>L_boundary = lambda_boundary * ||d_pred(x1)||^2</code></td>
<td>Implemented as an optional extra model call, enabled when <code>lambda_boundary != 0</code>.</td>
</tr>
<tr>
<td><code>L4 = lambda_4 * sum (D_M(x_i) - |D_M(x_i)|)^2</code></td>
<td>No explicit extra loss.</td>
<td>Handled by optional distance parameterization such as <code>softplus</code> plus <code>distance_scale</code>.</td>
</tr>
<tr>
<td><code>L5 = lambda_5 * sum ||x_i_shift - x_i^*||^2</code></td>
<td><code>L_shift = lambda_shift * ||x_shift - x1||^2</code><br><code>x_shift = xt + d_pred * direction</code></td>
<td>Implemented.</td>
</tr>
<tr>
<td>No separate original MPPM term. Direction comes from <code>-grad D_M</code>.</td>
<td><code>L_dir = lambda_dir * ||direction - dir_target||^2</code><br><code>dir_target = normalize(x1 - xt)</code></td>
<td>Implemented for direct direction, distance-gradient direction, and both.</td>
</tr>
</tbody>
</table>

Additional direct-direction supervision used here:

```text
L_dir = ||direction - normalize(x1 - xt)||^2
```

This term is not a separate original MPPM term because ambient MPPM derives direction from the distance gradient. It is added here when `train_direction_source="prediction"` so the direct direction head has an explicit target.

Given the existing transport training variables:

```text
x0: noise sample in the active representation space
x1: clean data sample in the active representation space
xt: interpolated sample along the path
```

define the projection residual:

```python
r = x1 - xt
```

Then define MPPM-style targets:

```python
d_target = torch.linalg.vector_norm(r, dim=1, keepdim=True)
dir_target = r / (d_target + eps)
```

Use channel-wise spatial targets:

```text
r:          [B, C, H, W]
d_target:   [B, 1, H, W]
dir_target: [B, C, H, W]
```

If `direction_head=true`, the model output contract is:

```python
t_model = torch.full_like(t, mppm_dummy_t)
dir_pred, d_pred = parse_distance_direction_output(
    model(xt, t_model, **model_kwargs),
    in_channels=xt.shape[1],
    direction_head=True,
)
```

If `direction_head=false`, the model output contract is:

```python
t_model = torch.full_like(t, mppm_dummy_t)
d_pred = parse_distance_direction_output(
    model(xt, t_model, **model_kwargs),
    in_channels=xt.shape[1],
    direction_head=False,
)
```

Use the backbone wrapper/factory so the shared loss can call both backbones through the same SiT-style interface:

```python
model_output = model(xt, t_model, **model_kwargs)
```

This matters because the current repo has different raw signatures: `SiT.forward(x, t, y)` receives labels as keyword arguments through `model_kwargs`, while `UNetModel.forward(x, timesteps, extra)` expects the `extra` mapping as the third positional argument. The `UNetBackboneAdapter` wrapper should hide that difference from `Transport.training_losses()`.

The training direction is selected independently from the inference direction:

```python
dir_from_prediction = normalize(dir_pred)  # only if direction_head=true
dir_from_gradient = -normalize(grad_xt scalar_distance(d_pred))
```

Use `dir_from_prediction` when `train_direction_source` is `"prediction"`, use `dir_from_gradient` when it is `"distance_gradient"`, and use both when it is `"both"`.

The implementation supports:

```text
train_direction_source = "prediction"
train_direction_source = "distance_gradient"
train_direction_source = "both"
```

`prediction` uses ordinary first-order backpropagation. `distance_gradient` and `both` require second-order gradients.

This matches the MPPM idea:

```text
projection direction = - normalized_gradient(D_M(x))
```

For whichever training direction source is active, use:

```text
L_dist  = || d_pred - d_target ||^2
L_dir   = || direction - dir_target ||^2
L_shift = || xt + d_pred * direction - x1 ||^2
```

and the combined loss is:

```text
L = lambda_dist  * L_dist
  + lambda_dir   * L_dir
  + lambda_shift * L_shift
```

This is the transport/projection analogue of the MPPM relation:

```text
x_shift = x - D_M(x) * normalized_gradient(D_M(x))
x_shift approx x_star
```

Here the sign is positive because `dir_pred` is defined as the direction from `xt` toward `x1`:

```text
x_shift = xt + distance * direction
```

If `train_direction_source="both"`, compute separate direction/shift terms for the direct prediction direction and the distance-gradient direction, then weight them separately.

This `"both"` mode is implemented and has the same second-order-gradient cost as distance-gradient training.

Optional MPPM boundary term:

```text
L_boundary = || d_pred(x1) ||^2
```

This requires an extra model call at the clean target point and is enabled with `--lambda-boundary`.

Do not add LMPPM-specific losses such as:

- nearest-neighbor targets in a latent set `S`
- `z_i^*`
- `z_shift`
- `G(z_shift)`
- kernel-density consistency
- autoencoder reconstruction of `G(z)`

Those belong to the paper's LMPPM section, not to this transport/projection loss.

## Step Size

The MPPM paper uses step-size hyperparameters in the inference/update rule. The network does not predict them.

For the pure distance projection update:

```text
x^{n+1} = x^n - alpha * D_M(x^n) * normalized_gradient(D_M(x^n))
```

For the probability-aware MPPM update:

```text
x^{n+1} = (1 - beta) * x^n
        + beta * G_bar(x^n)
        - alpha * D_M(x^n) * normalized_gradient(D_M(x^n))
```

with:

```text
0 < alpha, beta
alpha + beta < 1
```

For this shared adaptation, keep `alpha` as a sampler/update hyperparameter:

```text
x_next = xt + alpha * d_pred * direction
```

or, when using `sample_direction_source="distance_gradient"`:

```text
x_next = xt - alpha * d_pred * normalize(grad_xt d_pred)
```

Do not make `alpha` part of the model output in the first implementation.

## Time Conditioning

The current transport-style training code samples a timestamp `t` and passes it into the model:

```text
model(xt, t, **model_kwargs)
```

For MPPM mode, separate two uses of `t`:

1. Use `t` to construct training samples `xt` along the existing transport path.
2. Do not pass `t` as model conditioning.

The MPPM paper's distance function is time/noise-condition free:

```text
D_M = D_M(x)
```

Therefore, for MPPM mode:

```text
time_conditioning = false
```

This is required, not just preferred. Training still samples `t` to create different corrupted/interpolated tensors `xt`, but the model predicts distance/direction from `xt` itself, without seeing `t`.

Implementation choice for the first version:

```text
use a constant dummy timestep
default: mppm_dummy_t = 0.0
```

That means:

```python
t_model = torch.full_like(t, mppm_dummy_t)
model_output = model(xt, t_model, **model_kwargs)
```

Do not pass the sampled transport time `t` to the model in MPPM mode.

This keeps the existing backbone call signatures unchanged while still satisfying the MPPM requirement that the model is not time-conditioned. The dummy value can remain configurable for ablations, but because it is constant it carries no per-sample time information.

Backbone-specific notes:

- SiT should receive the dummy timestep through its existing timestep embedder.
- UNet should either use `ignore_time=True` or receive the same dummy timestep. Prefer `ignore_time=True` for CIFAR MPPM runs if the existing config already supports it.

A time-conditioned version can be run as a non-MPPM ablation, but it should not be called MPPM.

## Forward With CFG

SiT's `forward_with_cfg()` currently assumes the model returns one tensor. UNet/CIFAR may not use CFG in the same way, but any wrapper that assumes a tensor return must be updated if it calls a distance/direction model.

For `distance_direction`, decide whether classifier-free guidance should apply to:

- vector/direction only
- distance only
- both vector and distance

Recommended first choice:

```text
apply CFG to the vector/direction output only
leave distance unguided until experiments prove otherwise
```

This keeps the scalar magnitude from being amplified unexpectedly.

Codebase-specific warning: SiT's current `forward_with_cfg()` guides only the first three channels:

```python
eps, rest = model_out[:, :3], model_out[:, 3:]
```

For standard pretrained SiT sampling this is intentional. For `distance_direction` on ImageNet latents, the direction has `in_channels=4`, so decide explicitly whether to:

- preserve the three-channel guidance quirk for compatibility experiments, or
- guide all direction channels with `model_out[:, :self.in_channels]` and leave only the distance channel unguided.

Do not accidentally treat the fourth direction channel as part of `rest`, because in distance/direction mode `rest` contains the scalar distance channel only after the direction split.

If `sample_direction_source="distance_gradient"`, CFG should be treated carefully because guiding the distance output also changes its gradient field. The safest first pass is to disable CFG for this mode until the sampler behavior is understood.

For UNet/CIFAR, disable CFG unless the CIFAR training setup is explicitly class-conditional and has an existing guidance path. Do not introduce new guidance behavior as part of the first distance/direction implementation.

## Transport Changes

Add the enum in SiT's `transport/transport.py`:

```python
class ModelType(enum.Enum):
    NOISE = enum.auto()
    SCORE = enum.auto()
    VELOCITY = enum.auto()
    DISTANCE_DIRECTION = enum.auto()
```

Map the CLI string in `transport/__init__.py`:

```python
if prediction == "distance_direction":
    model_type = ModelType.DISTANCE_DIRECTION
elif prediction == "noise":
    model_type = ModelType.NOISE
elif prediction == "score":
    model_type = ModelType.SCORE
elif prediction == "velocity":
    model_type = ModelType.VELOCITY
else:
    raise ValueError(f"Unknown prediction type: {prediction}")
```

Do not leave the current fallback behavior where any non-`noise`/`score` value silently becomes velocity.

Expose the choice in `train_utils.py`:

```python
choices=["velocity", "score", "noise", "distance_direction"]
```

Also add parser options for the shared backbone/data controls in `SiT/train_utils.py` or a neighboring parser helper:

```python
--backbone        choices: sit | unet
--dataset         choices: imagenet | cifar10
--representation  choices: latent | pixel
```

Then add the new distance/direction controls, with first-version defaults:

```python
--direction-head           default: true
--train-direction-source   default: "prediction"
--sample-direction-source  default: "prediction"
--mppm-dummy-t             default: 0.0
--lambda-dist              default: 1.0
--lambda-dir               default: 1.0
--lambda-shift             default: 1.0
```

For `--direction-head`, use either paired argparse flags or an explicit string/bool parser. A plain `store_true` flag has the wrong default shape for this plan because the first experiment wants `direction_head=true`:

```python
group.add_argument("--direction-head", dest="direction_head", action="store_true", default=True)
group.add_argument("--no-direction-head", dest="direction_head", action="store_false")
```

Thread those options into `create_transport(...)` and then into `Transport(...)`, or store them in a small config object passed to `Transport.training_losses()`.

Handle `DISTANCE_DIRECTION` epsilon defaults explicitly in `create_transport(...)`. Do not let it accidentally inherit the score/noise epsilon branch just because it is not velocity.

Recommended phase-1 behavior:

```python
if model_type == ModelType.DISTANCE_DIRECTION:
    if path_type == PathType.VP:
        train_eps = 1e-5 if train_eps is None else train_eps
        sample_eps = 1e-3 if sample_eps is None else sample_eps
    else:
        train_eps = 0 if train_eps is None else train_eps
        sample_eps = 0 if sample_eps is None else sample_eps
```

For the first direct-direction experiment, use `PathType.LINEAR` with `train_eps=0` and `sample_eps=0` unless an explicit ablation changes them. The distance/direction training loss does not divide by `t`, `1 - t`, `sigma_t`, or `alpha_t`, so the score/noise endpoint guard is not automatically needed.

Add an explicit training branch in:

- `Transport.training_losses()`

This branch should compute the shared distance, direction, and shift losses described above. The predicted direction is normalized before use, so no separate unit-norm loss is needed.

In the current `Transport.training_losses()` implementation, the model is called and the standard tensor shape assertion runs before the `ModelType` branch:

```python
model_output = model(xt, t, **model_kwargs)
B, *_, C = xt.shape
assert model_output.size() == (B, *xt.size()[1:-1], C)
```

Move the `DISTANCE_DIRECTION` branch before this assertion, because the distance/direction model may return a tuple and, when returned as a tensor, has `C + 1` channels rather than `C`.

For UNet/CIFAR, use the same `Transport.training_losses()` branch through the `UNetBackboneAdapter` wrapper. Do not add a separate UNet diffusion loss path unless the shared engine proves impossible to keep clean.

`SiT/train.py` can construct `Sampler(transport)` for distance/direction mode because ODE drift conversion is implemented.

Implemented sampler behavior:

- `Transport.get_drift()` converts distance/direction outputs into a projection drift vector for ODE sampling.
- `Transport.get_score()` returns an explicit guard for distance/direction mode because no score conversion is defined here.

SDE and likelihood paths raise:

```python
raise NotImplementedError("distance_direction score/SDE conversion is not implemented; use ODE sampling")
```

That prevents silently running incorrect score-based sampler math.

## Training Script Changes

Extend `SiT/train.py` into the shared training engine. It should select a backbone, dataset adapter, and representation adapter from CLI flags.

Model factory:

```python
output_mode = "distance_direction" if args.prediction == "distance_direction" else "standard"

if args.backbone == "sit":
    model = SiT_models[args.model](
        input_size=latent_size,
        num_classes=args.num_classes,
        output_mode=output_mode,
        direction_head=args.direction_head,
    )
elif args.backbone == "unet":
    unet = UNetModel(
        **unet_config,
        output_mode=output_mode,
        direction_head=args.direction_head,
        ignore_time=True,
    )
    model = UNetBackboneAdapter(unet)
else:
    raise ValueError(f"Unknown backbone: {args.backbone}")
```

For non-distance/direction predictions, `output_mode="standard"` and the selected backbone should keep its standard tensor return behavior.

Parser updates:

- Keep existing `--model` choices for SiT backbones.
- Add `--unet-arch` for UNet backbones, initially `choices=["cifar10"]`.
- Allow `--image-size 32` when `args.dataset == "cifar10"`.
- Validate `args.backbone`, `args.dataset`, and `args.representation` together after parsing instead of trying to encode every cross-product in argparse choices.

Current SiT/ImageNet assumptions to split by representation:

- The current `assert args.image_size % 8 == 0` is a VAE-latent requirement. Apply it only when `args.representation == "latent"`.
- `latent_size = args.image_size // 8` is only for VAE-latent runs. Pixel-space CIFAR should use `input_size=args.image_size` where needed and should not create latent-shaped tensors.
- `vae = AutoencoderKL.from_pretrained(...)` is only needed for `representation=latent`.
- The current pre-loop sample setup creates `zs = torch.randn(n, 4, latent_size, latent_size, ...)`; keep it only for latent-space sample generation.
- The current experiment name uses `args.model`; use `args.model` for `backbone=sit` and `args.unet_arch` for `backbone=unet`.
- The current pre-loop CFG setup uses `args.cfg_scale > 1.0` and selects `ema.forward_with_cfg`. Distance/direction tuple CFG is implemented for SiT and class-conditional UNet; CIFAR pixel previews do not use the latent VAE sample block.

Representation adapter:

```python
if args.representation == "latent":
    x1 = vae.encode(images).latent_dist.sample().mul_(0.18215)
elif args.representation == "pixel":
    x1 = images
else:
    raise ValueError(f"Unknown representation: {args.representation}")
```

Valid first-pass combinations:

```text
backbone=sit,  dataset=imagenet, representation=latent, in_channels=4
backbone=unet, dataset=cifar10,  representation=pixel,  in_channels=3
```

Data adapter:

- Keep the existing ImageNet `ImageFolder` path for `dataset=imagenet`.
- Add a CIFAR loader path for `dataset=cifar10`, for example `torchvision.datasets.CIFAR10`.
- Normalize CIFAR images to `[-1, 1]`, matching the image range used by the ImageNet data path before VAE encoding. Do not VAE-encode CIFAR.
- For unconditional CIFAR, use empty `model_kwargs = {}`.
- For class-conditional CIFAR, use `model_kwargs = dict(y=y)` and let `UNetBackboneAdapter` translate labels to `extra["label"]`.

DDP/data-loader notes:

- The current training script uses DDP unconditionally. Keep `DistributedSampler` for CIFAR if the shared engine remains DDP-only.
- If a quick CIFAR single-GPU/debug path is desired, add an explicit non-DDP mode as a separate refactor. Do not accidentally call `dist.init_process_group("nccl")` from a plain `python train.py` launch.

For SiT/ImageNet, keep the existing VAE path. Do not route CIFAR through the VAE.

For UNet/CIFAR, do not add a separate `UNet/train_cifar_distance_direction.py` unless the shared engine becomes too awkward. The first design should let `SiT/train.py` run CIFAR with `--backbone unet --dataset cifar10 --representation pixel`.

Also update checkpoint/config handling so the selected backbone, dataset, representation, output mode, and distance/direction flags are recoverable when resuming or sampling.

While touching resume support, fix the existing optimizer-state ordering in `SiT/train.py`: the current script calls `opt.load_state_dict(...)` before `opt` is created. Build the model, create the optimizer, then load model/EMA/optimizer state in that order.

## Sampling Script Changes

`SiT/sample.py`, `SiT/sample_ddp.py`, and the sample block inside `SiT/train.py` become the shared sampling engine. They currently expect the model function to return a tensor matching `x`.

Both standalone SiT sampling scripts currently instantiate only the SiT transformer:

```python
model = SiT_models[args.model](
    input_size=latent_size,
    num_classes=args.num_classes,
    learn_sigma=learn_sigma,
)
```

Update them to use the same backbone factory as training. When `args.prediction == "distance_direction"`, they must pass the same `backbone`, `representation`, `output_mode`, and `direction_head` settings that were used for training before loading the checkpoint.

When loading checkpoints in `SiT/sample.py` and `SiT/sample_ddp.py`, normalize the checkpoint object first:

```python
state = find_model(ckpt_path)
if isinstance(state, dict) and "model" in state:
    checkpoint_args = state.get("args")
    use_ema = getattr(args, "use_ema", True)
    state_dict = state["ema"] if use_ema and "ema" in state else state["model"]
else:
    checkpoint_args = None
    state_dict = state
```

Use `checkpoint_args` to validate backbone/output-mode compatibility when present. Add an explicit `--use-ema` / `--no-use-ema` sampling flag if both raw and EMA training weights need to be selectable. Do not silently instantiate a standard SiT and load a distance/direction checkpoint into it.

For the first logical pass:

- allow the CLI to parse `--backbone` and `--prediction distance_direction`
- create the transport successfully
- run ODE projection sampling for latent SiT checkpoints and pixel CIFAR UNet checkpoints
- fail clearly for SDE and likelihood modes

The implemented ODE conversion is:

```text
(distance, direction) -> drift/vector field
```

The guarded non-goal is:

```text
(distance, direction) -> score
```

for SDE/likelihood mode.

For `sample_direction_source="distance_gradient"`, the sampling path cannot stay under global no-grad mode. `SiT/sample.py`, `SiT/sample_ddp.py`, and the training-time sample block use a scoped `torch.enable_grad()`, mark the current sample tensor with `requires_grad_(True)`, reduce the spatial distance field to a scalar per batch item before `autograd.grad`, and then detach the update before the next step. CFG is disabled for this mode until the distance-gradient behavior is validated.

Keep sampler support explicit per backbone:

- SiT/ImageNet sampling updates VAE latents and then decodes through the fixed VAE.
- UNet/CIFAR sampling updates normalized image/pixel tensors directly and then de-normalizes from `[-1, 1]` for saving/evaluation.

## Design Decisions

The implemented path fixes these choices:

- Distance is a spatial scalar field `[B, 1, H, W]`.
- Direct direction predictions are normalized by channel norm at each spatial position.
- Shared helpers live in a root-level `mppm/` package, with either explicit root `PYTHONPATH` when launching from `SiT/` or a small local shim.
- UNet imports use package-relative imports under `UNet/`, not a top-level `models` package.
- Distance positivity is controlled by `--distance-parameterization`; currently `none` and `softplus` are supported.
- Distance calibration is controlled by `--distance-scale`.
- Gradient-source training supports `train_direction_source="distance_gradient"` and `"both"` with the expected second-order-gradient cost.
- CFG for distance/direction guides the direct direction tuple output and leaves distance unguided. CFG is disabled for distance-gradient sampling.
- The clean-target boundary term is optional and enabled by `--lambda-boundary`.
- The projection drift scale defaults to `--mppm-alpha 1.0`.

Still useful ablations:

- Should `mppm_dummy_t` stay fixed at `0.0`, or should ablations test constants like `0.5` and `1.0`?
- Should sampler drift use the reconstructed projection vector directly, or convert it back to a path-specific transport velocity?
- Should SiT/ImageNet and UNet/CIFAR share the same distance normalization, or should each representation space get its own scale calibration?

## Test Plan

Add focused tests before running expensive training. This repo does not currently have a visible test tree, so create one at the repository root:

```text
tests/
  test_distance_direction_helpers.py
  test_sit_distance_direction.py
  test_unet_distance_direction.py
```

Shared helper tests:

- `parse_distance_direction_output()` splits `[B, C + 1, H, W]` into `[B, C, H, W]` and `[B, 1, H, W]`.
- `parse_distance_direction_output()` accepts tuple output `(direction, distance)`.
- `normalize_direction()` produces unit channel-norm directions up to `eps`.
- `make_projection_targets()` returns zero distance when `xt == x1`.
- `make_projection_targets()` returns direction matching `normalize(x1 - xt)`.
- `distance_direction_loss()` returns per-sample losses with shape `[B]`, matching the existing `mean_flat` convention.
- `distance_direction_loss()` gives near-zero loss when predictions equal the constructed targets.
- `distance_direction_loss()` keeps gradients flowing to `dir_pred` and `d_pred`.
- `distance_direction_loss()` supports distance-gradient and both-source training.
- Distance parameterization, distance scaling, and boundary loss are covered.
- Projection-vector helpers support both predicted and distance-gradient directions.

SiT model tests:

- A tiny SiT instantiated from `SiT/models.py` with `output_mode="distance_direction"` and `direction_head=true` returns `(direction, distance)`.
- For `in_channels=4`, SiT returns direction shape `[B, 4, H, W]` and distance shape `[B, 1, H, W]`.
- With `direction_head=false`, SiT returns only `[B, 1, H, W]`.
- Standard SiT mode still returns the original tensor shape and still honors `learn_sigma`.
- `forward_with_cfg()` handles `(direction, distance)` without treating the fourth latent direction channel as distance.

SiT transport tests:

- `create_transport(prediction="distance_direction", ...)` maps to `ModelType.DISTANCE_DIRECTION`.
- Unknown `prediction` strings raise `ValueError` instead of silently becoming velocity.
- `Transport.training_losses()` reaches the distance/direction branch before the standard tensor shape assertion.
- Distance/direction training loss can run with a dummy model returning `[B, C + 1, H, W]`.
- Distance/direction training loss can run with a `UNetBackboneAdapter` wrapper on CIFAR-shaped pixel tensors.
- `Transport.get_drift()` converts distance/direction output into an ODE projection drift.
- `Transport.get_score()`, SDE sampling, and likelihood sampling raise clear guards for distance/direction mode.
- `Sampler.sample_ode()` accepts the documented `Euler` alias for torchdiffeq's `euler`.
- Resume logic in `SiT/train.py` creates `opt` before loading `state_dict["opt"]`.

UNet model tests:

- `UNetModel` from `UNet/models/unet.py` accepts `output_mode="distance_direction"` and `direction_head=true`.
- For the `"cifar10"` continuous config, UNet returns direction shape `[B, 3, 32, 32]` and distance shape `[B, 1, 32, 32]`.
- With `direction_head=false`, UNet returns only `[B, 1, 32, 32]`.
- If `with_fourier_features=true`, output splitting still uses `data_channels=3`, not the expanded input channel count.
- `UNetBackboneAdapter` accepts the SiT-style call `model(x, t, y=None)` and forwards to `UNetModel(x, t, extra)`.
- `UNetBackboneAdapter.forward_with_cfg()` handles class-conditional distance/direction tuple outputs.
- `DiscreteUNetModel` is not accidentally treated as a continuous projection model.

Backbone/data factory tests:

- `--backbone sit --dataset imagenet --representation latent` builds a SiT backbone and VAE-latent data path.
- `--backbone unet --dataset cifar10 --representation pixel` builds a `UNetBackboneAdapter` and pixel data path.
- Invalid combinations, such as `--backbone unet --representation latent`, fail with a clear error.

Import/path tests:

- The shared helper module can be imported from the repository root.
- The shared helper module can be imported by SiT code when SiT scripts are launched the way the README shows, or the required `PYTHONPATH`/shim behavior is documented and tested.
- The `UNetBackboneAdapter` wrapper can import `UNetModel` and the CIFAR config without importing SiT transformer internals.
- The documented UNet import strategy does not collide with SiT's top-level `models.py`.
- If package-relative UNet imports are chosen, `UNet/models/model_configs.py` and `UNet/models/discrete_unet.py` no longer depend on a top-level `models` package.
- If package-relative UNet imports are chosen, `UNet/models/unet.py` imports `.nn` instead of top-level `models.nn`.

Training shell tests:

- `backbone=unet, dataset=cifar10, representation=pixel` does not instantiate the VAE.
- `backbone=unet, dataset=cifar10, representation=pixel` does not create latent-shaped `[B, 4, 4, 4]` sample noise for `image_size=32`.
- `backbone=unet` or `prediction=distance_direction` does not require `ema.forward_with_cfg` during training startup.
- CIFAR runs either launch under `torchrun` or use an explicit tested non-DDP path.
- `sample_direction_source="distance_gradient"` sampling runs inside a scoped gradient-enabled block even if the surrounding script uses no-grad mode.

## Implementation Order Status

1. Done: add CLI support for `--backbone`, `--dataset`, `--representation`, and `--prediction distance_direction`.
2. Done: add `direction_head`, `train_direction_source`, and `sample_direction_source` options.
3. Done: fix `SiT/train.py` resume ordering so optimizer state is loaded only after optimizer construction.
4. Done: add `ModelType.DISTANCE_DIRECTION`.
5. Done: add shared output parser/helpers for `(direction, distance)` outputs.
6. Done: add shared distance/direction/shift loss for prediction, distance-gradient, and both-source training.
7. Done: add optional distance parameterization, distance scaling, and boundary loss.
8. Done: add `output_mode` to SiT and continuous CIFAR UNet.
9. Done: resolve UNet import/package strategy with package-relative imports and `__init__.py` files.
10. Done: add `UNetBackboneAdapter` so UNet matches the SiT-style backbone call interface.
11. Done: add a backbone factory used by `SiT/train.py`, `SiT/sample.py`, and `SiT/sample_ddp.py`.
12. Done: add dataset/representation adapters for ImageNet latents and CIFAR pixels.
13. Done: split VAE-only assumptions in `SiT/train.py` and sampling scripts from pixel-space CIFAR behavior.
14. Done: ensure MPPM mode does not condition on sampled `t`; use a constant dummy timestep or UNet `ignore_time=True`.
15. Done: update SiT `forward_with_cfg()` and the UNet wrapper to handle tuple outputs.
16. Done: add optional class-conditional CIFAR label plumbing and direction-only CFG.
17. Done: wire SiT training/sampling scripts to select the backbone, dataset, representation, and output mode.
18. Done: add ODE projection sampler conversion for predicted-direction and distance-gradient directions.
19. Done: add scoped gradient-enabled sampling tests for `sample_direction_source="distance_gradient"`.
20. Done: add projection preview grids for CIFAR pixel training.
21. Done: add focused shape/unit tests for the shared loss, both backbone output adapters, CFG tuple handling, sampler conversion, and previews.
22. Guarded: distance/direction SDE/likelihood score conversion remains intentionally unimplemented because this plan does not define a valid score mapping.
