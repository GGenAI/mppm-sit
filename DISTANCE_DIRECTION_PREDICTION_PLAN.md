# Distance + Direction Prediction Plan

## Goal

Add an MPPM-inspired latent projection mode to SiT. The model should learn a scalar distance-to-projection target in VAE latent space, and optionally learn a direct direction field toward that target.

The projection update is represented as:

```text
target vector = distance * direction
```

The direction used during training and the direction used during inference should be configurable independently:

```text
training direction:  predicted direction | distance-gradient direction | both
inference direction: predicted direction | distance-gradient direction
```

This plan covers the logical API/model changes and the first MPPM-on-latents training loss shape. Exact loss weights, final normalization choices, default step size, and sampler conversions should be added later.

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

In this SiT repo, training already happens in VAE latent tensor space. That does not mean we are implementing LMPPM. The VAE is fixed infrastructure, and SiT still learns a transport field.

## Current Transport Setup

The repo currently has one configurable `Transport` abstraction:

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

- `direction_head`: whether SiT directly outputs a direction field in addition to distance.
- `prediction`: use the directly predicted direction field.
- `distance_gradient`: compute direction as the normalized negative gradient of the predicted distance with respect to the latent input.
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

First implementation should train only the direct direction head. Do not train with `train_direction_source="distance_gradient"` or `"both"` until the direct-prediction version works.

Then test:

```text
sample_direction_source = "distance_gradient"
```

only after confirming that the learned distance field has useful gradients.

Gradient-based training is phase 2. If `dir_from_gradient` is used inside `L_dir` or `L_shift`, backpropagation requires second-order gradients through SiT because the loss depends on the input-gradient of the predicted distance. This can be expensive in memory and compute, so keep it out of the first implementation.

## Output Contract

Use the existing patch grid. Do not add an extra patch.

If `direction_head=true`, the output is:

```text
direction/vector field: [B, C, H, W]
distance/scalar field: [B, 1, H, W]
combined output:        [B, C + 1, H, W]
```

For the current SiT latent tensor setup with `in_channels=4`, this means:

```text
[B, 5, H, W] = 4 vector channels + 1 scalar channel
```

The number of patches stays the same:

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

## SiT Model Changes

Add an explicit model output mode instead of reusing `learn_sigma`.

Suggested constructor argument:

```python
output_mode="standard"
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

## MPPM Loss Applied To Latents

Important distinction: use the paper's MPPM loss structure, but evaluated in SiT/VAE latent space. Do not use the paper's LMPPM loss.

In other words:

```text
MPPM:  x -> x_star through distance + direction/projection consistency
here:  xt -> x1     through distance + direction/projection consistency
```

The latent tensor `xt` plays the role of the ambient MPPM point `x`, and the clean latent `x1` plays the role of the MPPM projection target `x_star`.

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

Equivalent in this SiT latent setup:

```text
ambient MPPM x_i      -> latent xt
ambient MPPM x_i^*    -> clean latent x1
D_M(x_i)              -> d_pred
projection direction  -> direction
latent shift          -> z_shift = xt + d_pred * direction
```

Original loss vs. SiT latent equivalent:

<table>
<thead>
<tr>
<th>Original MPPM loss</th>
<th>SiT latent equivalent</th>
<th>Status</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>L1 = lambda_1 * sum (D_M(x_i) - ||x_i - x_i^*||)^2</code></td>
<td><code>L_dist = lambda_dist * ||d_pred - d_target||^2</code><br><code>d_target = ||x1 - xt||</code></td>
<td>Use in first implementation.</td>
</tr>
<tr>
<td><code>L2 = lambda_2 * sum ||x_i_clean - G(F(x_i_clean))||^2</code></td>
<td>No SiT transport loss.</td>
<td>Omit. The VAE is fixed; SiT does not train <code>F</code> or <code>G</code>.</td>
</tr>
<tr>
<td><code>L3 = lambda_3 * sum |D_M(x_i)|^2</code> for <code>x_i in M</code></td>
<td><code>L_boundary = lambda_boundary * ||d_pred(x1)||^2</code></td>
<td>Optional later. Requires an extra clean-latent model call.</td>
</tr>
<tr>
<td><code>L4 = lambda_4 * sum (D_M(x_i) - |D_M(x_i)|)^2</code></td>
<td>No explicit loss in the first version.</td>
<td>Omit. Positivity can be handled later by distance parameterization such as <code>softplus</code>.</td>
</tr>
<tr>
<td><code>L5 = lambda_5 * sum ||x_i_shift - x_i^*||^2</code></td>
<td><code>L_shift = lambda_shift * ||z_shift - x1||^2</code><br><code>z_shift = xt + d_pred * direction</code></td>
<td>Use in first implementation.</td>
</tr>
<tr>
<td>No separate original MPPM term. Direction comes from <code>-grad D_M</code>.</td>
<td><code>L_dir = lambda_dir * ||direction - dir_target||^2</code><br><code>dir_target = normalize(x1 - xt)</code></td>
<td>Use only when training a direct direction head.</td>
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
x0: noise latent
x1: clean data latent
xt: interpolated latent sampled along the path
```

define the projection residual:

```python
r = x1 - xt
```

Then define MPPM-style targets:

```python
d_target = norm(r)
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
dir_pred, d_pred = model(xt, t_model, y)
```

If `direction_head=false`, the model output contract is:

```python
t_model = torch.full_like(t, mppm_dummy_t)
d_pred = model(xt, t_model, y)
```

The training direction is selected independently from the inference direction:

```python
dir_from_prediction = normalize(dir_pred)  # only if direction_head=true
dir_from_gradient = -normalize(grad_xt scalar_distance(d_pred))
```

Use `dir_from_prediction` when `train_direction_source` is `"prediction"`, use `dir_from_gradient` when it is `"distance_gradient"`, and use both when it is `"both"`.

For the first implementation, only support:

```text
train_direction_source = "prediction"
```

because it uses ordinary first-order backpropagation. Treat gradient-based training as phase 2.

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

This is the SiT/transport analogue of the MPPM relation:

```text
x_shift = x - D_M(x) * normalized_gradient(D_M(x))
x_shift approx x_star
```

Here the sign is positive because `dir_pred` is defined as the direction from `xt` toward `x1`:

```text
x_shift = xt + distance * direction
```

If `train_direction_source="both"`, compute separate direction/shift terms for the direct prediction direction and the distance-gradient direction, then weight them separately.

This `"both"` mode is also phase 2 because the distance-gradient branch requires second-order gradients during training.

Optional later MPPM boundary term:

```text
L_boundary = || d_pred(x1) ||^2
```

This requires an extra model call at the clean latent point, so it can wait.

Do not add LMPPM-specific losses such as:

- nearest-neighbor targets in a latent set `S`
- `z_i^*`
- `z_shift`
- `G(z_shift)`
- kernel-density consistency
- autoencoder reconstruction of `G(z)`

Those belong to the paper's LMPPM section, not to this SiT transport loss.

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

For this SiT latent adaptation, keep `alpha` as a sampler/update hyperparameter:

```text
x_next = xt + alpha * d_pred * direction
```

or, when using `sample_direction_source="distance_gradient"`:

```text
x_next = xt - alpha * d_pred * normalize(grad_xt d_pred)
```

Do not make `alpha` part of the model output in the first implementation.

## Time Conditioning

The current SiT transport code samples a timestamp `t` and passes it into the model:

```text
model(xt, t, y)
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

This is required, not just preferred. Training still samples `t` to create different corrupted/interpolated latents `xt`, but the model predicts distance/direction from `xt` itself, without seeing `t`.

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

This keeps the SiT architecture unchanged while still satisfying the MPPM requirement that the model is not time-conditioned. The dummy value can remain configurable for ablations, but because it is constant it carries no per-sample time information.

A time-conditioned version can be run as a non-MPPM ablation, but it should not be called MPPM.

## Forward With CFG

`forward_with_cfg()` currently assumes the model returns one tensor.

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

If `sample_direction_source="distance_gradient"`, CFG should be treated carefully because guiding the distance output also changes its gradient field. The safest first pass is to disable CFG for this mode until the sampler behavior is understood.

## Transport Changes

Add the enum in `transport/transport.py`:

```python
class ModelType(enum.Enum):
    NOISE = enum.auto()
    SCORE = enum.auto()
    VELOCITY = enum.auto()
    DISTANCE_DIRECTION = enum.auto()
```

Map the CLI string in `transport/__init__.py`:

```python
elif prediction == "distance_direction":
    model_type = ModelType.DISTANCE_DIRECTION
```

Expose the choice in `train_utils.py`:

```python
choices=["velocity", "score", "noise", "distance_direction"]
```

Add an explicit training branch in:

- `Transport.training_losses()`

This branch should compute the MPPM-on-latents distance, direction, and shift losses described above. The predicted direction is normalized before use, so no separate unit-norm loss is needed.

Add placeholder branches in:

- `Transport.get_drift()`
- `Transport.get_score()`

For now, the sampler conversion branches should raise:

```python
raise NotImplementedError("distance_direction prediction is not implemented yet")
```

That lets training be developed separately from ODE/SDE sampling and prevents silently running incorrect sampler math.

## Training Script Changes

When `args.prediction == "distance_direction"`, instantiate SiT with:

```python
output_mode="distance_direction"
```

Otherwise keep the existing default model behavior.

Also update checkpoint/config handling so the selected output mode is recoverable when resuming or sampling.

## Sampling Script Changes

Sampling currently expects the model function to return a tensor matching `x`.

For the first logical pass:

- allow the CLI to parse `--prediction distance_direction`
- create the transport successfully
- fail clearly at sampler conversion with `NotImplementedError`

Later, when computation is added, sampling will need a conversion from:

```text
(distance, direction) -> drift/vector field
```

and possibly:

```text
(distance, direction) -> score
```

depending on ODE/SDE mode.

## Open Design Decisions

Before implementing the math, decide:

- Should `distance` be constrained positive with `softplus`, `exp`, or no constraint?
- Should phase-2 training support `train_direction_source="distance_gradient"` and `"both"` despite the second-order-gradient cost?
- If direction is predicted directly, should it be normalized per element, per spatial position, or globally per sample?
- Should the scalar be `[B, 1, H, W]` or `[B, C, H, W]`?
- Should CFG affect distance, direction, or only the reconstructed vector field?
- Should the clean-latent boundary term `L_boundary = ||d_pred(x1)||^2` be worth the extra model call?
- What default sampler step size `alpha` should be used for the latent projection update?
- Should `mppm_dummy_t` stay fixed at `0.0`, or should ablations test constants like `0.5` and `1.0`?
- Should sampler drift use the reconstructed projection vector directly, or convert it back to a transport velocity for each path type?

## Implementation Order

1. Add `ModelType.DISTANCE_DIRECTION`.
2. Add CLI support for `--prediction distance_direction`.
3. Add `direction_head`, `train_direction_source`, and `sample_direction_source` options.
4. Add `output_mode` to `SiT`.
5. Ensure MPPM mode does not condition on `t`; use a constant dummy timestep or skip the timestep embedder.
6. Make SiT output `(vector, distance)` or `distance` depending on the direction source.
7. Update `forward_with_cfg()` to handle tuple outputs and/or distance-only output.
8. Add the first implementation MPPM-on-latents distance/direction/shift training loss with `train_direction_source="prediction"` only.
9. Add placeholder `NotImplementedError` branches in sampler drift/score conversion.
10. Wire `train.py`, `sample.py`, and `sample_ddp.py` to select the new model output mode.
11. Add shape/unit tests for the model output and loss terms.
12. Add the actual sampler conversion later.
