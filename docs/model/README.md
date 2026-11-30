# Model and method

JAM turns synchronized camera views into one scene state $z_t\in\mathbb{R}^D$. The world model uses recorded actions to predict what changes by the next observation. The policy uses an instruction to choose an action chunk and predict what changes by the end of it. Both use the same visual encoder, causal predictor, and latent-rate head.

![JAM architecture](architecture.png)

## Closed-loop control

Both policies take a language instruction and a history of camera observations. Choose the interface for your checkpoint.

| Checkpoint | Observations and command input | One prediction |
| --- | --- | --- |
| LIBERO Small | External and wrist RGB | `8 × 7` native controls, executed directly by LIBERO |
| RoboTwin Base | Head and both wrist RGB views, plus the previous command reference | `24 × 16` decoded targets for both arms. MotionGen executes the world-frame poses. |

During a rollout, the policy adds fresh observations to its history before planning the next chunk.

### Predict a RoboTwin chunk

Use the [RoboTwin Base bundle](../../README.md#2-pretrained-models) and the first observation after reset. Save the three RGB views as `head.png`, `left_wrist.png`, and `right_wrist.png`. Save the matching reset reference as `reference.npy`, a length-16 vector ordered left arm then right arm. Each arm contributes world-frame XYZ, a WXYZ quaternion, and the gripper opening fraction. In a live task, `initial_command_reference(task_env)` in the [policy adapter](../../eval/robotwin/policy/JAM/deploy_policy.py) reads this vector from the robot.

```python
import numpy as np
from PIL import Image
import torch

from jam.checkpoint import load_model
from jam.data.preprocessing import preprocess_images
from jam.inference import InferenceSettings, predict_native_actions

device = "cuda:0"
model, config, _ = load_model(
    "checkpoints/robotwin/model.ckpt", device=device, use_ema=True,
)
settings = InferenceSettings.from_config(config, "robotwin")
rgb = np.stack([
    np.asarray(Image.open(path).convert("RGB"))
    for path in ("head.png", "left_wrist.png", "right_wrist.png")
])
frames = preprocess_images(rgb, settings.image_size, preserve_aspect_ratio=True)
frames = frames[None, None].to(device)
roles = torch.tensor(settings.camera_role_ids, dtype=torch.long, device=device)
reference = torch.as_tensor(np.load("reference.npy"), dtype=torch.float32, device=device)[None]

with torch.inference_mode():
    tokens, mask = model.encode_instruction(["pick up the roller"], device=device)
    history = settings.make_history()
    scene = model.encode_frames(frames, camera_role_ids=roles)
    history.append(scene, step=0)
    prediction = history.predict(model.predictor, text_tokens=tokens, text_mask=mask)
    chunk = predict_native_actions(
        model, prediction["state_h"].squeeze(1), scene[:, -1], settings,
        text_tokens=tokens, text_mask=mask, last_action=reference,
        last_action_valid=torch.ones(1, dtype=torch.bool, device=device),
    )[0]
print(chunk.shape)  # torch.Size([24, 16])
```

Each row of `chunk` is one decoded world-frame target for both arms. Within a chunk, all pose deltas use the same reference. On the next replan, each arm uses its last accepted pose target and its last issued gripper command. The simulator adapter maintains the references and camera history during evaluation.

## From the paper to the code

| Component | Implementation | Role |
| --- | --- | --- |
| Visual backbone | [`DINOv3VisionBackbone`](../../jam/models.py) | Extracts one class token and four register tokens independently from each view. The final eight ViT blocks are adapted. |
| RGB and difference Aggregators | [`MLPAggregator`](../../jam/layers.py) | Places tokens in fixed camera-role order and applies Linear → synchronized BatchNorm → GELU → Linear. RGB and signed differences have separate MLP parameters. |
| Instruction conditioner | [`InstructionConditioner`](../../jam/models.py) | Encodes text with frozen SigLIP, followed by a trainable LayerNorm → Linear → LayerNorm token projection. |
| Shared temporal predictor | [`SharedCausalPredictor`](../../jam/predictor.py), [`StateCausalBlock`](../../jam/layers.py) | Stacks causal scene self-attention, condition cross-attention, and feed-forward layers. Physical observation times determine rotary positions. |
| Action conditioner | [`ActionChunkConditioner`](../../jam/layers.py) | Embeds the demonstrated controls between adjacent observations, including each control's onset, duration, and arm identity. |
| Latent-rate readout | `SharedCausalPredictor.latent_rate_head` | Adds the requested interval embedding to a contextual feature and predicts the corresponding latent rate. |
| Deterministic action head | [`LiberoActionHead`, `RoboTwinPoseActionHead`](../../jam/action_heads.py) | Uses time-conditioned queries to regress all action steps in parallel from scene/policy features and instruction tokens. |
| Motion alignment | [`MotionAlignmentMLP`](../../jam/models.py), [`motion_objective.py`](../../jam/training/motion_objective.py) | Maps a scene displacement to the learned feature of a signed RGB difference. |
| Distributional regularization | [`VISReg`](../../jam/regularizers.py) | Regularizes shuffled pools of scene and difference features in fixed low-dimensional subspaces. |
| Joint objective | [`compute_losses`](../../jam/training/losses.py) | Builds valid temporal targets and combines world, policy, action, motion, and distribution losses. |
| Closed-loop history | [`inference.py`](../../jam/inference.py) | Retains real observed scene tokens and refreshes causal context for each policy query. |

The backbone encodes each camera image separately. JAM then fuses the views before modeling time, so each observation adds one token to the history. The backbone and Aggregator statistics use the available images.

For each scene position, the world branch receives the recorded action segment. The policy branch receives the instruction tokens and the duration of the action chunk. Both use the same predictor weights. A causal mask lets each position see only the observation history available at that point, within the current episode and context window.

## Physical time and the latent-rate head

For a physical interval $s$, the paper defines average latent velocity and its induced future state as

$$
v_{t,s}=\frac{z_{t+s}-z_t}{s},\qquad
\widehat z_{t+s}=z_t+s\widehat v_{t,s}.
$$

The output $r_\theta(h_t,s)$ of `latent_rate_head` represents latent change per model reference interval. At a reference frame rate of $f$ Hz (`reference_fps`), this interval is $\delta_{\mathrm{model}}=1/f$ seconds. The predicted velocity and displacement over $s$ seconds are

$$
\widehat v_{t,s}=\frac{r_\theta(h_t,s)}{\delta_{\mathrm{model}}},\qquad
\widehat{\Delta z}_{t,s}=s\widehat v_{t,s}.
$$

At 20 Hz, the reference interval is 0.05 s. `predict_latent_velocity` returns change per second, and `predict_latent_displacement` returns the change over the requested interval.

[`transition_velocity_error`](../../jam/training/transition_loss.py) receives predicted and target **displacements**. It multiplies their residual by $\delta_{\mathrm{loss}}/s$, where `transition_loss.reference_dt: 0.1` gives

$$
\mathcal L_{\mathrm{trans}}^{c}
=\lambda_c\,\operatorname{MSE}\left(
\frac{0.1\,\mathrm{s}}{s}\widehat{\Delta z}^{c},
\frac{0.1\,\mathrm{s}}{s}\Delta z
\right),\qquad c\in\{\omega,\pi\}.
$$

Thus the optimization compares rates expressed as latent change per 0.1 s. Actual timestamps determine $s$ in both branches. These latent units are separate from robot action labels.

## Joint learning

The world loss supervises the next encoded observation from the intervening demonstrated controls. The policy loss supervises the demonstrated chunk endpoint from language-conditioned context. The action loss supervises the same policy feature through the benchmark's action head. Both encoded transition endpoints receive gradients, so the encoder learns the states and prediction targets together.

For motion alignment, the code forms the signed difference $(o_{t+T_M}-o_t)/255$ and divides each channel by the RGB normalization standard deviation. The shared ViT and difference Aggregator encode this input into $d_{t,T_M}$. An MLP predicts it from $z_{t+T_M}-z_t$ with an MSE loss. Gradients update both encoded scene states and the difference branch. `motion_alignment.stride` selects the interval in native RGB frames.

Subspace VISReg gathers valid embeddings across trajectories and time, shuffles them, and partitions them into pools of at most 256. Each pool is projected through 16 fixed matrices with orthonormal rows. Within a subspace, centering, unit-scale, and Gaussian-shape terms regularize the feature distribution. The shape term compares sorted random one-dimensional projections with standard-normal quantiles. The same procedure is applied separately to RGB states and difference features.

Each camera has two diagnostic image decoders. One reconstructs RGB from the scene embedding $z$, and the other reconstructs the signed RGB difference from the difference embedding $d$. Both embeddings are detached before decoding, so the pixel losses update only the decoder parameters. [Image decoders](../../jam/models.py) · [Reconstruction loss](../../jam/training/motion_objective.py)

## Checkpoint configurations

| Setting | LIBERO | RoboTwin Base |
| --- | --- | --- |
| Recipe | [`configs/libero.yaml`](../../configs/libero.yaml) | [`configs/robotwin.yaml`](../../configs/robotwin.yaml) |
| DINOv3 backbone | ViT-S/16 | ViT-B/16 |
| Image size | 224 × 224 | 224 × 224 |
| Adapted ViT blocks | Final 8 | Final 8 |
| State width | 384 | 768 |
| Aggregator hidden width | 1,536 | 3,072 |
| Predictor blocks / heads / head width | 6 / 16 / 64 | 12 / 16 / 64 |
| Predictor FFN width | 4,096 | 4,096 |
| Action head blocks / heads | 4 / 8 | 4 / 16 |
| Action-query attention | Bidirectional | Bidirectional within future queries |
| Future action context | Scene state, policy feature, text | Scene state, policy feature, text, and current-pose and previous-command prefixes |
| Action targets | Native control commands | Command-relative translation and rotation, absolute gripper |
| Action normalization | Min–max | Quantile affine |
| Action regression | MSE | MSE with pose-specific rotation supervision |
| Last-action input | — | Enabled |
| Scene context | Up to 12 observed tokens | Up to 12 observed tokens |
| VISReg subspaces / dimension | 16 / 24 | 16 / 48 |

Action queries can attend to other queries in the same chunk. The scene history remains causal. In RoboTwin, the pose head also predicts the robot's current pose for training supervision. The future pose targets drive execution.
