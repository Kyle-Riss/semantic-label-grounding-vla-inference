# semantic-label-grounding-vla-inference

On-robot policy server for **Explicit Semantic Label-Based Grounding for Robotic Book Shelving
with Reordered Shelf Labels** (UFactory xArm6, NVIDIA Jetson AGX Orin).
Serves a PyTorch bundle exported by [`peft-lora-fold`](https://github.com/Kyle-Riss/peft-lora-fold)
over WebSocket (openpi policy server).

> **Status.** This tree is the server side as of 2026-10 (bundle-manifest config, camera-role
> embedding, query grounding, semantic action guidance). It does **not** yet contain the serving
> path used for the paper's robot trials — the goal token with its latch, the fixed zero initial
> noise, label-image canonicalisation, and the configs `pi05_xarm6_goal_lwin` and `pi05_xarm6_igp`;
> those are in the training repository (`src/openpi/policies/policy.py`, `policy_config.py`,
> `xarm6_label_canon.py`, `src/openpi/transforms.py`) and on the Jetson. The robot-side runtime — the ROS 2 package
> `xarm_vla_collector` (data recorder, policy node, inference bridge, executor with anchor
> rebasing, tracking-residual gate and fixed pacing) and the MCP context layer — is also still only
> on the Jetson and will be added here.

## Pipeline

| Stage | Repository |
|---|---|
| Data collection (xArm6; ROS 2 collector `xarm_vla_collector`) | robot-side package, to be published — see Status in the inference repository |
| Training and offline measurement | [`semantic-label-grounding-vla`](https://github.com/Kyle-Riss/semantic-label-grounding-vla) |
| JAX → PyTorch export, deployment bundle | [`peft-lora-fold`](https://github.com/Kyle-Riss/peft-lora-fold) |
| **On-robot inference** | this repository |

## Contract

| | |
|---|---|
| Images | three slots: front (HIK), side (ZED), sign camera — 224 × 224 |
| State | 7-D raw joint angles in degrees (6 joints + gripper) |
| Action | chunk of 16 × 7: joint deltas + absolute gripper |
| Execution | `q_target[k] = q_measured + (target[k] − anchor_state)` for joints; gripper is absolute and never rebased |
| Config | read from the bundle's `manifest.json` (`config_name`); old names resolve through `LEGACY_CONFIG_ALIASES` |

Bundle checks and an executor reference implementation with conformance vectors are in the
training repository under `docs/history/dwo/tools/` (`check_bundle.py`, `executor_contract.py`).

## Run

```bash
bash run_server.sh <bundle_dir> [config_name] [port] [cag_omega]
```

`run_server.sh` takes the config from the bundle manifest, refuses a bundle without
`model.safetensors` or with other than exactly one `norm_stats.json`, and checks any guidance
weight it is given against the bundle's own `cag_config.json`. Measured on the Jetson: first
inference 4.4 s (compile warm-up), then 2.1 s per chunk.

## Layout

| Path | Contents |
|---|---|
| `src/openpi/policies/xarm6_policy.py` | xArm6 input/output transforms |
| `src/openpi/models_pytorch/` | PyTorch π0.5 with camera-role embedding and query-grounding modules |
| `scripts/serve_policy.py` | WebSocket policy server |
| `setup/` | Jetson environment setup (torchvision build, checks) |
| `packages/openpi-client/` | Client library |

## Naming

Paths and configs were renamed for publication; history refers to this study as **E7**.
The Dobot Magician E6 runtime that used to share this history is in
[`layer-selective-peft-vla-inference`](https://github.com/Kyle-Riss/layer-selective-peft-vla-inference).

## License

Apache-2.0, as is openpi. Gemma weights are subject to `LICENSE_GEMMA.txt`.
