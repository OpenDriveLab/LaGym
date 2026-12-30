<div id="top" align="center">

<h1>LaGym: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models</h1>

<a href="assets/teasor.png">
  <img src="assets/teasor.png" alt="LaGym overview: data, latent rollouts, model-based reinforcement learning and test-time optimization" width="100%">
</a>

<p><strong>LaGym</strong> uses a latent world model learned from real driving data to train driving policies and refine trajectories at test time.</p>

<p>
  <a href="https://huggingface.co/BobXie/LaGym-ckpts/tree/main">Checkpoints</a> ·
  <a href="#qualitative-results">Qualitative Results</a> ·
  <a href="#getting-started">Getting Started</a> ·
  <a href="#inference">Inference</a> ·
  <a href="#acknowledgements-citation">Citation</a>
</p>

</div>

## 🔥 Highlights

- **Closed-loop rollouts.** The policy plans each new trajectory segment from the predicted scene state, without rendering future frames.
- **Training and search.** Tree-GRPO and test-time trajectory search use the same frozen world and reward models.
- **LaGym-Data.** We used [WorldEngine](https://github.com/OpenDriveLab/WorldEngine) to render **502,541** variations of *navtrain* scenes along non-expert trajectories, each with aligned sensor data and rewards.
- **Benchmark performance.** LaGym achieves HD-Scores of **40.7** on HUGSIM-436 and **42.1** on HUGSIM-345, a Scene Score of **91.04** on AlpaSim nuPlan, a Driving Score of **68.98** on NavSafe-∞, and a PDMS of **90.9** on NAVSIM v1.

## 📢 News

The initial release includes pretrained checkpoints, rollout examples, and evaluation scripts for NAVSIM v1 and HUGSIM.

## 📋 TODO List

- [x] Release the LaGym source code and pretrained [checkpoints](https://huggingface.co/BobXie/LaGym-ckpts/tree/main).
- [x] Add evaluation code for [NAVSIM v1](#navsim-evaluation) and [HUGSIM](#hugsim-evaluation).
- [x] Add [visualizations](#qualitative-results) and [usage examples](#latent-rollout-reward-scoring) for latent world model rollouts and predicted rewards.
- [ ] Release LaGym-Data.
- [ ] Release the data processing and training scripts.

## 📌 Table of Contents

- [Qualitative Results](#qualitative-results)
  - [Action Controllability](#action-controllability)
  - [Predicted Rewards](#predicted-rewards)
  - [Closed-Loop Driving in HUGSIM](#closed-loop-driving)
- [Getting Started](#getting-started)
- [Inference](#inference)
  - [Latent Rollout & Reward Scoring](#latent-rollout-reward-scoring)
  - [NAVSIM v1 Evaluation](#navsim-evaluation)
  - [HUGSIM Evaluation](#hugsim-evaluation)
- [Data Preparation](#data-preparation) *(planned)*
- [Training Recipe](#training-recipe) *(planned)*
- [Acknowledgements & Citation](#acknowledgements-citation)

---

<a id="qualitative-results"></a>
## 🎬 Qualitative Results

<a id="action-controllability"></a>
### Action Controllability

Starting from the same camera history, LaGym predicts how the scene evolves along five different ego trajectories. Follow the car ahead in rows 1, 3 and 5 as the paths diverge over four seconds.

[![Five ego trajectories on navtest, with World Engine reference frames, reference DINO features and LaGym predictions at 1, 2, 3 and 4 seconds](assets/rollouts/action_controllability_d.png)](assets/rollouts/action_controllability_d.png)

*Figure 13(d) · navtest.* World Engine renders the RGB frames for reference. LaGym predicts DINO features using only the observed history and each branch’s actions. The reference and predicted features share a PCA projection and color scale within each scene.

<details>
<summary>View the other five navtest scenes</summary>

![Figure 13(a) · Five action branches at an intersection](assets/rollouts/action_controllability_a.png)

![Figure 13(b) · Five action branches approaching an underpass](assets/rollouts/action_controllability_b.png)

![Figure 13(c) · Five action branches turning left](assets/rollouts/action_controllability_c.png)

![Figure 13(e) · Five action branches behind a car on a city street](assets/rollouts/action_controllability_e.png)

![Figure 13(f) · Five action branches on a tree-lined street](assets/rollouts/action_controllability_f.png)

</details>

<a id="predicted-rewards"></a>
### Predicted Rewards

LaGym and the PDM scorer evaluate the same 512 trajectories through an intersection. Compare where each assigns low scores near vehicles and road boundaries.

<details>
<summary>Compare collision avoidance (NC) and drivable area compliance (DAC) heatmaps</summary>

<p align="center">
  <img src="assets/rollouts/reward_heatmaps.png" width="540" alt="PDM reference scores on the left and predicted rewards on the right, with NC above DAC">
</p>

*Figure 10(b).* Each cell shows the mean score of the 0.5-second trajectory segments that cross it. Blue indicates higher scores and red indicates lower scores. The top row highlights collision risk around vehicles. The bottom row traces the drivable area.

</details>

<a id="closed-loop-driving"></a>
### Closed-Loop Driving in HUGSIM

Each video shows the same scenario **without test-time optimization (TTO)** on top and **with TTO** on the bottom. When one run ends early, its last frame stays on screen.

**Following a lead vehicle · KITTI-360**

Watch the gap to the white car at 5 seconds. With TTO, the ego vehicle leaves more room.

[![Ten-second HUGSIM comparison showing the gap to a white car with and without TTO](assets/hugsim/car_following.webp)](assets/hugsim/05_kitti360_0000_570_770_medium_01.mp4)

[Full video](assets/hugsim/05_kitti360_0000_570_770_medium_01.mp4) · [All eight comparisons](assets/hugsim/README.md) · [Run HUGSIM evaluation](#hugsim-evaluation)

<details>
<summary>Passing parked vans · Waymo</summary>

Watch the van on the right at 3 seconds. The lower run continues past both parked vans.

[![Eight-second HUGSIM comparison showing the ego vehicle passing parked vans with TTO](assets/hugsim/parked_vans.webp)](assets/hugsim/01_waymo_100613054308_0_200_easy_00.mp4)

[Full video](assets/hugsim/01_waymo_100613054308_0_200_easy_00.mp4)

</details>

---

<a id="getting-started"></a>
## 🎯 Getting Started

### Environment

Run the commands from the repository root. [environment.yml](environment.yml) installs [requirements.txt](requirements.txt) when it creates the Conda environment. After activation, install LaGym in editable mode.

```bash
conda env create -n lagym -f environment.yml
conda activate lagym
python -m pip install -e .
```

If you already have a Python 3.11 environment, activate it and run both installation steps manually instead.

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

### LaGym checkpoints

Sign in to [LaGym-ckpts on Hugging Face](https://huggingface.co/BobXie/LaGym-ckpts) and request access before downloading the checkpoints. Access is granted automatically after you accept the terms. For command-line downloads, authenticate with the same account.

Both planners use imitation learning, with additional model-based RL for the average-pooling planner.

### DINOv2 weights

NAVSIM and HUGSIM both use [DINOv2 ViT-B/14 with 4 registers](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth) to encode camera images. The backbone source is included in [third_party/dinov2](third_party/dinov2). Download the weights separately from the LaGym checkpoints.

```bash
mkdir -p ckpts
curl -fL --retry 3 \
  https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth \
  -o ckpts/dinov2_vitb14_reg4_pretrain.pth
```

Keep the filename and path shown above. You can skip this download for [latent rollouts with precomputed features](#latent-rollout-reward-scoring).

<a id="inference"></a>
## 🔍 Inference

<a id="latent-rollout-reward-scoring"></a>
### Latent Rollout & Reward Scoring

Use the world model and reward model without loading a planner:

```text
Camera-history features + action sequence
                   ↓
       Action-conditioned latent rollout
                   ↓
      Per-step NC / DAC / TTC reward scores
```

#### Checkpoint

| Components | Checkpoint |
| --- | --- |
| World model + reward model | [lagym_wm_reward.ckpt](https://huggingface.co/BobXie/LaGym-ckpts/blob/main/lagym_wm_reward.ckpt) |


#### Rollout Interface

The example below uses precomputed DINO patch features and camera calibration. It loads both model architectures from checkpoint metadata.

| Input | Shape | Meaning |
| --- | --- | --- |
| `context_tokens` | `[B, T, C*P, D]` | History features, grouped by camera in the order used by the checkpoint. |
| `actions` | `[B, H, 3]` | Per-step `(dx, dy, dheading)` in the preceding ego frame; metres and radians, at 0.5 s intervals. |
| `camera_intrinsics` | `[B, C, 3, 3]` | Intrinsics adjusted to the image resolution used by the encoder. |
| `camera_to_ego` | `[B, C, 4, 4]` | Camera-to-ego mounting transforms. |

Here `B` is batch size, `T` is context length, `H` is rollout length, `C` is camera count, `P` is patches per camera, and `D` is the DINO feature dimension. Match the camera order, patch grid and feature dimensions to the checkpoint.

<details>
<summary>Python example: latent rollout and reward scoring</summary>

```python
import torch
from navsim.agents.lagym.common.checkpoint_io import load_checkpoint
from navsim.agents.lagym.common.spatial_state import SpatialStateCalibration
from navsim.agents.lagym.lagym_config import WorldModelAdapterConfig
from navsim.agents.lagym.reward.model import DinoRewardModel, reward_config_from_checkpoint
from navsim.agents.lagym.world_model.adapter import build_world_model_adapter
from navsim.agents.lagym.world_model.state import WorldModelState


@torch.inference_mode()
def rollout_with_reward(checkpoint_path, context_tokens, actions,
                        camera_intrinsics, camera_to_ego, device="cuda"):
    """Inputs: [B,T,C*P,D], [B,H,3], [B,C,3,3], [B,C,4,4]."""
    checkpoint = load_checkpoint(checkpoint_path)
    wm = build_world_model_adapter(WorldModelAdapterConfig(
        checkpoint_path=str(checkpoint_path), freeze=True,
    )).to(device).eval()
    reward = DinoRewardModel(reward_config_from_checkpoint(checkpoint))
    reward.load_reward_checkpoint(checkpoint)
    reward = reward.to(device).eval().requires_grad_(False)

    context = WorldModelState(context_tokens.to(device=device, dtype=torch.float32))
    actions = actions.to(device=device, dtype=torch.float32)
    calibration = SpatialStateCalibration(
        camera_intrinsics=camera_intrinsics.to(device=device, dtype=torch.float32),
        camera_to_ego=camera_to_ego.to(device=device, dtype=torch.float32),
    )
    future = wm.rollout(context, actions, context_window=context.visual_tokens.shape[1])
    initial = reward.decode_state(
        context.latest().visual_tokens, calibration=calibration,
    )["state_tokens"]
    next_states = reward.decode_state(
        future.visual_tokens, calibration=calibration,
    )["state_tokens"]
    current_states = torch.cat([initial[:, None], next_states[:, :-1]], dim=1)
    scores = reward(current_states, next_states, actions)
    return future.visual_tokens, scores["component_scores"], scores["trajectory_components"]
```

Call `rollout_with_reward(...)` with your prepared tensors and the local checkpoint path. It returns future latent features `[B, H, C*P, D]`, step scores `[B, H, 3]`, and trajectory components `[B, 3]`. The component order is **NC, DAC, TTC**; higher scores indicate safer transitions. Trajectory components take the minimum of each component over the rollout horizon.

</details>

See [Action Controllability](#action-controllability) for a comparison of latent rollouts and [Predicted Rewards](#predicted-rewards) for NC and DAC heatmaps aggregated across trajectories.

<a id="navsim-evaluation"></a>
### NAVSIM v1 Evaluation

Follow the [official NAVSIM v1.1 instructions](https://github.com/autonomousvision/navsim/tree/v1.1) to set up the evaluation environment and prepare `navtest`.

For the [NAVSIM launcher](scripts/submission/run_submission.sh), place [lagym_planner_avgpool.ckpt](https://huggingface.co/BobXie/LaGym-ckpts/blob/main/lagym_planner_avgpool.ckpt) and the DINOv2 weights from [Getting Started](#getting-started) in `ckpts/`.

Run the following commands from the repository root. The default setting reproduces the 5 × 3 reward-guided search used for the reported NAVSIM v1 results.

```bash
conda activate lagym
export OPENSCENE_DATA_ROOT="/absolute/path/to/dataset"  # Contains navsim_logs/test/ and sensor_blobs/test/
bash scripts/submission/run_submission.sh
```

To run the policy without search or reward scoring, use `ENABLE_SEARCH=false`.

```bash
ENABLE_SEARCH=false bash scripts/submission/run_submission.sh
```

Each run writes `submission.pkl` under `exp/navsim_v1/<timestamp>/` with search or `exp/navsim_v1_no_search/<timestamp>/` without search. Set `OUTPUT_DIR` to write directly to a specific directory.

Model and search defaults live in [lagym_agent.yaml](navsim/planning/script/config/common/agent/lagym_agent.yaml). Append Hydra overrides to change them for one run. For example, the following command previews a different reward routing setting without running inference.

```bash
bash scripts/submission/run_submission.sh agent.config.planning.objective.reward_routing=hard --cfg job --resolve
```

**LaGym generates the submission file only.** To obtain the final PDMS, evaluate `submission.pkl` with NAVSIM v1.1 following the [official submission guide](https://github.com/autonomousvision/navsim/blob/v1.1/docs/submission.md).

<a id="hugsim-evaluation"></a>
### HUGSIM Evaluation

On both the **436-scenario benchmark** and the supplementary **345-scenario split**, LaGym replans every 0.25 s. Each plan contains eight waypoints spaced 0.5 s apart, covering 4 s.

#### Local prerequisites

Use Linux with a CUDA-capable NVIDIA GPU, Bash, and Zsh. [HUGSIM launches the planner through Zsh](https://github.com/hyzhou404/HUGSIM/blob/62c690d39fd90020e68a196bd8bcc1c4d4191f2e/sim/utils/launch_ad.py#L6-L14), so make sure `zsh` is on your `PATH`.

For the [HUGSIM launcher](scripts/hugsim/hugsim_e2e.sh), place [lagym_planner_context.ckpt](https://huggingface.co/BobXie/LaGym-ckpts/blob/main/lagym_planner_context.ckpt), [lagym_wm_reward.ckpt](https://huggingface.co/BobXie/LaGym-ckpts/blob/main/lagym_wm_reward.ckpt), and the [DINOv2 weights](#dinov2-weights) in `ckpts/`.

Follow the [official HUGSIM instructions](https://github.com/hyzhou404/HUGSIM#simulation) to set up the simulator. Download the [HUGSIM assets](https://huggingface.co/datasets/XDimLab/HUGSIM/tree/38433e301bef99dca09f7bbd10f3145449fb66a2) into `$DATA_ROOT/HUGSIM_assets/` or symlink existing directories.

```text
$DATA_ROOT/
├── HUGSIM/                         # Simulator checkout and environment
└── HUGSIM_assets/
    ├── 3DRealCar/<vehicle_id>/     # gs.pth and wlh.json
    ├── scenes/<dataset>/<scene>/   # cfg.yaml, scene.pth, ground_param.pkl and actor models
    └── nusc_map_cache/nusc_trainval/
```

- Use the complete `3DRealCar/` directory for both splits. HUGSIM-345 needs four vehicle models beyond those used by HUGSIM-436, plus `nuscenes/scene-0010` and its map cache.
- Extract `nusc_map_cache.zip` directly into `$DATA_ROOT/HUGSIM_assets/`. The archive already contains the `nusc_map_cache/` directory.
- You can leave scene archives at `scenes/<dataset>/<scene>.zip`. The runner unpacks missing scenes into the run directory. Pre-extract them to share the files across runs.

#### HUGSIM compatibility

For HUGSIM-436, 15 PandaSet scenarios pass `max_t=25` to [`ConstantPlanner`](https://github.com/hyzhou404/HUGSIM/blob/62c690d39fd90020e68a196bd8bcc1c4d4191f2e/sim/utils/agent_controller.py#L302-L310). If your HUGSIM checkout only accepts `self`, change the constructor in `HUGSIM/sim/utils/agent_controller.py` as shown below.

```diff
 class ConstantPlanner:
-    def __init__(self):
+    def __init__(self, max_t=None):
         return
```

The reported runs accepted and ignored `max_t`. Leave `update()` and the scenario YAMLs unchanged. Check the [HUGSIM issues](https://github.com/hyzhou404/HUGSIM/issues) for other fixes that apply to your version.

#### Running the benchmarks

**`ENABLE_SEARCH=true` (default)** enables the two-stage search used for the reported scores. Set `ENABLE_SEARCH=false` to run without guidance or reward scoring. Both modes use the world model to plan two consecutive 2 s segments.

```bash
conda activate lagym
export DATA_ROOT="/absolute/path/to/hugsim_workspace"
export ENABLE_SEARCH=true  # Set to false to disable search

# Main evaluation on GPU 0 (436 scenarios by default)
bash scripts/hugsim/run_evaluation.sh

# Supplementary evaluation on GPUs 0 and 1 (345 scenarios)
bash scripts/hugsim/run_evaluation.sh --split 345 0,1
```

To disable search for a single run, prefix the command with `ENABLE_SEARCH=false`.

```bash
ENABLE_SEARCH=false bash scripts/hugsim/run_evaluation.sh 0
ENABLE_SEARCH=false bash scripts/hugsim/run_evaluation.sh --split 345 0,1
```

The [launcher](scripts/hugsim/run_evaluation.sh) starts one worker per GPU. Pass GPU IDs as the first positional argument and an optional output directory as the second, e.g. `bash scripts/hugsim/run_evaluation.sh 0,1 "$PWD/exp/hugsim_436_multi"`. The default output directory is `exp/hugsim_<split>` with search and `exp/hugsim_<split>_no_search` without it.

The client uses the active `python`, and the simulator uses `$DATA_ROOT/HUGSIM/.pixi/envs/default/bin/python`. To override either interpreter, set its path before launch. Setting `LAGYM_PYTHON` lets you skip Conda activation.

```bash
export SIM_PYTHON="/absolute/path/to/hugsim/env/bin/python"
export LAGYM_PYTHON="/absolute/path/to/lagym/env/bin/python"
```

Both splits use the same [runner](scripts/hugsim/hugsim_runner.py). It downloads only the pinned scenario YAML archive for [436](https://huggingface.co/datasets/XDimLab/HUGSIM/blob/38433e301bef99dca09f7bbd10f3145449fb66a2/scenarios.zip) or [345](https://huggingface.co/datasets/XDimLab/HUGSIM/blob/fb8ecd45b6d9377b70c59c2b03804b00a1259cb5/scenarios.zip), verifies its SHA-256, checks local assets and generates `manifest.json` for the full [scenario set](scripts/hugsim/hugsim_scenarios.py). For offline runs, append `--scenarios-zip /path/to/scenarios.zip` for the matching split. Check `prepare_report.json` for missing scene assets.

Use a separate output directory for each split and search setting. To resume, repeat the same command with the same GPU list and unchanged code and inputs. Start a new directory after updating the runner.

#### Reading the results

The runner updates `summary.json` automatically. To rebuild it from saved results without launching HUGSIM, run the following command with the matching split and output directory.

```bash
python scripts/hugsim/hugsim_runner.py summary --split 345 --run-dir exp/hugsim_345
```

Both splits give each completed scenario equal weight. For each scenario, HD-Score is the product of PDMS and RC. The overall HD-Score is the mean of these products. The same rule applies within each difficulty and dataset.

| Benchmark | Default output with search | Reported RC (×100) | Reported HD-Score (×100) |
| --- | --- | ---: | ---: |
| HUGSIM-436 | `exp/hugsim_436/summary.json` | 51.4 | 40.7 |
| HUGSIM-345 | `exp/hugsim_345/summary.json` | 52.8 | 42.1 |

Each `summary.json` stores `nc`, `dac`, `ttc`, `c`, `pdms`, `rc` and `hdscore` on a 0–1 scale. Multiply `overall.rc` and `overall.hdscore` by 100 to compare with the table. Use `by_difficulty.hard.hdscore` or `by_dataset.nuscenes.rc` to inspect a group.

During evaluation, `valid` counts completed scenarios. The `expected` count is always 436 or 345 for the chosen split. Valid zero scores count toward the mean. Failed or pending runs appear in `counts` and `unfinished` and do not contribute to the mean. Groups with no completed scenarios are `null`. Use the overall scores for reporting only when `complete` is `true`.

<a id="data-preparation"></a>
## 📦 Data Preparation

**TODO** — Add instructions for downloading LaGym-Data, organizing files, preparing calibration data, and building the training cache.

<a id="training-recipe"></a>
## ⚙️ Training Recipe

**TODO** — Document world model and reward model training, policy imitation learning, and policy optimization with Tree-GRPO/DPPO.

---

<a id="acknowledgements-citation"></a>
## ❤️ Acknowledgements & Citation

Special thanks to the [WorldEngine](https://github.com/OpenDriveLab/WorldEngine) team for making **LaGym-Data** possible. We used their simulator to render camera sequences along alternative driving trajectories in *navtrain*, capturing views missing from the original recordings.

We also thank the teams behind [NAVSIM](https://github.com/autonomousvision/navsim) for the driving data and evaluation tools, [DINOv2](third_party/dinov2/README.md) for visual encoding, and [HUGSIM](https://github.com/hyzhou404/HUGSIM) for closed-loop evaluation.

The LaGym code is licensed under [Apache 2.0](LICENSE).

If you use LaGym or LaGym-Data in your research, please cite [our paper](https://arxiv.org/abs/2612.48061).

```bibtex
@misc{xie2026lagym,
  title         = {{LaGym}: Optimizing Autonomous Driving through Closed-Loop Interaction with Latent World Models},
  author        = {Xie, Chengen and Tian, Haochen and Xu, Yihong and Boulch, Alexandre and
                   Yang, Zhenjie and Li, Hongyang and Bursuc, Andrei},
  year          = {2026},
  eprint        = {2612.48061},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.48061}
}
```
