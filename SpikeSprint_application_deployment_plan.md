# SpikeSprint: Three Imminent-Hazard Application Deployment Plans

> **Purpose:** This document is an implementation specification for Codex.  
> The goal is to deploy the existing **Spiking Vision Transformer (SViT)** and **SpikeSprint GPU runtime** on three vision-based imminent-hazard workloads:
>
> 1. **Autonomous Driving — Collision Anticipation**
> 2. **Robot Collision Avoidance — Time-to-Collision Forecasting**
> 3. **UAV Obstacle Avoidance — Closed-Loop Vision-to-Control**
>
> The implementation must explicitly expose **elastic SNN outputs at internal timesteps** `T1, T2, ..., Tmax`, measure the **wall-clock latency to each timestep**, and compare them against a **QANN counterpart with the same task head**.
>
> **Important:** Video/environment time and SNN internal timestep are different variables. Do not conflate them.

---

## 0. Overall Implementation Strategy

### 0.1 Recommended repository layout

Implement all application code inside the SpikeSprint repository instead of heavily modifying upstream repositories.

```text
SpikeSprint/
├── spikesprint/
│   ├── models/
│   │   ├── svit_adapter.py
│   │   ├── qann_adapter.py
│   │   └── elastic_output.py
│   ├── runtime/
│   │   ├── latency.py
│   │   └── spike_state.py
│   └── metrics/
│       ├── hazard.py
│       └── latency_stats.py
│
├── applications/
│   ├── autonomous_driving/
│   │   ├── dataset.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── visualize.py
│   │   └── configs/
│   │
│   ├── robot_collision/
│   │   ├── dataset.py
│   │   ├── model.py
│   │   ├── train.py
│   │   ├── evaluate.py
│   │   ├── visualize.py
│   │   └── configs/
│   │
│   └── uav_obstacle/
│       ├── vitfly_adapter/
│       ├── evaluate_offline.py
│       ├── evaluate_closed_loop.py
│       ├── visualize.py
│       └── configs/
│
├── third_party/
│   ├── BADAS-Open/
│   ├── NearCollision/
│   └── vitfly/
│
├── data/
│   ├── nexar/
│   ├── nearcollision/
│   └── vitfly/
│
├── results/
│   ├── autonomous_driving/
│   ├── robot_collision/
│   └── uav_obstacle/
│
└── figures/
    ├── autonomous_driving/
    ├── robot_collision/
    └── uav_obstacle/
```

---

## 0.2 Common software environment

Use the existing SpikeSprint CUDA/PyTorch environment as the main environment for **Nexar** and **NearCollision**.

Recommended additional Python packages:

```bash
pip install \
    numpy pandas scipy scikit-learn \
    matplotlib tqdm pyyaml \
    opencv-python pillow \
    h5py \
    datasets huggingface_hub decord \
    gdown
```

If the SViT implementation depends on them, also install:

```bash
pip install timm einops
```

Do **not** downgrade the main environment to the legacy PyTorch versions used by NearCollision.

ViTFly must use a **separate ROS/Flightmare environment**, described later.

---

## 0.3 Common elastic-inference API

Create a single adapter API for all three applications.

```python
from dataclasses import dataclass
from typing import Any

@dataclass
class ElasticOutput:
    timestep: int
    latency_ms: float
    feature: Any = None
    logits: Any = None
    score: Any = None
    action: Any = None

class ElasticVisionBackbone:
    def reset(self):
        # Reset SNN neuron state for a new visual observation.
        raise NotImplementedError

    def forward_elastic(self, x, max_timestep):
        # Yield T1 -> T2 -> ... -> Tmax without recomputing previous timesteps.
        raise NotImplementedError
```

### Critical correctness rule

For video tasks:

- `frame_idx` / `video_timestamp` = **environment time**.
- `snn_timestep` = **internal SNN computation time**.

For a new input frame/clip, reset the SNN state according to the existing SViT inference semantics.

Do **not** silently carry membrane states across video frames unless that behavior is already part of the trained SViT model.

Temporal context across video frames should be handled by a separate task-level temporal module or cached features.

---

## 0.4 Common latency logging

For every sample/frame, log:

```text
sample_id
video_timestamp_s
snn_timestep
gpu_latency_ms
task_score
alert_threshold
alerted
ground_truth
event_timestamp_s (if available)
```

Output:

```text
results/<task>/predictions.jsonl
results/<task>/latency.csv
results/<task>/summary.json
```

Use CUDA events around **GPU model execution**.

Main latency setting:

```text
batch size = 1
```

Report:

```text
p50
p95
p99
```

For SNN, report:

```text
Latency@T1
Latency@T2
...
Latency@Tmax
```

For QANN, report the single full-inference latency.

---

## 0.5 Fair QANN/SNN comparison

Every application must contain two controlled models:

```text
QANN backbone + SAME task head
SViT backbone + SAME task head
```

The following must be matched whenever possible:

```text
input resolution
video sampling rate
history length
temporal head
prediction head
training split
loss
data augmentation
alert calibration protocol
```

Task-specific strong models such as BADAS-Open are **task-quality references**, not the primary runtime fairness baseline.

---

## 0.6 Training strategy:

1. do not train SNN directly through BPTT
2. using the QANN->SNN conversion method shown in /home/kang_you/AsyncT to obtain SNN.
3. you direct train the QANN with the pretrained weight /home/kang_you/AsyncT/QANN-dyht-6level-78.66.pth by quantization-aware training, rather than train a ANN first, the QANN model is defined in /home/kang_you/AsyncT. Then you using the QANN->SNN conversion method shown in /home/kang_you/AsyncT to obtain SNN. 
4. After training the QANN and converting it to SNN, you need use the bias allocation method to improve the accuracy of SNN at the first time-step with BPTT.
5. If the number of token (197) in each benchmark is different from the original SNN since the input image resolution is high, you need to rescale the input of clip in attention block in QANN by 197/#new token. The definition of the init_scale_factor is below:
```python
class DyHT_Softmax(nn.Module):
    def __init__(self, H, init_alpha=1.0, init_scale_factor=196 / 1600):
        super().__init__()
        self.H = H
        self.alpha_init_value = float(init_alpha)
        self.scale_factor_init_value = float(init_scale_factor)
        self.kernel_size = 3
        self.alpha = nn.Parameter(torch.full((H,), self.alpha_init_value))
        self.gamma = nn.Parameter(torch.ones(1))
        self.lammba = nn.Parameter(torch.ones(1), requires_grad=True)
        self.scale_factor = nn.Parameter(
            torch.ones(1) * self.scale_factor_init_value)

    def reset_parameters(self):
        nn.init.constant_(self.alpha, self.alpha_init_value)
        nn.init.constant_(self.gamma, 1.0)
        nn.init.constant_(self.lammba, 1.0)
        nn.init.constant_(self.scale_factor, self.scale_factor_init_value)

    def extra_repr(self):
        gamma = self.gamma.detach().mean().item()
        lammba = self.lammba.detach().mean().item()
        return (f'DyHT_Softmax(H={self.H}, '
                f'alpha_init={self.alpha_init_value}, '
                f'gamma={gamma:.4f}, lammba={lammba:.4f}, '
                f'scale_factor={self.scale_factor.detach().mean().item():.4f})')

    def forward(self, x):
        return _dyht_softmax_core(
            x * self.scale_factor,
            self.alpha,
            self.gamma,
            self.lammba,
            self.kernel_size)
```
6. please download dataset in /home/kang_you, which has >100GB memory.


# 1. Autonomous Driving — Collision Anticipation

## 1.1 Recommended benchmark

Use:

```text
Nexar Collision Prediction Dataset
```

Primary task:

```text
dashcam video -> collision/near-collision risk
```

This is preferable to deploying a complete autonomous-driving stack because it directly evaluates the paper's main claim:

```text
earlier SNN output -> earlier actionable collision warning
```

### Upstream sources

Dataset:

```text
https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction
```

Strong public model:

```text
https://github.com/getnexar/BADAS-Open
```

BADAS model weights:

```text
https://huggingface.co/nexar-ai/BADAS-Open
```

---

## 1.2 Data to download

The Nexar dataset contains dashcam videos and metadata including:

```text
label
time_of_event
time_of_alert
light_conditions
weather
scene
time_to_accident
```

Download it locally with `huggingface_hub`:

```bash
mkdir -p data/nexar

python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="nexar-ai/nexar_collision_prediction",
    repo_type="dataset",
    local_dir="data/nexar",
)
PY
```

Keep the raw download immutable.

Create:

```text
data/nexar/raw/
data/nexar/cache/
data/nexar/splits/
```

---

## 1.3 Install/reproduce the strong BADAS baseline

Clone BADAS:

```bash
mkdir -p third_party
git clone https://github.com/getnexar/BADAS-Open.git third_party/BADAS-Open
pip install -e third_party/BADAS-Open
```

Verify basic inference before modifying anything:

```bash
python third_party/BADAS-Open/examples/basic_inference.py
```

If that example assumes a local video path, add one Nexar video as input.

BADAS should be used for:

```text
task-quality reference
collision probability visualization
sanity-checking the Nexar data pipeline
```

Do not use BADAS runtime as the primary apples-to-apples SNN/QANN runtime comparison.

---

## 1.4 Dataset loader

Implement:

```text
applications/autonomous_driving/dataset.py
```

The loader must return:

```python
{
    "video_id": str,
    "frames": Tensor,
    "label": int,
    "time_of_event": float | None,
    "time_of_alert": float | None,
    "fps": float,
}
```

### Data split

Keep the official test data untouched.

From the available labeled training data, create a deterministic internal split:

```text
80% train
20% validation
```

Stratify by positive/negative label and save the exact split to:

```text
data/nexar/splits/train.json
data/nexar/splits/val.json
```

Use a fixed random seed.

The validation split is used for:

```text
alert-threshold calibration
early-warning analysis
visualization selection
```

---

## 1.5 Video sampling

Use a simple fixed streaming configuration first:

```text
target FPS: 8
history length: 16 frames
image resolution: 224 x 224
```

### Important implementation detail

Do not wait for 16 new frames every inference.

Use a streaming ring buffer:

```text
past frame features -> cached
current frame        -> elastic SViT computation
```

At environment time `t`, maintain:

```text
z[t-15], ..., z[t-1]
```

as cached **final** features.

For the new frame:

```text
z_t^(T1)
z_t^(T2)
...
z_t^(Tmax)
```

are generated progressively.

At each SNN timestep `k`, construct:

```text
[z[t-15], ..., z[t-1], z_t^(k)]
```

and run the same lightweight temporal prediction head.

Once `Tmax` finishes:

```text
cache z_t^(Tmax)
```

for the next video frame.

This design exposes early SNN information without recomputing all historical frames.

---

## 1.6 Model architecture

Implement:

```text
SViT-B -> feature pooling -> TemporalRiskHead -> collision probability
```

Recommended feature interface:

```text
SViT output patch tokens
      ->
mean pooling or CLS token
      ->
768-D vector
```

Recommended temporal head:

```text
16 x 768
  ->
2-layer GRU OR lightweight temporal Conv1D
  ->
MLP
  ->
collision probability
```

For deterministic recomputation at every SNN timestep, prefer either:

```text
Temporal Conv1D + MLP
```

or a GRU recomputed from the cached feature sequence.

Do not advance one persistent GRU hidden state multiple times for the same video frame when evaluating `T1`, `T2`, ..., `Tmax`.

---

## 1.7 Training target

Use Nexar's temporal annotations to construct a direct early-warning target. 

For positive video:

```text
t < time_of_alert            -> safe target
time_of_alert <= t <= event  -> hazard target
```

For normal video:

```text
all timestamps -> safe target
```

Use the same target construction for QANN and SNN.

Primary loss:

```text
binary cross entropy
```

### Main experiment integrity rule

For the first experiment, do **not** introduce special early-timestep supervision.

Recommended main setting:

```text
train task head with final SNN timestep features
evaluate exactly the same head on T1/T2/.../Tmax
```

This directly tests:

```text
safety-relevant information naturally emerges before full semantic accuracy
```

Optional multi-timestep supervision can be a later ablation.

---

## 1.8 Alert protocol

For every model, select threshold only on validation data.

Run two operating points.

### Operating point A

```text
fixed hazard recall = 95%
```

Compare:

```text
false-positive rate
warning lead time
response latency
```

### Operating point B

```text
fixed false-positive rate = 1%
```

Compare:

```text
hazard recall
warning lead time
response latency
```

This prevents the early-warning result from being explained by simply lowering the SNN threshold.

---

## 1.9 Metrics

Implement:

```text
AP
AUC
AP@0.5s before event
AP@1.0s before event
AP@1.5s before event
hazard recall
false-positive rate
```

For a video frame at time `t_frame` and SNN timestep `k`:

```text
response_time = t_frame + measured_latency_to_Tk
```

For positive samples:

```text
WLT = time_of_event - response_time
```

Primary comparisons:

```text
QANN WLT
SNN T1 WLT
SNN T2 WLT
SNN Tmax WLT
SpikeSprint-scheduled T1 WLT
```

Also report:

```text
ΔWLT = WLT_SpikeSprint - WLT_QANN
```

in milliseconds.

---

## 1.10 Required visualization

Create:

```text
applications/autonomous_driving/visualize.py
```

For each selected positive video, generate one figure containing:

### Top row

Four to six actual dashcam frames:

```text
safe
hazard becoming visible
ground-truth alert region
SNN alert
QANN alert
collision / near-collision
```

### Bottom plot

Plot over environment time:

```text
SNN-T1 risk score
SNN-T2 risk score
SNN-Tmax risk score
QANN risk score
alert threshold
```

Vertical markers:

```text
ground-truth time_of_alert
SNN first alert
QANN first alert
time_of_event
```

Output:

```text
figures/autonomous_driving/example_<id>.pdf
figures/autonomous_driving/example_<id>.png
figures/autonomous_driving/example_<id>.mp4
```

---

## 1.11 Acceptance criteria

```text
[ ] Nexar dataset downloads and parses successfully
[ ] BADAS baseline runs on at least one Nexar video
[ ] QANN controlled baseline trains/evaluates
[ ] SViT controlled model trains/evaluates
[ ] T1/T2/.../Tmax predictions are exported
[ ] CUDA latency is logged for every timestep
[ ] threshold calibration is reproducible
[ ] AP/FPR/Recall/WLT are reported
[ ] at least 5 publication-quality qualitative examples are generated
```

---

# 2. Robot Collision Avoidance — Time-to-Collision Forecasting

## 2.1 Recommended benchmark

Use:

```text
NearCollision
```

Task:

```text
monocular RGB sequence -> Time-to-Collision (TTC)
```

The scene contains a mobile robot approaching nearby pedestrians.

This task is especially suitable for SpikeSprint because:

```text
early timestep:
    exact TTC may still be inaccurate
    BUT dangerous proximity may already be identifiable

late timestep:
    TTC regression converges toward full QANN accuracy
```

### Upstream repository

```text
https://github.com/aashi7/NearCollision
```

---

## 2.2 Important legacy-code warning

The original repository was written for:

```text
Python 3.6
PyTorch 0.4
```

Do **not** reproduce the entire legacy environment.

Instead use the upstream repo as:

```text
dataset schema reference
pretrained-model reference
original baseline reference
preprocessing reference
```

Port the dataset loader and model to current PyTorch inside SpikeSprint.

---

## 2.3 Clone the repository

```bash
mkdir -p third_party
git clone https://github.com/aashi7/NearCollision.git third_party/NearCollision
```

---

## 2.4 Download the dataset

Official raw dataset folder:

```text
https://drive.google.com/drive/folders/1tAywlmXA3iDJtggUIP3FFh0RoBXtH1Qu
```

Official preprocessed HDF5 folder:

```text
https://drive.google.com/drive/folders/1uJ3AEIyaUTtOY4t8w4N0eAbiw7PJkOOl
```

Try:

```bash
mkdir -p data/nearcollision/raw
mkdir -p data/nearcollision/h5

gdown --folder \
  https://drive.google.com/drive/folders/1tAywlmXA3iDJtggUIP3FFh0RoBXtH1Qu \
  -O data/nearcollision/raw

gdown --folder \
  https://drive.google.com/drive/folders/1uJ3AEIyaUTtOY4t8w4N0eAbiw7PJkOOl \
  -O data/nearcollision/h5
```

If Drive rate limiting prevents `gdown`, manually download the same public folders once.

Prefer the preprocessed HDF5 files for the first implementation.

---

## 2.5 Inspect and normalize HDF5 format

Create:

```text
applications/robot_collision/inspect_h5.py
```

The original training code expects keys similar to:

```text
rgb
labels
Mean
Variance
```

and uses six RGB frames per sample.

Run:

```bash
python applications/robot_collision/inspect_h5.py \
    --root data/nearcollision/h5
```

The script must:

```text
list all .h5 files
print every key and tensor shape
identify train/test files
save a schema report
```

Output:

```text
results/robot_collision/h5_schema.txt
```

Do not hard-code legacy absolute paths.

---

## 2.6 Modern dataset loader

Implement:

```text
applications/robot_collision/dataset.py
```

Target sample:

```python
{
    "sample_id": str,
    "frames": Tensor[6, 3, 224, 224],
    "ttc": float,
}
```

Use identical normalization for QANN and SNN.

---

## 2.7 Model architecture

Replace the original VGG frame encoder with SViT-B:

```text
6 RGB frames
   ->
shared SViT-B frame encoder
   ->
6 x 768 feature vectors
   ->
temporal aggregation
   ->
MLP
   ->
scalar TTC
```

Temporal aggregation preference:

```text
1. lightweight temporal Conv1D
2. small GRU
3. concatenation + MLP
```

Keep the temporal head identical for QANN and SNN.

---

## 2.8 Elastic streaming mode

For offline task-quality evaluation:

```text
run all six frames at T1
run all six frames at T2
...
run all six frames at Tmax
```

For realistic latency evaluation, implement streaming caching.

Cache final features for the previous five frames:

```text
z[t-5], ..., z[t-1]
```

For current frame:

```text
z_t^(T1)
z_t^(T2)
...
z_t^(Tmax)
```

At every internal timestep:

```text
[z[t-5], ..., z[t-1], z_t^(Tk)]
    ->
same temporal head
    ->
TTC prediction
```

Use this as the preferred paper response-latency measurement.

The QANN baseline must use the same cached-history protocol.

---

## 2.9 Training
Primary loss:

```text
MSE
```

Main experiment:

```text
train using full/final SNN features
evaluate T1/T2/.../Tmax without early-timestep supervision
```

Optional later ablation:

```text
multi-timestep regression supervision
```

---

## 2.10 Hazard conversion

Convert continuous TTC into safety decisions:

```text
critical hazard: TTC < 1.0 s
warning hazard:  TTC < 2.0 s
```

For each SNN timestep compute:

```text
Recall(TTC < 1s)
Recall(TTC < 2s)
FPR(TTC >= threshold)
```

---

## 2.11 Metrics

Regression:

```text
TTC MAE
TTC RMSE
```

Safety:

```text
Recall@TTC<1s
Recall@TTC<2s
FPR@TTC>=1s
FPR@TTC>=2s
```

System:

```text
Latency@T1
Latency@T2
...
Latency@Tmax
QANN latency
p50/p95/p99
```

Key result to test:

```text
T1:
    TTC numerical error may still be large
    hazard recall is already high

Tmax:
    TTC quality approaches QANN
```

---

## 2.12 Strong baselines

### Controlled runtime baseline

```text
QANN-B + identical temporal head
```

### Task-quality baseline

```text
original NearCollision six-image VGG model
```

Port the original model to current PyTorch, or load the published checkpoint if compatible.

---

## 2.13 Required visualization

For each example:

### Top

Six input frames:

```text
person far -> approaching -> near -> imminent near-collision
```

### Bottom

Plot:

```text
ground-truth TTC
SNN-T1 predicted TTC
SNN-T2 predicted TTC
SNN-Tmax predicted TTC
QANN predicted TTC
```

Horizontal hazard thresholds:

```text
TTC = 2.0 s
TTC = 1.0 s
```

Explicitly highlight cases where:

```text
T1 is numerically inaccurate
but already lies on the correct side of the hazard threshold
```

Output:

```text
figures/robot_collision/example_<id>.pdf
figures/robot_collision/example_<id>.png
```

---

## 2.14 Acceptance criteria

```text
[ ] official NearCollision data downloaded
[ ] HDF5 schema inspected
[ ] current-PyTorch dataloader works
[ ] original VGG baseline reproduced or ported
[ ] controlled QANN-B model works
[ ] controlled SViT-B model works
[ ] T1/T2/.../Tmax TTC values exported
[ ] streaming feature-cache mode works
[ ] MAE/RMSE and TTC hazard metrics reported
[ ] p50/p95/p99 response latency reported
[ ] at least 5 qualitative TTC figures generated
```

---

# 3. UAV Obstacle Avoidance — Closed-Loop ViTFly

## 3.1 Recommended benchmark

Use:

```text
ViTFly
```

Official repository:

```text
https://github.com/anish-bhattacharya/vitfly
```

Task:

```text
depth image -> visual policy -> desired UAV velocity
```

Benchmark role:

```text
Nexar / NearCollision:
    offline early-warning evidence

ViTFly:
    closed-loop evidence that earlier visual computation changes avoidance behavior
```

---

## 3.2 Environment isolation

Do not install ViTFly/ROS dependencies into the main SpikeSprint environment.

Use a dedicated setup:

```text
Ubuntu 20.04
ROS Noetic
catkin workspace
Flightmare
Unity renderer
```

Recommended deployment split:

```text
RTX 4090 workstation:
    Flightmare/Unity simulation
    training
    closed-loop evaluation

Jetson AGX Orin:
    standalone SViT/SpikeSprint response-latency evaluation
    optional later ROS deployment
```

Do not require full Flightmare-on-Orin for the paper.

---

## 3.3 Clone and build

```bash
mkdir -p ~/catkin_ws/src
cd ~/catkin_ws

catkin init
catkin config --extend /opt/ros/$ROS_DISTRO
catkin config --merge-devel
catkin config --cmake-args \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_FLAGS=-fdiagnostics-color

cd ~/catkin_ws/src
git clone https://github.com/anish-bhattacharya/vitfly.git
cd vitfly
```

---

## 3.4 Files to download

Official ViTFly data share:

```text
https://upenn.app.box.com/v/ViT-quad-datashare
```

Password:

```text
vitfly2025
```

Download:

```text
environments.tar        ~1 GB
flightrender.tar        ~450 MB
pretrained_models.tar   ~50 MB
data.zip                ~2.5 GB
```

Extract:

```bash
cd ~/catkin_ws/src/vitfly

tar -xvf <path/to/environments.tar> \
    -C flightmare/flightpy/configs/vision

tar -xvf <path/to/flightrender.tar> \
    -C flightmare/flightrender

tar -xvf <path/to/pretrained_models.tar> \
    -C models

mkdir -p training/datasets/data training/logs
unzip <path/to/data.zip> -d training/datasets/data
```

The training data contains expert trajectories with:

```text
depth images
velocity commands
orientation
telemetry
```

---

## 3.5 Build dependencies

```bash
cd ~/catkin_ws/src/vitfly
bash setup_ros.bash

cd ~/catkin_ws
catkin build
source devel/setup.bash
```

First reproduce the unmodified simulator.

---

## 3.6 Reproduce official baseline

Configure:

```text
flightmare/flightpy/configs/vision/config.yaml
```

Smoke test:

```bash
cd ~/catkin_ws/src/vitfly
bash launch_evaluation.bash 1 vision
```

Then:

```bash
bash launch_evaluation.bash 100 vision
```

The execution path is:

```text
depth image
   ->
envtest/ros/run_competition.py
   ->
envtest/ros/user_code.py
   ->
desired velocity command
```

Main SpikeSprint integration point:

```text
envtest/ros/user_code.py
```

---

## 3.7 Train/retrain baseline

Official training command:

```bash
python training/train.py \
    --config training/config/train.txt
```


Before SViT integration reproduce: 

```text
ViT
ViT + LSTM
```

from released checkpoints.

---

## 3.8 SViT integration

Create:

```text
applications/uav_obstacle/vitfly_adapter/spikesprint_policy.py
```

Expose it through:

```text
third_party/vitfly/envtest/ros/user_code.py
```

Pipeline:

```text
depth image
   ->
SViT-B
   ->
existing ViTFly LSTM/control head
   ->
desired velocity command
```

### Depth adaptation

If SViT expects RGB, initially use:

```python
rgb_like_depth = depth.repeat(3, 1, 1)
```

This avoids changing the SViT architecture.

A one-channel patch embedding is an optional later experiment.

---

## 3.9 Elastic control modes

Implement:

### QANN

```text
full inference
-> publish one velocity command
```

### SNN Full

```text
wait until Tmax
-> publish final velocity command
```

### SpikeSprint Elastic

```text
T1 completes
-> publish T1 command immediately

continue T2...Tmax
-> optionally publish refined commands
```

Timestamp:

```text
depth-frame arrival
T1 output
T2 output
...
Tmax output
```

Primary timing metric:

```text
Time-to-First-Control-Output
```

and, if a robust rule can be defined:

```text
Time-to-First-Evasive-Command
```

---

## 3.10 Optional conservative early-action gate

If raw T1 velocity is too noisy, define a fixed gate using validation simulation only.

Example concept:

```text
large lateral command
OR
strong forward slowdown
```

Do not tune it on test environments.

Apply the same rule to all relevant SNN variants.

Do not add a complex planner.

---

## 3.11 Closed-loop evaluation

Evaluate:

```text
3 m/s
5 m/s
7 m/s
```

Use identical environment seeds across methods.

Target at least:

```text
100 trials / method / speed
```

if computationally feasible.

Compare:

```text
official ViT
official ViT+LSTM
controlled QANN
SViT full timestep
SpikeSprint elastic
SpikeSprint elastic + spike scheduling
```

---

## 3.12 Metrics

System:

```text
Time-to-First-Control-Output
Time-to-First-Evasive-Command
Latency@T1
Latency@T2
...
Latency@Tmax
p50/p95/p99
```

Closed loop:

```text
success rate
collision/crash rate
trial completion
trajectory completion time
```

If simulator state is readily available, also add:

```text
minimum obstacle clearance
path length
```

Only add metrics that can be derived from existing simulator state.

---

## 3.13 Logging

One CSV per trial:

```text
trial_id
environment_id
flight_speed
frame_timestamp
snn_timestep
model_latency_ms
vx
vy
vz
crashed
```

If available:

```text
x
y
z
minimum_clearance
```

Output:

```text
results/uav_obstacle/trials/<trial_id>.csv
results/uav_obstacle/summary.csv
```

---

## 3.14 Required visualization

ViTFly exposes a debug stream with the depth image and predicted velocity arrow.

Record:

```text
/debug_img1
```

and relevant state/command topics discovered from the evaluation code.

Generate synchronized panels.

### Left

```text
depth frame
velocity arrow
T1/T2/Tmax
response timestamp
```

### Right

Top-down trajectory:

```text
obstacles
QANN trajectory
SNN-full trajectory
SpikeSprint-elastic trajectory
```

Mark:

```text
first evasive response
closest approach
collision point if applicable
```

Output:

```text
figures/uav_obstacle/trial_<id>.mp4
figures/uav_obstacle/trial_<id>.pdf
```

---

## 3.15 Acceptance criteria

```text
[ ] stock ViTFly simulator builds
[ ] released ViT/ViT+LSTM checkpoint runs
[ ] repeated stock evaluation runs unattended
[ ] SViT policy replaces the visual backbone
[ ] T1/T2/.../Tmax commands are exposed
[ ] T1 is physically published before Tmax finishes
[ ] QANN and SNN use the same control head
[ ] identical environment seeds are replayable
[ ] trial statistics export automatically
[ ] qualitative depth + trajectory visualization works
```

---

# 4. Unified Paper Evaluation Protocol

Use a common experimental structure.

## 4.1 Controlled QANN baseline

For every application:

```text
QANN-B backbone
+ identical task head
+ identical preprocessing
```

This is the main latency baseline.

## 4.2 Controlled SNN baseline

Use:

```text
reference SNN runtime
SpikeSprint without spike scheduling
SpikeSprint with spike scheduling
```

## 4.3 Task-level strong baseline

Use as task-quality references:

```text
Nexar          -> BADAS-Open
NearCollision  -> original multi-stream VGG
ViTFly         -> official ViT + LSTM
```

Do not use architecture differences in these strong baselines to make the main GPU speedup claim.

## 4.4 Per-timestep output

For every SNN application export:

```text
T1 quality
T2 quality
...
Tmax quality

T1 latency
T2 latency
...
Tmax latency
```

The intended paper result is:

```text
full task accuracy:
    improves progressively with timestep

hazard/action quality:
    becomes usable much earlier
```

---

# 5. Minimum Results Required for the Paper

## Autonomous driving

```text
Method
AP@0.5s
AP@1.0s
AP@1.5s
Hazard Recall
FPR
p50/p95/p99 Response Latency
Warning Lead Time
```

## Robot collision

```text
Method
TTC MAE
TTC RMSE
Recall@TTC<1s
Recall@TTC<2s
p50/p95/p99 Response Latency
```

## UAV

```text
Method
Flight Speed
Success Rate
Collision Rate
Time-to-First-Control
p50/p95/p99 Latency
```

---

# 6. Recommended Codex Implementation Order

## Phase 1 — Common infrastructure

```text
1. ElasticVisionBackbone
2. QANN adapter
3. SViT adapter
4. CUDA latency logger
5. result writer
```

## Phase 2 — Nexar

```text
1. download/parse data
2. reproduce BADAS inference
3. controlled QANN
4. controlled SViT
5. temporal risk head
6. elastic evaluation
7. visualization
```

## Phase 3 — NearCollision

```text
1. download/inspect HDF5
2. modern dataloader
3. port original VGG baseline
4. QANN/SViT TTC models
5. streaming feature cache
6. TTC visualization
```

## Phase 4 — ViTFly

```text
1. reproduce untouched simulator
2. reproduce ViT+LSTM
3. wrap SViT
4. elastic command publication
5. closed-loop trials
6. trajectory visualization
```

---

# 7. Non-Negotiable Engineering Constraints

1. **Do not report T1 latency by running full-T inference first.**
   T1 must become physically available before T2.

2. **Do not recompute T1 from scratch to obtain T2.**
   Elastic inference must continue incrementally.

3. **Use the same history-caching strategy for QANN and SNN.**

4. **Never tune alert thresholds on test data.**

5. **Keep environment/video time and SNN internal timestep separate in logs.**

6. **Use batch size 1 for primary response-latency results.**

7. **Report p50, p95, and p99.**

8. **Keep the application head identical between controlled QANN and SNN.**

9. **Use task-specific strong baselines for task quality, not for the primary runtime speedup claim.**

10. **Run ViTFly closed-loop experiments in simulation for the paper.**

---

# 8. Source Repositories and Data

```text
Nexar dataset:
https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction

BADAS-Open:
https://github.com/getnexar/BADAS-Open

BADAS model:
https://huggingface.co/nexar-ai/BADAS-Open

NearCollision:
https://github.com/aashi7/NearCollision

NearCollision raw data:
https://drive.google.com/drive/folders/1tAywlmXA3iDJtggUIP3FFh0RoBXtH1Qu

NearCollision HDF5:
https://drive.google.com/drive/folders/1uJ3AEIyaUTtOY4t8w4N0eAbiw7PJkOOl

ViTFly:
https://github.com/anish-bhattacharya/vitfly

ViTFly data/resources:
https://upenn.app.box.com/v/ViT-quad-datashare
password: vitfly2025
```
