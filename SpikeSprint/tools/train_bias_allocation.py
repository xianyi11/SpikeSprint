#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASYNCT_ROOT = Path("/home/kang_you/AsyncT")
for root in (PROJECT_ROOT, ASYNCT_ROOT):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

import spike_quan_layer as spike_quan_layer_module
from spike_quan_wrapper_ICML import SNNWrapper_MS

from applications.autonomous_driving.dataset import NexarWindowDataset
from applications.robot_collision.dataset import NearCollisionH5Dataset
from applications.uav_obstacle.dataset import ViTFlyFrameDataset
from spikesprint.models.application_factory import build_application_model, load_application_state
from spikesprint.models.binary_adapter import _imports, deployment_bias_allocator_keys
from spikesprint.models.qann_adapter import QANNFeatureAdapter, load_asynct_qann_backbone
from spikesprint.resolution import image_size_from_config


def _datasets(task: str, config: dict):
    image_size = image_size_from_config(config)
    if task == "nexar":
        common = dict(
            target_fps=float(config["target_fps"]),
            history=int(config["history"]),
            windows_per_video=int(config["windows_per_video"]),
        )
        root = Path(config["data_root"])
        splits = Path(config["split_root"])
        return (
            NexarWindowDataset(root, splits / "train.json", image_size=image_size, **common),
            NexarWindowDataset(root, splits / "val.json", image_size=image_size, **common),
        )
    if task == "nearcollision":
        return (
            NearCollisionH5Dataset(config["train_h5"], image_size=image_size),
            NearCollisionH5Dataset(config["validation_h5"], image_size=image_size),
        )
    return (
        ViTFlyFrameDataset(config["data_root"], config["split_file"], "train", image_size=image_size),
        ViTFlyFrameDataset(config["data_root"], config["split_file"], "val", image_size=image_size),
    )


def _trajectory_ranges(dataset: ViTFlyFrameDataset) -> list[tuple[str, int, int]]:
    ranges = []
    previous = None
    start = 0
    for index, (trajectory, _, _) in enumerate(dataset.samples):
        if previous is not None and trajectory != previous:
            ranges.append((previous, start, index))
            start = index
        previous = trajectory
    if previous is not None:
        ranges.append((previous, start, len(dataset)))
    return ranges


class TrajectoryChunkSampler(Sampler[list[int]]):
    """Keep recurrent state valid while still shuffling trajectory order."""

    def __init__(
        self,
        dataset: ViTFlyFrameDataset,
        chunk_size: int,
        *,
        shuffle: bool,
        seed: int,
    ) -> None:
        self.ranges = _trajectory_ranges(dataset)
        self.chunk_size = chunk_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        ranges = list(self.ranges)
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(ranges)
        for _, start, end in ranges:
            for offset in range(start, end, self.chunk_size):
                yield list(range(offset, min(offset + self.chunk_size, end)))

    def __len__(self) -> int:
        return sum(
            (end - start + self.chunk_size - 1) // self.chunk_size
            for _, start, end in self.ranges
        )


class NexarCurrentObservationDataset(Dataset):
    """Use cached history features and decode only the trainable current frame."""

    def __init__(self, dataset: NexarWindowDataset) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        return self.dataset.current_observation(index)


def _task_prediction(
    task: str,
    head,
    features: torch.Tensor,
    batch: dict,
    device,
    hidden=None,
):
    if task in ("nexar", "nearcollision"):
        batch_size, history = features.shape[:2]
        prediction = head(features.reshape(batch_size, history, 768)).squeeze(-1)
        key = "label" if task == "nexar" else "ttc"
        return prediction, batch[key].to(device, non_blocking=True), None
    prediction, next_hidden = head(
        features[None],
        batch["desired_velocity"].to(device, non_blocking=True)[None],
        batch["quaternion"].to(device, non_blocking=True)[None],
        hidden,
    )
    return prediction[0], batch["velocity"].to(device, non_blocking=True), next_hidden


def _visual_input(task: str, batch: dict, device) -> torch.Tensor:
    key = "depth_rgb" if task == "vitfly" else "frames"
    images = batch[key].to(device, non_blocking=True)
    return images.flatten(0, 1) if images.ndim == 5 else images


def _pad_to_model_size(images: torch.Tensor, snn) -> torch.Tensor:
    """Mirror the deployment adapter's patch-alignment padding."""

    model = getattr(snn, "model", snn)
    target_height, target_width = getattr(
        model, "_spikesprint_model_size", images.shape[-2:]
    )
    pad_height = int(target_height) - images.shape[-2]
    pad_width = int(target_width) - images.shape[-1]
    if pad_height < 0 or pad_width < 0:
        raise ValueError(
            "bias-allocation input exceeds the configured model size: "
            f"input={tuple(images.shape[-2:])}, "
            f"model={(int(target_height), int(target_width))}"
        )
    return F.pad(images, (0, pad_width, 0, pad_height)) if pad_height or pad_width else images


def _streaming_cumulative_features(
    task: str,
    snn,
    batch: dict,
    device,
    past_feature_cache: torch.Tensor | None = None,
):
    """Keep gradients only for the current frame in temporal streaming tasks."""

    if task == "vitfly":
        images = _pad_to_model_size(_visual_input(task, batch, device), snn)
        return snn(images, verbose=True)[3]
    frames = _pad_to_model_size(
        batch["frames"].to(device, non_blocking=True), snn
    )
    if task == "nexar" and past_feature_cache is not None:
        indices = batch["dataset_index"].to(
            past_feature_cache.device, dtype=torch.long, non_blocking=True
        )
        past = past_feature_cache.index_select(0, indices)[:, :-1]
        current = snn(frames[:, -1], verbose=True)[3]
        return torch.stack(
            [torch.cat((past, feature[:, None]), dim=1) for feature in current], dim=0
        )
    past_features = []
    with torch.no_grad():
        for frame_index in range(frames.shape[1] - 1):
            cumulative = snn(frames[:, frame_index], verbose=True)[3]
            past_features.append(cumulative[-1].detach())
    current = snn(frames[:, -1], verbose=True)[3]
    past = torch.stack(past_features, dim=1)
    return torch.stack(
        [torch.cat((past, feature[:, None]), dim=1) for feature in current], dim=0
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="T1 bias-allocation BPTT for an application SNN")
    parser.add_argument("--task", choices=("nexar", "nearcollision", "vitfly"), required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qann-checkpoint", type=Path, required=True)
    parser.add_argument("--source-checkpoint", type=Path, default=ASYNCT_ROOT / "QANN-dyht-6level-78.66.pth")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--timesteps", type=int, default=4)
    parser.add_argument("--target-timestep", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-train-batches", type=int, default=4000)
    parser.add_argument("--max-validation-batches", type=int, default=0)
    parser.add_argument(
        "--feature-cache",
        type=Path,
        help="Optional exact-QANN feature cache used for Nexar history frames.",
    )
    parser.add_argument("--vitfly-chunk-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--validation-batch-size", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Export/evaluate the zero-allocation schedule for an ablation.",
    )
    args = parser.parse_args()
    if not 1 <= args.target_timestep <= args.timesteps:
        raise ValueError("target timestep must lie in [1,timesteps]")

    config = yaml.safe_load(args.config.read_text())
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    checkpoint = torch.load(args.qann_checkpoint, map_location="cpu", weights_only=False)
    qann, _ = load_asynct_qann_backbone(
        args.source_checkpoint,
        device=device,
        image_size=image_size_from_config(config),
        train=False,
    )
    application = build_application_model(args.task, QANNFeatureAdapter(qann), config)
    load_application_state(application, checkpoint)
    qann = application.backbone.backbone
    # Bias allocation must see the same dequantized W4 weights as the deployed
    # P3/S11.1 graphs. Training allocators on FP32 weights creates schedules
    # that look good in the wrapper but do not transfer to the native runtime.
    evaluation, _, _, _ = _imports()
    weight_report, _ = evaluation.quantize_weights_(
        qann,
        bits=4,
        granularity="per_channel_mse",
        scope="all",
        keep_bundle=False,
    )
    head = application.head.to(device)
    for parameter in head.parameters():
        parameter.requires_grad_(False)

    cfg = SimpleNamespace(model="vit_base_patch16", dataset=args.task)
    spike_quan_layer_module.apply_bias_allocation_forward = True
    spike_quan_layer_module.bias_type = "channel"
    snn = SNNWrapper_MS(
        ann_model=qann,
        cfg=cfg,
        time_step=args.timesteps,
        Encoding_type="rate",
        level=6,
        neuron_type="ST-BIF",
        model_name="vit_base_patch16",
        is_softmax=False,
        record_inout=False,
        suppress_over_fire=False,
        step=2,
    ).to(device)
    deployable_allocators = deployment_bias_allocator_keys()
    found_allocators: set[str] = set()
    for name, parameter in snn.named_parameters():
        allocator_name = name.removeprefix("model.")
        trainable_allocator = allocator_name in deployable_allocators
        parameter.requires_grad_(trainable_allocator)
        if trainable_allocator:
            found_allocators.add(allocator_name)
    missing_allocators = sorted(deployable_allocators - found_allocators)
    if missing_allocators:
        raise RuntimeError(
            f"SNN conversion misses deployable allocators: {missing_allocators[:8]}"
        )
    trainable = [parameter for parameter in snn.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("conversion exposed no biasAllocator parameters")
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.0)
    train_set, validation_set = _datasets(args.task, config)
    workers = int(config.get("num_workers", 4))
    train_sampler = None
    validation_sampler = None
    if args.task == "vitfly":
        train_sampler = TrajectoryChunkSampler(
            train_set,
            args.vitfly_chunk_size,
            shuffle=True,
            seed=args.seed,
        )
        validation_sampler = TrajectoryChunkSampler(
            validation_set,
            args.vitfly_chunk_size,
            shuffle=False,
            seed=args.seed,
        )
        train_loader = DataLoader(
            train_set,
            batch_sampler=train_sampler,
            num_workers=workers,
            pin_memory=True,
        )
        validation_loader = DataLoader(
            validation_set,
            batch_sampler=validation_sampler,
            num_workers=workers,
            pin_memory=True,
        )
    else:
        loader_train_set = (
            NexarCurrentObservationDataset(train_set)
            if args.task == "nexar" and args.feature_cache is not None
            else train_set
        )
        loader_validation_set = (
            NexarCurrentObservationDataset(validation_set)
            if args.task == "nexar" and args.feature_cache is not None
            else validation_set
        )
        train_loader = DataLoader(
            loader_train_set,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=workers,
            pin_memory=True,
        )
        validation_loader = DataLoader(
            loader_validation_set,
            batch_size=args.validation_batch_size,
            shuffle=False,
            num_workers=workers,
            pin_memory=True,
        )
    train_past_cache = None
    validation_past_cache = None
    if args.feature_cache is not None:
        if args.task != "nexar":
            raise ValueError("--feature-cache is only used by the Nexar history path")
        train_path = args.feature_cache / "nexar_train_fp16.pt"
        validation_path = args.feature_cache / "nexar_val_fp16.pt"
        train_payload = torch.load(train_path, map_location="cpu", weights_only=True)
        validation_payload = torch.load(
            validation_path, map_location="cpu", weights_only=True
        )
        if len(train_payload["features"]) != len(train_set):
            raise ValueError(f"stale Nexar training feature cache: {train_path}")
        if len(validation_payload["features"]) != len(validation_set):
            raise ValueError(f"stale Nexar validation feature cache: {validation_path}")
        train_past_cache = train_payload["features"].to(device)
        validation_past_cache = validation_payload["features"].to(device)
    loss_fn = F.binary_cross_entropy_with_logits if args.task == "nexar" else F.mse_loss
    if args.skip_training:
        train_loader = ()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best = float("inf")

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        snn.train()
        # The frozen head still participates in autograd so gradients can
        # reach the SNN allocator. cuDNN refuses LSTM backward from eval mode;
        # training mode with recurrent dropout disabled is numerically the
        # same deterministic head used at inference.
        head.train()
        if args.task == "vitfly":
            head.lstm.dropout = 0.0
        previous_trajectory = None
        hidden = None
        train_samples_seen = 0
        for index, batch in enumerate(train_loader):
            if args.max_train_batches > 0 and index >= args.max_train_batches:
                break
            optimizer.zero_grad(set_to_none=True)
            if args.task == "vitfly":
                trajectories = {
                    value.split(":", 1)[0] for value in batch["sample_id"]
                }
                if len(trajectories) != 1:
                    raise RuntimeError("ViTFly chunk crosses a trajectory boundary")
                trajectory = trajectories.pop()
                if trajectory != previous_trajectory:
                    hidden = None
                    previous_trajectory = trajectory
                elif hidden is not None:
                    hidden = tuple(value.detach() for value in hidden)
            cumulative = _streaming_cumulative_features(
                args.task, snn, batch, device, train_past_cache
            )
            feature = cumulative[args.target_timestep - 1]
            prediction, target, hidden = _task_prediction(
                args.task, head, feature, batch, device, hidden
            )
            loss = loss_fn(prediction, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            train_samples_seen += len(target)

        snn.eval()
        head.eval()
        total = 0.0
        count = 0
        validation_samples_seen = 0
        previous_trajectory = None
        hidden = None
        with torch.inference_mode():
            for index, batch in enumerate(validation_loader):
                if (
                    args.max_validation_batches > 0
                    and index >= args.max_validation_batches
                ):
                    break
                cumulative = _streaming_cumulative_features(
                    args.task, snn, batch, device, validation_past_cache
                )
                if args.task == "vitfly":
                    trajectories = {
                        value.split(":", 1)[0] for value in batch["sample_id"]
                    }
                    if len(trajectories) != 1:
                        raise RuntimeError("ViTFly chunk crosses a trajectory boundary")
                    trajectory = trajectories.pop()
                    if trajectory != previous_trajectory:
                        hidden = None
                        previous_trajectory = trajectory
                prediction, target, hidden = _task_prediction(
                    args.task,
                    head,
                    cumulative[args.target_timestep - 1],
                    batch,
                    device,
                    hidden,
                )
                total += float(loss_fn(prediction, target)) * len(target)
                count += len(target)
                validation_samples_seen += len(target)
        validation_loss = total / max(1, count)
        payload = {
            "stage": "application_snn_bias_allocation",
            "conversion_source": str(args.qann_checkpoint.resolve()),
            "model": snn.model.state_dict(),
            "task_head": head.state_dict(),
            "task": args.task,
            "time_step": args.timesteps,
            "snn_step": 2,
            "level": 6,
            "target_timestep": args.target_timestep,
            "input_contract": "image_at_t0_then_zeros",
            "temporal_history_contract": (
                "past_frames_at_Tmax_detached_current_frame_at_target_timestep"
                if args.task in ("nexar", "nearcollision")
                else "single_current_frame"
            ),
            "validation_loss": validation_loss,
            "deployable_bias_allocator_count": len(found_allocators),
            "run_limits": {
                "max_train_batches": args.max_train_batches,
                "max_validation_batches": args.max_validation_batches,
                "train_samples_seen": train_samples_seen,
                "validation_samples_seen": validation_samples_seen,
            },
            "trajectory_state": (
                "carried_within_trajectory_and_reset_at_boundary"
                if args.task == "vitfly"
                else "not_applicable"
            ),
            "nexar_history_features": (
                "cached_exact_QANN_features"
                if train_past_cache is not None
                else "SNN_Tmax_detached"
            ),
            "weight_quantization": {
                key: value for key, value in weight_report.items() if key != "modules"
            },
        }
        torch.save(payload, args.output_dir / "checkpoint-last.pth")
        if validation_loss < best:
            best = validation_loss
            torch.save(payload, args.output_dir / "checkpoint-best.pth")
        print(json.dumps({"epoch": epoch, "validation_loss": validation_loss, **payload["run_limits"]}))


if __name__ == "__main__":
    main()
