from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cuda_graph_inference import (  # noqa: E402
    _native_qkv_reset_tensors,
    DeviceTailEarlyExitCUDAGraph,
    FixedHorizonCUDAGraph,
    QANNCUDAGraph,
    StepwiseEarlyExitCUDAGraph,
    fixed_horizon_forward,
    qann_forward,
)
from eval_qann import Quan  # noqa: E402
from eval_snn_timesteps import SNNMlp, SpikeQuantizer  # noqa: E402
from benchmark_cuda_graph_inference import (  # noqa: E402
    build_headline,
    cross_backend_checks_pass,
    source_snapshots_match,
)
from torch_extension.device_tail_graph import (  # noqa: E402
    fused_head_gemv_accumulate_,
)


class _TinyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[1.0], [-0.5]]))


class _TinySNN(nn.Module):
    def __init__(self, timesteps: int = 8, runtime=None):
        super().__init__()
        quantizer = Quan(sym=True)
        with torch.no_grad():
            quantizer.s.fill_(1.0)
            quantizer.s_max.fill_(8.0)
        self.quantizer = SpikeQuantizer(
            quantizer,
            timesteps=timesteps,
            realization_steps=2,
        )
        self.head = _TinyHead()
        self.timesteps = timesteps
        self.runtime = runtime

    def reset(self) -> None:
        if self.runtime is not None:
            self.runtime.counters["requests"] += 1
        self.quantizer.reset()

    def forward_step(
        self, images: torch.Tensor, zero_images: torch.Tensor, timestep: int
    ) -> torch.Tensor:
        if self.runtime is not None:
            self.runtime.counters["steps"] += 1
        delta = images if timestep == 0 else zero_images
        return self.head.linear(self.quantizer(delta))


class _CountingRuntime:
    def __init__(self):
        self.counters = {
            "requests": 0,
            "steps": 0,
            "native_weight_pack_calls": 0,
            "native_weight_cache_misses": 0,
            "native_aa_state_allocations": 0,
            "native_aa_state_allocated_bytes": 0,
            "operators": {},
        }
        self._native_caches_sealed = False
        self._native_stbif_pending = {}

    def seal_native_caches(self) -> None:
        self._native_caches_sealed = True


def test_native_qkv_reset_inventory_tracks_the_recurrent_cumulative_state():
    state = SimpleNamespace(
        voltage=torch.empty(4),
        tracer=torch.empty(4, dtype=torch.int8),
        code_bundle=torch.empty(4, dtype=torch.int8),
        cumulative_bundle=torch.empty(8, dtype=torch.int8),
    )
    runtime = SimpleNamespace(_native_qkv_stbif_slots={"attn": {"state": state}})
    model = SimpleNamespace(runtime=runtime)

    tensors = dict(_native_qkv_reset_tensors(model))

    assert set(tensors) == {
        "native_qkv.attn.voltage",
        "native_qkv.attn.cumulative_bundle",
    }
    assert tensors["native_qkv.attn.voltage"] is state.voltage
    assert tensors["native_qkv.attn.cumulative_bundle"] is state.cumulative_bundle


class _S73CountingRuntime(_CountingRuntime):
    snn_opt_variant = "S7.3"


class _BiasCaptureRuntime:
    snn_opt_variant = "S4"

    def __init__(self):
        self.observed_bias = None

    @staticmethod
    def native_w4_fc1_stbif_should_fuse(_linear, _producer):
        return True

    def native_w4_fc1_stbif_step(
        self,
        _name,
        _linear,
        x_delta,
        bias,
        **_kwargs,
    ):
        self.observed_bias = bias
        return x_delta


class _IdentityDeltaLinear:
    def __call__(self, x_delta, _timestep):
        return x_delta


def test_s4_fused_fc1_reuses_precomputed_realized_bias():
    runtime = _BiasCaptureRuntime()
    realized_bias = torch.randn(8)
    mlp = SNNMlp.__new__(SNNMlp)
    nn.Module.__init__(mlp)
    mlp.runtime = runtime
    mlp.fc1 = SimpleNamespace(
        name="blocks.0.mlp.fc1",
        realization_steps=2,
        _realized_bias=realized_bias,
        linear=SimpleNamespace(bias=torch.randn(8)),
        bias_for_timestep=lambda _timestep: realized_bias,
    )
    mlp.activation_quant = SimpleNamespace(
        name="blocks.0.mlp.act.1",
        threshold_value=0.25,
        qmin=0,
        qmax=2,
    )
    mlp.fc2 = _IdentityDeltaLinear()

    output = SNNMlp.forward(mlp, torch.randn(2, 8), timestep=0)

    assert runtime.observed_bias is realized_bias
    assert output.shape == (2, 8)


class _TinyQANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(2, 3)
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.25],
                        [-0.5, 1.0],
                        [0.125, -0.75],
                    ]
                )
            )
            self.linear.bias.copy_(torch.tensor([0.1, -0.2, 0.3]))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.linear(images)


def test_fixed_horizon_forward_resets_state_between_cpu_requests():
    snn = _TinySNN().eval()
    images = torch.tensor([[1.7]])
    zeros = torch.zeros_like(images)
    first, first_prediction = fixed_horizon_forward(snn, images, zeros, 8)
    second, second_prediction = fixed_horizon_forward(snn, images, zeros, 8)
    torch.testing.assert_close(second, first, rtol=0.0, atol=0.0)
    torch.testing.assert_close(second_prediction, first_prediction)


def test_qann_forward_includes_device_argmax_contract():
    qann = _TinyQANN().eval()
    images = torch.tensor([[1.5, -0.25], [-0.5, 2.0]])
    logits, prediction = qann_forward(qann, images)
    torch.testing.assert_close(logits, qann(images), rtol=0.0, atol=0.0)
    torch.testing.assert_close(prediction, logits.argmax(dim=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_graph_replay_contains_reset_and_accepts_staged_inputs():
    runtime = _CountingRuntime()
    eager = _TinySNN().cuda().eval()
    graph_model = copy.deepcopy(eager).eval()
    graph_model.runtime = runtime
    positive = torch.tensor([[1.7]], device="cuda")
    negative = torch.tensor([[-0.6]], device="cuda")
    zeros = torch.zeros_like(positive)

    with torch.inference_mode():
        expected_positive = fixed_horizon_forward(
            eager, positive, zeros, 8
        )[0].clone()
        expected_negative = fixed_horizon_forward(
            eager, negative, zeros, 8
        )[0].clone()
        runner = FixedHorizonCUDAGraph.capture(
            graph_model, positive, 8, warmup_requests=2
        )

        observed = []
        for images in (positive, negative, positive, negative):
            runner.stage_input_(images, horizon=8)
            runner.poison_execution_input_()
            runner.poison_recurrent_state_()
            logits, _prediction = runner.replay(horizon=8)
            torch.cuda.synchronize()
            observed.append(logits.clone())
            torch.testing.assert_close(
                runner.static_images, images, rtol=0.0, atol=0.0
            )

    torch.testing.assert_close(observed[0], expected_positive, rtol=0.0, atol=0.0)
    torch.testing.assert_close(observed[1], expected_negative, rtol=0.0, atol=0.0)
    torch.testing.assert_close(observed[2], expected_positive, rtol=0.0, atol=0.0)
    torch.testing.assert_close(observed[3], expected_negative, rtol=0.0, atol=0.0)
    assert runner.contract.stbif.neurons == 1
    assert runner.contract.stbif.voltage_fill_ops_per_request == 0
    assert runner.contract.stbif.tracer_zero_ops_per_request == 0
    assert runner.contract.native_aa_state_tensors_reset_per_request == 0
    assert runner.contract.native_qkv_state_tensors_reset_per_request == 0
    assert runner.contract.native_aa_state_tensors_initialized_at_t0 == 0
    assert runner.contract.native_qkv_state_tensors_initialized_at_t0 == 0
    assert runner.contract.captured_d2d_copies_per_request == 1
    assert runner.contract.cumulative_logits_zero_ops_per_request == 0
    assert runner.contract.device_argmax_ops_per_request == 1
    assert runner.contract.input_stride == tuple(positive.stride())
    assert runner.contract.capture_counter_delta["requests"] == 1
    assert runner.contract.capture_counter_delta["steps"] == 8
    assert not any(runner.contract.capture_forbidden_counter_delta.values())
    assert runtime._native_caches_sealed
    assert runtime.counters == runner._capture_counter_snapshot

    invariants = runner.validate_replay_invariants()
    assert invariants["runtime_counters_unchanged"]
    assert invariants["state_tensor_identity_unchanged"]
    assert invariants["native_pending_cache_empty"]
    assert invariants["replays_observed_by_harness"] == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_qann_cuda_graph_matches_poisoned_abacb_own_eager_without_allocations():
    qann = _TinyQANN().cuda().eval()
    samples = [
        torch.tensor([[1.0, 2.0]], device="cuda"),
        torch.tensor([[-2.0, 0.5]], device="cuda"),
        torch.tensor([[0.25, -3.0]], device="cuda"),
    ]
    sequence = (0, 1, 0, 2, 1)

    with torch.inference_mode():
        expected = [qann_forward(qann, sample)[0].clone() for sample in samples]
        runner = QANNCUDAGraph.capture(qann, samples[0], warmup_requests=2)
        allocated_before = torch.cuda.memory_allocated()
        observed = []
        for sample_index in sequence:
            runner.stage_input_(samples[sample_index])
            runner.poison_execution_input_()
            runner.poison_outputs_()
            assert torch.isnan(runner.logits).all().item()
            assert runner.prediction.eq(-1).all().item()
            logits, prediction = runner.replay()
            torch.cuda.synchronize()
            observed.append(logits.detach().cpu().clone())
            torch.testing.assert_close(
                logits, expected[sample_index], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                prediction, expected[sample_index].argmax(dim=1)
            )
            torch.testing.assert_close(
                runner.static_images,
                samples[sample_index],
                rtol=0.0,
                atol=0.0,
            )
        allocated_after = torch.cuda.memory_allocated()

    assert allocated_after == allocated_before
    torch.testing.assert_close(observed[0], observed[2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(observed[1], observed[4], rtol=0.0, atol=0.0)
    assert runner.contract.captured_d2d_copies_per_request == 1
    assert runner.contract.qann_forward_ops_per_request == 1
    assert runner.contract.device_argmax_ops_per_request == 1
    assert runner.contract.setup_replay_allocated_bytes_delta == 0
    invariants = runner.validate_replay_invariants()
    assert invariants["model_tensor_identity_unchanged"]
    assert invariants["replays_observed_by_harness"] == len(sequence)
    assert not invariants["model_training"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_cuda_graph_shape_dtype_and_horizon_are_fixed():
    images = torch.tensor([[1.7]], device="cuda")
    runner = FixedHorizonCUDAGraph.capture(
        _TinySNN().cuda().eval(), images, 8, warmup_requests=1
    )

    with pytest.raises(ValueError, match="captured horizon"):
        runner.replay(horizon=1)
    with pytest.raises(ValueError, match="captured input shape"):
        runner.stage_input_(torch.empty((2, 1), device="cuda"))
    with pytest.raises(ValueError, match="captured dtype"):
        runner.stage_input_(images.half())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_stepwise_graph_matches_fixed_horizon_at_every_timestep():
    images = torch.tensor([[1.7]], device="cuda")
    fixed_model = _TinySNN().cuda().eval()
    step_model = copy.deepcopy(fixed_model).eval()
    step_model.runtime = _CountingRuntime()

    with torch.inference_mode():
        fixed = FixedHorizonCUDAGraph.capture(
            fixed_model, images, 8, warmup_requests=1
        )
        stepwise = StepwiseEarlyExitCUDAGraph.capture(
            step_model, images, 8, warmup_requests=1
        )
        fixed.stage_input_(images, horizon=8)
        fixed.replay(horizon=8)
        torch.cuda.synchronize()
        expected = fixed.logit_series.clone()

        stepwise.stage_input_(images)
        for timestep in range(1, 9):
            logits, prediction, margins = stepwise.replay_step(timestep)
            torch.testing.assert_close(
                logits, expected[timestep - 1], rtol=0.0, atol=0.0
            )
            torch.testing.assert_close(
                prediction, logits.argmax(dim=1), rtol=0.0, atol=0.0
            )
            assert margins[0] >= 0.0

    assert stepwise.contract.graph_count == 8
    assert stepwise.contract.confidence_reductions_per_request == 8
    assert stepwise.contract.host_decision_syncs_per_request == 8
    assert stepwise.contract.capture_counter_delta["requests"] == 1
    assert stepwise.contract.capture_counter_delta["steps"] == 8
    invariants = stepwise.validate_replay_invariants()
    assert invariants["requests_observed_by_harness"] == 1
    assert invariants["steps_observed_by_harness"] == 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_stepwise_early_exit_then_new_request_resets_state():
    positive = torch.tensor([[1.7]], device="cuda")
    negative = torch.tensor([[-0.6]], device="cuda")
    eager = _TinySNN().cuda().eval()
    graph_model = copy.deepcopy(eager).eval()
    expected_negative = fixed_horizon_forward(
        eager, negative, torch.zeros_like(negative), 8
    )[0].clone()

    with torch.inference_mode():
        runner = StepwiseEarlyExitCUDAGraph.capture(
            graph_model, positive, 8, warmup_requests=1
        )
        _logits, _prediction, exit_timestep, _margins = runner.replay_until(
            images=positive,
            thresholds=float("-inf"),
        )
        assert exit_timestep == 1

        logits, prediction, exit_timestep, margins = runner.replay_until(
            images=negative,
            thresholds=float("inf"),
        )
        assert exit_timestep == 8
        assert len(margins) == 8
        torch.testing.assert_close(
            logits, expected_negative, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            prediction, logits.argmax(dim=1), rtol=0.0, atol=0.0
        )

        runner.stage_input_(positive)
        with pytest.raises(RuntimeError, match="expected timestep 1"):
            runner.replay_step(2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_device_tail_graph_matches_fixed_horizon_and_exits_on_device():
    images = torch.tensor([[1.7]], device="cuda")
    fixed_model = _TinySNN().cuda().eval()
    tail_model = copy.deepcopy(fixed_model).eval()
    tail_model.runtime = _CountingRuntime()

    with torch.inference_mode():
        fixed = FixedHorizonCUDAGraph.capture(
            fixed_model, images, 8, warmup_requests=1
        )
        tail = DeviceTailEarlyExitCUDAGraph.capture(
            tail_model, images, 8, warmup_requests=1
        )
        fixed.stage_input_(images, horizon=8)
        fixed.replay(horizon=8)
        torch.cuda.synchronize()

        for horizon in range(1, 9):
            tail.stage_input_(images)
            logits, prediction, exit_timestep, margins = tail.replay_until(
                thresholds=float("inf"),
                max_timestep=horizon,
            )
            assert exit_timestep == horizon
            assert len(margins) == horizon
            torch.testing.assert_close(
                logits,
                fixed.logit_series[horizon - 1],
                rtol=0.0,
                atol=0.0,
            )
            torch.testing.assert_close(
                prediction, logits.argmax(dim=1), rtol=0.0, atol=0.0
            )

        tail.stage_input_(images)
        _logits, _prediction, exit_timestep, margins = tail.replay_until(
            thresholds=float("-inf")
        )
        assert exit_timestep == 1
        assert len(margins) == 1

    assert tail.contract.graph_count == 8
    assert tail.contract.maximum_device_tail_launches_per_request == 7
    assert tail.contract.host_decision_syncs_per_request == 0
    assert all(
        set(counts) <= {"kernel", "memcpy", "memset", "child_graph"}
        for counts in tail.contract.graph_node_type_counts
    )
    invariants = tail.validate_replay_invariants()
    assert invariants["requests_observed_by_harness"] == 9
    assert invariants["steps_observed_by_harness"] == sum(range(1, 9)) + 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s73_device_tail_fused_accumulation_matches_fixed_horizons():
    images = torch.tensor([[1.7]], device="cuda")
    fixed_model = _TinySNN().cuda().eval()
    tail_model = copy.deepcopy(fixed_model).eval()
    tail_model.runtime = _S73CountingRuntime()

    with torch.inference_mode():
        fixed = FixedHorizonCUDAGraph.capture(
            fixed_model, images, 8, warmup_requests=1
        )
        tail = DeviceTailEarlyExitCUDAGraph.capture(
            tail_model, images, 8, warmup_requests=1
        )
        fixed.stage_input_(images, horizon=8)
        fixed.replay(horizon=8)
        torch.cuda.synchronize()

        for horizon in range(1, 9):
            logits, prediction, exit_timestep, _margins = tail.replay_until(
                images=images,
                thresholds=float("inf"),
                max_timestep=horizon,
            )
            assert exit_timestep == horizon
            torch.testing.assert_close(
                logits,
                fixed.logit_series[horizon - 1],
                rtol=0.0,
                atol=0.0,
            )
            assert torch.equal(prediction, logits.argmax(dim=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_s73_custom_head_preserves_fp16_bias_and_accumulation_rounding():
    inputs = torch.zeros((1, 32), device="cuda", dtype=torch.float16)
    weight = torch.randn((17, 32), device="cuda", dtype=torch.float16)
    bias = torch.linspace(
        -0.5, 0.5, 17, device="cuda", dtype=torch.float16
    )
    previous = torch.linspace(
        0.25, 1.25, 17, device="cuda", dtype=torch.float16
    ).unsqueeze(0)
    output = torch.empty_like(previous)

    fused_head_gemv_accumulate_(
        inputs,
        weight,
        bias,
        previous,
        output,
        initialize_logits=True,
    )
    assert torch.equal(output, bias.unsqueeze(0))

    fused_head_gemv_accumulate_(
        inputs,
        weight,
        bias,
        previous,
        output,
        initialize_logits=False,
    )
    assert torch.equal(output, previous + bias)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_device_tail_early_exit_then_new_request_resets_state():
    positive = torch.tensor([[1.7]], device="cuda")
    negative = torch.tensor([[-0.6]], device="cuda")
    eager = _TinySNN().cuda().eval()
    graph_model = copy.deepcopy(eager).eval()
    expected_negative = fixed_horizon_forward(
        eager, negative, torch.zeros_like(negative), 8
    )[0].clone()

    with torch.inference_mode():
        runner = DeviceTailEarlyExitCUDAGraph.capture(
            graph_model, positive, 8, warmup_requests=1
        )
        assert runner.replay_until(
            images=positive, thresholds=float("-inf")
        )[2] == 1
        logits, prediction, exit_timestep, margins = runner.replay_until(
            images=negative,
            thresholds=float("inf"),
        )
        assert exit_timestep == 8
        assert len(margins) == 8
        torch.testing.assert_close(
            logits, expected_negative, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            prediction, logits.argmax(dim=1), rtol=0.0, atol=0.0
        )
        with pytest.raises(RuntimeError, match="stage a new input"):
            runner.replay_until(thresholds=float("inf"))
        runner.stage_input_(positive)
        with pytest.raises(ValueError, match="thresholds cannot contain NaN"):
            runner.replay_until(thresholds=float("nan"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_qann_cuda_graph_shape_dtype_and_eval_mode_are_fixed():
    images = torch.tensor([[1.0, 2.0]], device="cuda")
    runner = QANNCUDAGraph.capture(
        _TinyQANN().cuda().eval(), images, warmup_requests=1
    )
    with pytest.raises(ValueError, match="captured input shape"):
        runner.stage_input_(torch.empty((2, 2), device="cuda"))
    with pytest.raises(ValueError, match="captured dtype"):
        runner.stage_input_(images.half())
    with pytest.raises(ValueError, match="eval-mode"):
        QANNCUDAGraph.capture(
            _TinyQANN().cuda().train(), images, warmup_requests=1
        )


def test_fixed_horizon_rejects_horizon_beyond_model_contract():
    snn = _TinySNN(timesteps=4).eval()
    images = torch.tensor([[1.0]])
    with pytest.raises(ValueError, match="exceeds model timesteps"):
        fixed_horizon_forward(snn, images, torch.zeros_like(images), 8)


def test_formal_graph_cross_backend_gate_requires_bitwise_exact_outputs():
    assert cross_backend_checks_pass({})
    assert cross_backend_checks_pass(
        {"T1": {"bitwise_exact": True}, "T8": {"bitwise_exact": True}}
    )
    assert not cross_backend_checks_pass(
        {"T1": {"bitwise_exact": True}, "T8": {"bitwise_exact": False}}
    )


def test_formal_graph_source_snapshot_gate_detects_drift():
    start = {
        "file_count": 1,
        "combined_sha256": "abc",
        "files": {"kernel.cu": "123"},
    }
    assert source_snapshots_match(start, dict(start))
    changed = {
        **start,
        "combined_sha256": "def",
        "files": {"kernel.cu": "456"},
    }
    assert not source_snapshots_match(start, changed)


def test_headline_places_qann_point_and_snn_curves_on_same_axes():
    timing = {
        "graph_replay": {
            "wall": {
                "mean_ms": 4.0,
                "median_ms": 3.9,
            }
        }
    }
    qann = {
        "timing": timing,
        "accuracy": {"graph_replay": {"top1": 78.0}},
    }
    snn = {
        "backend": "snn_bitpack",
        "horizon": 2,
        "timing": {
            "graph_replay": {
                "wall": {
                    "mean_ms": 3.0,
                    "median_ms": 2.9,
                }
            }
        },
        "accuracy": {"graph_replay": {"top1": 70.0}},
        "speedup": {"graph_vs_own_backend_eager_wall_mean": 2.0},
    }
    headline = build_headline([snn], qann)
    assert headline["x_axis"] == "avg_wall_ms"
    assert headline["y_axis"] == "accuracy_top1"
    assert [row["point_kind"] for row in headline["rows"]] == [
        "qann_reference_point",
        "snn_timestep_point",
    ]
    assert headline["rows"][1]["faster_than_qann_dense"]
    assert headline["rows"][1]["speedup_vs_qann_dense"] == pytest.approx(4 / 3)
