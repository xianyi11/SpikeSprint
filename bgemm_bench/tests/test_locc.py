from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from locc import (  # noqa: E402
    STBIFState,
    av_endpoint_delta,
    closed_form_terminal,
    conservation_residual,
    drain_to_silence,
    dyht,
    endpoint_delta_sequence,
    initial_stbif_state,
    is_stbif_silent,
    qk_endpoint_delta,
    stbif_step,
)


BOUNDS = [(-2, 2), (0, 2)]


def _run_and_drain(
    input_deltas: torch.Tensor,
    *,
    qmin: int,
    qmax: int,
) -> tuple[torch.Tensor, STBIFState]:
    initial = initial_stbif_state(input_deltas[0])
    state = initial
    codes = []
    for input_delta in input_deltas:
        code, state = stbif_step(
            input_delta,
            state,
            qmin=qmin,
            qmax=qmax,
        )
        codes.append(code)
    drained = drain_to_silence(state, qmin=qmin, qmax=qmax)
    if drained.emitted_steps:
        codes.extend(drained.codes.unbind(0))
    return torch.stack(codes), drained.state


@pytest.mark.parametrize(("qmin", "qmax"), BOUNDS)
def test_stepwise_normalized_charge_is_conserved(qmin, qmax):
    input_deltas = torch.tensor(
        [
            [2.75, -3.25, 0.25, 0.0, 1.5, -1.0],
            [-1.5, 0.75, 1.25, -0.5, 0.0, 2.0],
            [0.25, 2.0, -0.75, 1.5, -3.0, 0.25],
            [-2.0, -0.5, 0.25, -1.0, 2.25, -0.75],
        ],
        dtype=torch.float64,
    )
    initial = initial_stbif_state(input_deltas[0])
    state = initial
    cumulative_input = torch.zeros_like(input_deltas[0])

    for input_delta in input_deltas:
        _, state = stbif_step(
            input_delta,
            state,
            qmin=qmin,
            qmax=qmax,
        )
        cumulative_input += input_delta
        torch.testing.assert_close(
            conservation_residual(state, initial, cumulative_input),
            torch.zeros_like(cumulative_input),
            rtol=0.0,
            atol=0.0,
        )


@pytest.mark.parametrize(("qmin", "qmax"), BOUNDS)
def test_terminal_state_is_invariant_to_order_chunking_and_idle_steps(
    qmin, qmax
):
    input_deltas = torch.tensor(
        [
            [1.75, -0.5, 0.25, -2.0, 3.0, -0.25],
            [-2.25, 1.0, 0.5, 0.75, -1.0, -0.5],
            [0.75, -1.5, 1.25, 0.25, -0.5, 2.0],
            [1.0, 2.25, -0.75, -1.0, 0.25, -0.75],
            [-0.5, -0.25, 0.5, 1.5, -1.75, -1.0],
        ],
        dtype=torch.float64,
    )
    zero = torch.zeros_like(input_deltas[0])
    schedules = [
        input_deltas,
        input_deltas.flip(0),
        torch.stack(
            [
                input_deltas[:2].sum(0),
                input_deltas[2:].sum(0),
            ]
        ),
        torch.stack(
            [
                zero,
                input_deltas[0],
                zero,
                input_deltas[1],
                input_deltas[2],
                zero,
                input_deltas[3],
                input_deltas[4],
                zero,
            ]
        ),
    ]
    endpoints = []
    output_sums = []
    for schedule in schedules:
        codes, endpoint = _run_and_drain(
            schedule,
            qmin=qmin,
            qmax=qmax,
        )
        endpoints.append(endpoint)
        output_sums.append(codes.sum(0))

    expected = closed_form_terminal(
        input_deltas.sum(0),
        initial_stbif_state(input_deltas[0]),
        qmin=qmin,
        qmax=qmax,
    )
    for endpoint, output_sum in zip(endpoints, output_sums):
        torch.testing.assert_close(
            endpoint.tracer, expected.tracer, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            endpoint.voltage, expected.voltage, rtol=0.0, atol=0.0
        )
        torch.testing.assert_close(
            output_sum, expected.tracer, rtol=0.0, atol=0.0
        )


@pytest.mark.parametrize(("qmin", "qmax"), BOUNDS)
def test_closed_form_matches_floor_half_up_quantizer(qmin, qmax):
    values = torch.tensor(
        [-10.0, -2.6, -2.5, -1.5, -0.5, 0.0, 0.49, 0.5, 1.5, 2.5, 10.0],
        dtype=torch.float64,
    )
    initial = initial_stbif_state(values)
    expected_tracer = torch.floor(values + 0.5).clamp(qmin, qmax)
    closed_form = closed_form_terminal(
        values,
        initial,
        qmin=qmin,
        qmax=qmax,
    )
    codes, simulated = _run_and_drain(
        values.unsqueeze(0),
        qmin=qmin,
        qmax=qmax,
    )

    torch.testing.assert_close(
        closed_form.tracer, expected_tracer, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        simulated.tracer, closed_form.tracer, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        simulated.voltage, closed_form.voltage, rtol=0.0, atol=0.0
    )
    torch.testing.assert_close(
        codes.sum(0), expected_tracer, rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize(("qmin", "qmax"), BOUNDS)
def test_zero_input_drain_obeys_tracer_width_progress_bound(qmin, qmax):
    width = qmax - qmin
    state = STBIFState(
        voltage=torch.tensor(
            [width + 0.25, -width - 0.25],
            dtype=torch.float64,
        ),
        tracer=torch.tensor([qmin, qmax], dtype=torch.float64),
    )
    drained = drain_to_silence(state, qmin=qmin, qmax=qmax)

    assert drained.emitted_steps == width
    assert bool(is_stbif_silent(drained.state, qmin=qmin, qmax=qmax))
    torch.testing.assert_close(
        drained.state.tracer,
        torch.tensor([qmax, qmin], dtype=torch.float64),
        rtol=0.0,
        atol=0.0,
    )
    if width:
        with pytest.raises(RuntimeError, match="progress bound"):
            drain_to_silence(
                state,
                qmin=qmin,
                qmax=qmax,
                max_steps=width - 1,
            )


def test_temporal_fold_is_exact_for_linear_endpoint():
    events = torch.tensor(
        [
            [[1, 0, -1], [0, 1, 0], [-1, 0, 1], [1, -1, 0]],
            [[-1, 1, 0], [1, 0, -1], [0, -1, 1], [0, 1, -1]],
            [[0, -1, 1], [-1, 1, 0], [1, 0, -1], [-1, 0, 1]],
            [[1, 0, 0], [0, -1, 1], [-1, 1, 0], [0, 0, -1]],
        ],
        dtype=torch.int64,
    )
    weight = torch.tensor(
        [[3, -2, 1, 4], [-1, 5, 2, -3]],
        dtype=torch.int64,
    )
    per_timestep = torch.stack([weight @ event for event in events])
    folded = weight @ events.sum(0)

    torch.testing.assert_close(
        per_timestep.sum(0), folded, rtol=0.0, atol=0.0
    )
    assert not torch.equal(per_timestep[0], folded)


def test_dyht_endpoint_deltas_telescope_across_chunkings():
    input_deltas = torch.tensor(
        [
            [[0.5, -1.0, 2.0], [1.0, 0.0, -0.5]],
            [[1.5, 0.5, -1.0], [-0.5, 2.0, 1.0]],
            [[-0.25, -2.0, 0.5], [1.0, -0.5, 0.25]],
            [[0.75, 1.0, 1.0], [-1.5, -0.5, 0.25]],
        ],
        dtype=torch.float64,
    )
    alpha = torch.tensor([0.5, 1.25, 0.75], dtype=torch.float64)
    beta = torch.tensor([0.125, -0.25, 0.5], dtype=torch.float64)
    gamma = torch.tensor(1.5, dtype=torch.float64)
    transform = lambda value: dyht(value, alpha, beta, gamma)
    schedules = [
        input_deltas,
        input_deltas.flip(0),
        torch.stack([input_deltas[:3].sum(0), input_deltas[3]]),
    ]
    expected = transform(input_deltas.sum(0))

    for schedule in schedules:
        output_deltas = endpoint_delta_sequence(schedule, transform)
        torch.testing.assert_close(
            output_deltas.sum(0), expected, rtol=0.0, atol=0.0
        )


def test_qk_and_av_endpoint_deltas_telescope():
    q_deltas = torch.tensor(
        [
            [[[1, 0], [0, -1]]],
            [[[0, 1], [1, 0]]],
            [[[-1, 0], [0, 1]]],
        ],
        dtype=torch.int64,
    )
    k_deltas = torch.tensor(
        [
            [[[1, -1], [0, 1], [1, 0]]],
            [[[0, 1], [1, 0], [-1, 1]]],
            [[[1, 0], [-1, 0], [0, -1]]],
        ],
        dtype=torch.int64,
    )
    value_deltas = torch.tensor(
        [
            [[[1, 0], [0, 1], [-1, 0]]],
            [[[0, -1], [1, 0], [0, 1]]],
            [[[1, 1], [-1, 0], [1, -1]]],
        ],
        dtype=torch.int64,
    )
    q_previous = torch.zeros_like(q_deltas[0])
    k_previous = torch.zeros_like(k_deltas[0])
    value_previous = torch.zeros_like(value_deltas[0])
    attention_previous = q_previous @ k_previous.transpose(-2, -1)
    qk_deltas = []
    av_deltas = []

    for q_delta, k_delta, value_delta in zip(
        q_deltas, k_deltas, value_deltas
    ):
        attention_delta = qk_endpoint_delta(
            q_delta,
            k_delta,
            q_previous,
            k_previous,
        )
        output_delta = av_endpoint_delta(
            attention_delta,
            value_delta,
            attention_previous,
            value_previous,
        )
        qk_deltas.append(attention_delta)
        av_deltas.append(output_delta)
        q_previous += q_delta
        k_previous += k_delta
        attention_previous += attention_delta
        value_previous += value_delta

    expected_attention = q_previous @ k_previous.transpose(-2, -1)
    expected_output = expected_attention @ value_previous
    torch.testing.assert_close(
        torch.stack(qk_deltas).sum(0),
        expected_attention,
        rtol=0.0,
        atol=0.0,
    )
    torch.testing.assert_close(
        torch.stack(av_deltas).sum(0),
        expected_output,
        rtol=0.0,
        atol=0.0,
    )
