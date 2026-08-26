"""Operator-level Law-of-Charge-Conservation helpers.

The ST-BIF routines in this module use the normalized deployment convention:
the firing threshold is one, the initial membrane is normally ``0.5``, and
the tracer stores integer spike codes.  A physical threshold can be restored
outside this module by dividing input charge before a step and multiplying the
returned code afterwards.

Temporal folding and the closed-form decoder are *terminal-only* tools.  They
preserve an equilibrated endpoint (and therefore an endpoint classifier), but
they do not preserve intermediate per-timestep outputs or latency/accuracy
curves that stop before the network has drained.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class STBIFState:
    """Normalized membrane voltage and cumulative integer spike tracer."""

    voltage: torch.Tensor
    tracer: torch.Tensor


@dataclass(frozen=True)
class STBIFDrain:
    """Result of advancing an ST-BIF state with zero input until it is silent."""

    codes: torch.Tensor
    state: STBIFState

    @property
    def emitted_steps(self) -> int:
        """Number of non-idle drain timesteps that were evaluated."""

        return self.codes.shape[0]


def initial_stbif_state(
    reference: torch.Tensor,
    *,
    voltage: float = 0.5,
    tracer: int = 0,
) -> STBIFState:
    """Create a deployment-compatible state with the shape of ``reference``."""

    if not reference.is_floating_point():
        raise TypeError("ST-BIF state requires a floating-point reference tensor")
    return STBIFState(
        voltage=torch.full_like(reference, voltage),
        tracer=torch.full_like(reference, tracer),
    )


def _validate_bounds(qmin: int, qmax: int) -> None:
    if isinstance(qmin, bool) or not isinstance(qmin, int):
        raise TypeError("qmin must be an integer")
    if isinstance(qmax, bool) or not isinstance(qmax, int):
        raise TypeError("qmax must be an integer")
    if qmin > qmax:
        raise ValueError("qmin must not exceed qmax")


def _validate_step_inputs(
    input_charge: torch.Tensor,
    state: STBIFState,
    qmin: int,
    qmax: int,
) -> None:
    _validate_bounds(qmin, qmax)
    if input_charge.shape != state.voltage.shape:
        raise ValueError("input charge and ST-BIF state shapes must match")
    if state.voltage.shape != state.tracer.shape:
        raise ValueError("ST-BIF voltage and tracer shapes must match")
    if not input_charge.is_floating_point():
        raise TypeError("normalized input charge must be floating point")
    if input_charge.dtype != state.voltage.dtype:
        raise TypeError("input charge and voltage dtypes must match")
    if state.tracer.dtype != state.voltage.dtype:
        raise TypeError("tracer and voltage dtypes must match")
    if input_charge.device != state.voltage.device:
        raise ValueError("input charge and state must be on the same device")


def stbif_step(
    input_charge: torch.Tensor,
    state: STBIFState,
    *,
    qmin: int,
    qmax: int,
) -> tuple[torch.Tensor, STBIFState]:
    """Advance the normalized A2 ST-BIF state by one timestep.

    The update matches the deployment state machine:

    ``H = V + X``
    ``code = +1 if H >= 1, -1 if H < 0, otherwise 0``
    ``V' = H - code`` and ``K' = K + code``.

    Bounds suppress codes that would move ``K`` outside ``[qmin, qmax]``.
    Suppressed charge remains in ``V``; it is not discarded.
    """

    _validate_step_inputs(input_charge, state, qmin, qmax)
    accumulated = state.voltage + input_charge
    positive = (accumulated >= 1.0) & (state.tracer < qmax)
    negative = (accumulated < 0.0) & (state.tracer > qmin)
    code = torch.where(
        positive,
        torch.ones_like(accumulated),
        torch.where(
            negative,
            -torch.ones_like(accumulated),
            torch.zeros_like(accumulated),
        ),
    )
    return code, STBIFState(
        voltage=accumulated - code,
        tracer=state.tracer + code,
    )


def conservation_residual(
    state: STBIFState,
    initial_state: STBIFState,
    total_input_charge: torch.Tensor,
) -> torch.Tensor:
    """Return ``(V+K) - (V0+K0+sum(X))`` in normalized charge units."""

    return (
        state.voltage
        + state.tracer
        - initial_state.voltage
        - initial_state.tracer
        - total_input_charge
    )


def closed_form_terminal(
    total_input_charge: torch.Tensor,
    initial_state: STBIFState,
    *,
    qmin: int,
    qmax: int,
) -> STBIFState:
    """Decode the unique silent endpoint from aggregate normalized charge.

    The endpoint tracer is ``clip(floor(V0 + K0 + sum(X)), qmin, qmax)``.
    This is equivalent to running the bounded ST-BIF state machine and then
    draining it with zero input.  It is not a substitute for intermediate
    timestep outputs when those outputs are observable.
    """

    _validate_step_inputs(total_input_charge, initial_state, qmin, qmax)
    conserved_charge = (
        initial_state.voltage
        + initial_state.tracer
        + total_input_charge
    )
    tracer = torch.floor(conserved_charge).clamp(qmin, qmax)
    return STBIFState(
        voltage=conserved_charge - tracer,
        tracer=tracer,
    )


def is_stbif_silent(
    state: STBIFState,
    *,
    qmin: int,
    qmax: int,
) -> torch.Tensor:
    """Return a scalar tensor indicating that zero input emits no code."""

    _validate_bounds(qmin, qmax)
    positive = (state.voltage >= 1.0) & (state.tracer < qmax)
    negative = (state.voltage < 0.0) & (state.tracer > qmin)
    return ~(positive | negative).any()


def drain_to_silence(
    state: STBIFState,
    *,
    qmin: int,
    qmax: int,
    max_steps: int | None = None,
) -> STBIFDrain:
    """Advance with zero input until no neuron can emit another code.

    A valid bounded state needs at most ``qmax - qmin`` non-idle drain steps:
    each active element moves its tracer one unit toward its unique terminal
    value on every such step.  The returned stack excludes an extra all-zero
    probe timestep.
    """

    _validate_bounds(qmin, qmax)
    width = qmax - qmin
    if max_steps is None:
        max_steps = width
    if isinstance(max_steps, bool) or not isinstance(max_steps, int):
        raise TypeError("max_steps must be an integer")
    if max_steps < 0:
        raise ValueError("max_steps must be non-negative")

    current = state
    codes = []
    zero = torch.zeros_like(state.voltage)
    for _ in range(max_steps):
        if bool(is_stbif_silent(current, qmin=qmin, qmax=qmax)):
            break
        code, current = stbif_step(
            zero,
            current,
            qmin=qmin,
            qmax=qmax,
        )
        codes.append(code)

    if not bool(is_stbif_silent(current, qmin=qmin, qmax=qmax)):
        raise RuntimeError(
            "ST-BIF did not become silent within the requested progress bound"
        )
    if codes:
        code_stack = torch.stack(codes)
    else:
        code_stack = state.voltage.new_empty((0, *state.voltage.shape))
    return STBIFDrain(codes=code_stack, state=current)


def endpoint_delta_sequence(
    input_deltas: torch.Tensor,
    transform: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Evaluate exact deltas of a transform of cumulative input.

    The first delta is the full first transformed output, matching
    ``DeltaDyHTQuant`` where reset makes the previous output zero rather than
    ``transform(0)``.  Consequently the returned deltas telescope to
    ``transform(input_deltas.sum(0))``.
    """

    if input_deltas.ndim < 1 or input_deltas.shape[0] == 0:
        raise ValueError("input_deltas must contain at least one timestep")
    cumulative = torch.zeros_like(input_deltas[0])
    previous_output = None
    output_deltas = []
    for input_delta in input_deltas.unbind(0):
        cumulative = cumulative + input_delta
        output = transform(cumulative)
        output_delta = (
            output if previous_output is None else output - previous_output
        )
        output_deltas.append(output_delta)
        previous_output = output
    return torch.stack(output_deltas)


def dyht(
    value: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    gamma: torch.Tensor,
) -> torch.Tensor:
    """Reference DyHT used by the converted QANN/SNN endpoint audit."""

    return torch.clamp(alpha * value + beta, -1.0, 1.0) * gamma


def qk_endpoint_delta(
    q_delta: torch.Tensor,
    k_delta: torch.Tensor,
    q_previous: torch.Tensor,
    k_previous: torch.Tensor,
) -> torch.Tensor:
    """Return ``Q_new K_new^T - Q_previous K_previous^T``."""

    return (q_delta + q_previous) @ k_delta.transpose(-2, -1) + (
        q_delta @ k_previous.transpose(-2, -1)
    )


def av_endpoint_delta(
    attention_delta: torch.Tensor,
    value_delta: torch.Tensor,
    attention_previous: torch.Tensor,
    value_previous: torch.Tensor,
) -> torch.Tensor:
    """Return ``A_new V_new - A_previous V_previous``."""

    return (attention_delta + attention_previous) @ value_delta + (
        attention_delta @ value_previous
    )

