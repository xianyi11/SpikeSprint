import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.jit import Final
import os
import platform
import math
from copy import deepcopy
import numpy as np
import scipy


def _optional_torch_compile(*args, **kwargs):
    """Use eager code by default on aarch64 deployments without usable Inductor."""
    disabled = os.environ.get("SPIKESPRINT_DISABLE_TORCH_COMPILE")
    if disabled is None:
        disabled = "1" if platform.machine() == "aarch64" else "0"
    if disabled == "1":
        return lambda function: function
    return torch.compile(*args, **kwargs)


try:
    import glo
except ImportError:
    class _GlobalStore:
        """Minimal fallback for inference-only use outside the training repo."""

        def __init__(self):
            self._values = {}

        def _init(self):
            self._values = {}

        def set_value(self, key, value):
            self._values[key] = value

        def get_value(self, key, default=None):
            return self._values.get(key, default)

    glo = _GlobalStore()


class _STBIFSingleStepReference(torch.autograd.Function):
    """Inference fallback used when the optional single-step CUDA op is absent."""

    @staticmethod
    def forward(ctx, x_t, v_t_1, tracer_t_1, v_th, tracer_max,
                tracer_min, _prefire=None, _step=None):
        h_t = v_t_1 + x_t
        positive = (h_t >= v_th) & (tracer_t_1 < tracer_max)
        negative = (h_t < 0) & (tracer_t_1 > tracer_min)
        spike = torch.where(
            positive,
            torch.ones_like(h_t),
            torch.where(negative, -torch.ones_like(h_t), torch.zeros_like(h_t)),
        )
        v_t = h_t - v_th * spike
        tracer_t = tracer_t_1 + spike
        return spike, v_t, tracer_t

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise RuntimeError(
            "The reference ST-BIF fallback is inference-only; install the "
            "optional CUDA/Triton operator for training."
        )


class _STBIFMultiStepReference(torch.autograd.Function):
    """Vector-of-timesteps inference fallback for the optional Triton op."""

    @staticmethod
    def forward(ctx, x_seq, v_th, tracer_max, tracer_min, prefire):
        v_t = torch.zeros_like(x_seq[0]) + (0.5 + prefire) * v_th
        tracer_t = torch.zeros_like(x_seq[0])
        spikes = []
        voltages = []
        tracers = []
        for x_t in x_seq.unbind(0):
            h_t = v_t + x_t
            positive = (h_t >= v_th) & (tracer_t < tracer_max)
            negative = (h_t < 0) & (tracer_t > tracer_min)
            spike = torch.where(
                positive,
                torch.ones_like(h_t),
                torch.where(negative, -torch.ones_like(h_t), torch.zeros_like(h_t)),
            )
            v_t = h_t - v_th * spike
            tracer_t = tracer_t + spike
            spikes.append(spike)
            voltages.append(v_t)
            tracers.append(tracer_t)
        return torch.stack(spikes), torch.stack(voltages), torch.stack(tracers)

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise RuntimeError(
            "The reference ST-BIF fallback is inference-only; install the "
            "optional CUDA/Triton operator for training."
        )


try:
    from triton_operator import ST_BIFNodeATGF_MS_Triton as ST_BIFNodeATGF_MS_CUDA
except ImportError:
    ST_BIFNodeATGF_MS_CUDA = _STBIFMultiStepReference

try:
    from triton_operator_ss import ST_BIFNodeATGF_SS_Function as ST_BIFNodeATGF_SS_CUDA
except ImportError:
    ST_BIFNodeATGF_SS_CUDA = _STBIFSingleStepReference

try:
    from neuron_cupy.cuda_operator_LIF import LIFNodeATGF_MS_CUDA
except ImportError:
    LIFNodeATGF_MS_CUDA = None
from timm.models.layers.helpers import to_2tuple
from timm.models.vision_transformer import Mlp, Attention, DropPath
from typing import Optional
from timm.models.layers import trunc_normal_
from torch import Tensor
from einops import rearrange
# from timm.models.layers.trace_utils import _assert
from torch.utils.checkpoint import checkpoint
try:
    import triton
    import triton.language as tl
except ImportError:
    class _UnavailableTritonKernel:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, _grid):
            def unavailable(*_args, **_kwargs):
                raise RuntimeError(
                    f"Triton kernel {self.name} is unavailable; install Triton "
                    "or select the native CUDA inference path"
                )

            return unavailable

    class _UnavailableTriton:
        @staticmethod
        def jit(function):
            return _UnavailableTritonKernel(function.__name__)

        @staticmethod
        def cdiv(*_args, **_kwargs):
            raise RuntimeError("Triton is unavailable")

        @staticmethod
        def next_power_of_2(*_args, **_kwargs):
            raise RuntimeError("Triton is unavailable")

    class _UnavailableTritonLanguage:
        constexpr = object()

    triton = _UnavailableTriton()
    tl = _UnavailableTritonLanguage()
from torch.autograd import Function



# torch.set_default_dtype(torch.double)
# torch.set_default_tensor_type(torch.DoubleTensor)
bias_type = "channel"
apply_bias_allocation_forward = False
block_sparsity_hard_mask = False
block_sparsity_size = 16
block_sparsity_height = 0
block_sparsity_width = 0
block_sparsity_threshold_k = 0
block_sparsity_time_step = None
block_sparsity_mask_steps = 4
block_sparsity_scope = "linear_matmul"
BLOCK_SPARSITY_LINEAR_INPUT = "linear_input"
BLOCK_SPARSITY_QK_MATMUL_INPUT = "qk_matmul_input"
BLOCK_SPARSITY_AV_MATMUL_INPUT = "av_matmul_input"
overfire_group_lasso_enabled = False
overfire_group_lasso_block_height = 8
overfire_group_lasso_block_width = 1
overfire_group_lasso_eps = 1e-8
_overfire_group_lasso_terms = []
legacy_neuron_overfire_loss_enabled = False


def set_block_sparsity_role(module, role):
    module.block_sparsity_role = role
    return module


def _tag_attention_block_sparsity_roles(module):
    for attr_name, role in (
        ("q_IF", BLOCK_SPARSITY_QK_MATMUL_INPUT),
        ("k_IF", BLOCK_SPARSITY_QK_MATMUL_INPUT),
        ("v_IF", BLOCK_SPARSITY_AV_MATMUL_INPUT),
        ("attn_IF", BLOCK_SPARSITY_AV_MATMUL_INPUT),
        ("attn_softmax_IF", BLOCK_SPARSITY_AV_MATMUL_INPUT),
        ("after_attn_IF", BLOCK_SPARSITY_LINEAR_INPUT),
    ):
        child = getattr(module, attr_name, None)
        if child is not None:
            set_block_sparsity_role(child, role)


def _should_apply_block_sparsity(module):
    if not block_sparsity_hard_mask:
        return False
    scope = str(block_sparsity_scope)
    if scope == "all":
        return True
    if scope in ("linear_matmul", "targeted"):
        return getattr(module, "block_sparsity_role", "") in {
            BLOCK_SPARSITY_LINEAR_INPUT,
            BLOCK_SPARSITY_QK_MATMUL_INPUT,
            BLOCK_SPARSITY_AV_MATMUL_INPUT,
        }
    if scope in ("none", ""):
        return False
    raise ValueError(f"Unsupported block_sparsity_scope: {scope}")


def _block_sparsity_config():
    fallback_size = int(block_sparsity_size)
    block_height = int(block_sparsity_height) if int(block_sparsity_height) > 0 else fallback_size
    block_width = int(block_sparsity_width) if int(block_sparsity_width) > 0 else fallback_size
    threshold_k = int(block_sparsity_threshold_k)
    mask_steps = int(block_sparsity_mask_steps)
    if fallback_size <= 0:
        raise ValueError(f"block_sparsity_size must be positive, got {fallback_size}")
    if block_height <= 0 or block_width <= 0:
        raise ValueError(
            "block_sparsity_height/block_sparsity_width must be positive when set, "
            f"got {block_height}x{block_width}"
        )
    if threshold_k < 0:
        raise ValueError(f"block_sparsity_threshold_k must be >= 0, got {threshold_k}")
    if threshold_k > block_height * block_width:
        raise ValueError(
            "block_sparsity_threshold_k must be <= block_sparsity_height * "
            f"block_sparsity_width, got K={threshold_k}, shape={block_height}x{block_width}"
        )
    if mask_steps < 0:
        raise ValueError(f"block_sparsity_mask_steps must be >= 0, got {mask_steps}")
    return block_height, block_width, threshold_k, mask_steps


def _apply_block_sparsity_mask_once(x, block_height, block_width, threshold_k):
    squeezed_vector = False
    if x.dim() == 2:
        x = x.unsqueeze(-2)
        squeezed_vector = True

    height, width = x.shape[-2], x.shape[-1]
    pad_height = (block_height - height % block_height) % block_height
    pad_width = (block_width - width % block_width) % block_width
    if pad_height > 0 or pad_width > 0:
        x_padded = F.pad(x, (0, pad_width, 0, pad_height))
    else:
        x_padded = x

    padded_height, padded_width = x_padded.shape[-2], x_padded.shape[-1]
    blocks = x_padded.reshape(
        *x_padded.shape[:-2],
        padded_height // block_height,
        block_height,
        padded_width // block_width,
        block_width,
    )
    spike_counts = (blocks != 0).sum(dim=(-1, -3), keepdim=True)
    keep_mask = (spike_counts > threshold_k).to(dtype=x_padded.dtype)
    masked = (blocks * keep_mask).reshape(
        *x_padded.shape[:-2],
        padded_height,
        padded_width,
    )
    masked = masked[..., :height, :width]
    if squeezed_vector:
        masked = masked.squeeze(-2)
    return masked


def _block_sparsity_time_first(x):
    if block_sparsity_time_step is None:
        raise ValueError("block_sparsity_time_step must be set when hard mask is enabled")
    time_step = int(block_sparsity_time_step)
    if time_step <= 0:
        raise ValueError(f"block_sparsity_time_step must be positive, got {time_step}")

    if x.shape[0] == time_step:
        return x, lambda y: y
    if x.shape[0] % time_step != 0:
        raise ValueError(
            f"Cannot split tensor shape {tuple(x.shape)} into "
            f"block_sparsity_time_step={time_step}"
        )
    original_shape = x.shape
    time_first = x.reshape(
        time_step,
        x.shape[0] // time_step,
        *x.shape[1:],
    )
    return time_first, lambda y: y.reshape(original_shape)


def apply_block_sparsity_hard_mask(x):
    if not block_sparsity_hard_mask:
        return x
    if not torch.is_tensor(x):
        raise TypeError(f"block sparsity hard mask expects a Tensor, got {type(x)}")
    if x.dim() < 2:
        raise ValueError(f"block sparsity hard mask expects at least 2 dims, got {tuple(x.shape)}")

    block_height, block_width, threshold_k, mask_steps = _block_sparsity_config()
    time_first, restore_shape = _block_sparsity_time_first(x)
    carry = torch.zeros_like(time_first[0])
    masked_steps = []
    for t in range(time_first.shape[0]):
        candidate = time_first[t] + carry
        if t < mask_steps:
            masked_t = _apply_block_sparsity_mask_once(
                candidate, block_height, block_width, threshold_k)
        else:
            masked_t = candidate
        carry = candidate - masked_t
        masked_steps.append(masked_t)
    return restore_shape(torch.stack(masked_steps, dim=0))


def _block_sparsity_previous_sum(masked_x):
    time_first, restore_shape = _block_sparsity_time_first(masked_x)
    previous = torch.cumsum(time_first, dim=0) - time_first
    return restore_shape(previous)


def _apply_attention_block_sparsity(x1_t, x2_t, x1_sum_t, x2_sum_t):
    return x1_t, x2_t, x1_sum_t, x2_sum_t


def set_overfire_group_lasso_enabled(enabled):
    global overfire_group_lasso_enabled
    overfire_group_lasso_enabled = bool(enabled)


def reset_overfire_group_lasso_terms():
    _overfire_group_lasso_terms.clear()


def _overfire_group_lasso_config():
    block_height = int(overfire_group_lasso_block_height)
    block_width = int(overfire_group_lasso_block_width)
    eps = float(overfire_group_lasso_eps)
    if block_height <= 0 or block_width <= 0:
        raise ValueError(
            "overfire_group_lasso_block_height/overfire_group_lasso_block_width "
            f"must be positive, got {block_height}x{block_width}"
        )
    if eps < 0.0:
        raise ValueError(f"overfire_group_lasso_eps must be >= 0, got {eps}")
    return block_height, block_width, eps


def _overfire_group_lasso_block_stats(x, block_height, block_width, eps):
    if not torch.is_tensor(x):
        raise TypeError(f"overfire group lasso expects a Tensor, got {type(x)}")
    if x.dim() < 2:
        raise ValueError(
            f"overfire group lasso expects at least 2 dims, got {tuple(x.shape)}"
        )

    if x.dim() == 2:
        x = x.unsqueeze(-2)

    height, width = x.shape[-2], x.shape[-1]
    pad_height = (block_height - height % block_height) % block_height
    pad_width = (block_width - width % block_width) % block_width
    if pad_height > 0 or pad_width > 0:
        x = F.pad(x, (0, pad_width, 0, pad_height))

    padded_height, padded_width = x.shape[-2], x.shape[-1]
    blocks = x.float().reshape(
        *x.shape[:-2],
        padded_height // block_height,
        block_height,
        padded_width // block_width,
        block_width,
    )
    group_energy = (blocks ** 2).sum(dim=(-1, -3))
    group_norm = torch.sqrt(group_energy + eps)
    if eps > 0.0:
        group_norm = group_norm - math.sqrt(eps)
    return group_norm.sum(), group_norm.numel()


def _record_overfire_group_lasso_input(x):
    if not overfire_group_lasso_enabled:
        return
    block_height, block_width, eps = _overfire_group_lasso_config()
    group_norm_sum, group_norm_count = _overfire_group_lasso_block_stats(
        x, block_height, block_width, eps)
    _overfire_group_lasso_terms.append((group_norm_sum, group_norm_count))


def _build_active_bias_allocator(tail_allocator, effect_T, total_value, param_number):
    effect_T = int(effect_T)
    if int(param_number) == 1:
        return tail_allocator[:effect_T]

    first = tail_allocator.new_full(
        (1,) + tuple(tail_allocator.shape[1:]),
        float(total_value),
    )
    first = first - tail_allocator.sum(dim=0, keepdim=True)
    return torch.cat([first, tail_allocator], dim=0)[:effect_T]


class ORIIFNeuron(nn.Module):
    def __init__(self,q_threshold,level,sym=False):
        super(ORIIFNeuron,self).__init__()
        self.q = 0.0
        self.acc_q = 0.0
        self.q_threshold = q_threshold
        self.is_work = False
        self.cur_output = 0.0
        # self.steps = torch.tensor(3.0) 
        self.level = torch.tensor(level)
        self.sym = sym
        self.pos_max = torch.tensor(level - 1)
        self.neg_min = torch.tensor(0)
            
        self.eps = 0

    # def __repr__(self):
    #         return f"IFNeuron(level={self.level}, sym={self.sym}, pos_max={self.pos_max}, neg_min={self.neg_min}, q_threshold={self.q_threshold})"
    
    def reset(self):
        # print("IFNeuron reset")
        self.q = 0.0
        self.cur_output = 0.0
        self.acc_q = 0.0
        self.is_work = False
        self.spike_position = None
        # self.neg_spike_position = None

    def forward(self,input):
        x = input/self.q_threshold
        if (not torch.is_tensor(x)) and x == 0.0 and (not torch.is_tensor(self.cur_output)) and self.cur_output == 0.0:
            self.is_work = False
            return x
        
        if not torch.is_tensor(self.cur_output):
            self.cur_output = torch.zeros(x.shape,dtype=x.dtype).to(x.device)
            self.acc_q = torch.zeros(x.shape,dtype=torch.float32).to(x.device)
            self.q = torch.zeros(x.shape,dtype=torch.float32).to(x.edvice) + 0.5

        self.is_work = True
        
        self.q = self.q + (x.detach() if torch.is_tensor(x) else x)
        self.acc_q = torch.round(self.acc_q)

        spike_position = (self.q - 1 >= 0)
        # neg_spike_position = (self.q < -self.eps) & (self.acc_q > self.neg_min)

        self.cur_output[:] = 0
        self.cur_output[spike_position] = 1
        # self.cur_output[neg_spike_position] = -1

        self.acc_q = self.acc_q + self.cur_output
        self.q[spike_position] = self.q[spike_position] - 1
        # self.q[neg_spike_position] = self.q[neg_spike_position] + 1

        # print((x == 0).all(), (self.cur_output==0).all())
        if (x == 0).all() and (self.cur_output==0).all():
            self.is_work = False
        
        # print("self.cur_output",self.cur_output)
        
        return self.cur_output*self.q_threshold


class IFNeuron(nn.Module):
    def __init__(self,q_threshold,level,sym=False):
        super(IFNeuron,self).__init__()
        self.q = 0.0
        self.acc_q = 0.0
        self.q_threshold = q_threshold
        self.is_work = False
        self.cur_output = 0.0
        # self.steps = torch.tensor(3.0) 
        self.level = torch.tensor(level)
        self.sym = sym
        if sym:
            self.pos_max = torch.tensor(level//2 - 1)
            self.neg_min = torch.tensor(-level//2)
        else:
            self.pos_max = torch.tensor(level//2 - 1)
            self.neg_min = torch.tensor(0)
            
        self.eps = 0

    def __repr__(self):
            return f"ST-BIFNeuron(level={self.level}, sym={self.sym}, pos_max={self.pos_max}, neg_min={self.neg_min}, q_threshold={self.q_threshold})"
    
    def reset(self):
        # print("IFNeuron reset")
        self.q = 0.0
        self.cur_output = 0.0
        self.acc_q = 0.0
        self.is_work = False
        self.spike_position = None
        self.neg_spike_position = None

    def forward(self,input):
        x = input/self.q_threshold
        if (not torch.is_tensor(x)) and x == 0.0 and (not torch.is_tensor(self.cur_output)) and self.cur_output == 0.0:
            self.is_work = False
            return x*self.q_threshold
        
        if not torch.is_tensor(self.cur_output):
            self.cur_output = torch.zeros(x.shape,dtype=x.dtype).to(x.device)
            self.acc_q = torch.zeros(x.shape,dtype=torch.float32).to(x.device)
            self.q = torch.zeros(x.shape,dtype=torch.float32).to(x.device) + 0.5

        self.is_work = True
        
        self.q = self.q + (x.detach() if torch.is_tensor(x) else x)
        self.acc_q = torch.round(self.acc_q)

        spike_position = (self.q - 1 >= 0) & (self.acc_q < self.pos_max)
        neg_spike_position = (self.q < -self.eps) & (self.acc_q > self.neg_min)

        self.cur_output[:] = 0
        self.cur_output[spike_position] = 1
        self.cur_output[neg_spike_position] = -1

        self.acc_q = self.acc_q + self.cur_output
        self.q[spike_position] = self.q[spike_position] - 1
        self.q[neg_spike_position] = self.q[neg_spike_position] + 1

        # print((x == 0).all(), (self.cur_output==0).all())
        if (x == 0).all() and (self.cur_output==0).all():
            self.is_work = False
        
        # print("self.cur_output",self.cur_output)
        
        return self.cur_output*self.q_threshold

def theta_backward(x):
    sigmoid = torch.sigmoid(4*x)
    return 4*sigmoid*(1-sigmoid)
    # tanh = F.tanh(2*x)
    # return 1/(1+(2*x)*(2*x))
    # return 1 - F.tanh(2*x)*F.tanh(2*x)

def theta(x):
    # return (x > 0).int()
    return 1.0*(torch.gt(x,0))
 
def theta_eq(x):
    # return (x >= 0).int()
    return 1.0*(torch.ge(x,0))


class ST_BIFNodeATGF_SS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_t: torch.Tensor, V_t_1: torch.Tensor, T_t_1: torch.Tensor, v_th: torch.Tensor, T_max: torch.Tensor, T_min: torch.Tensor, t: torch.Tensor):

        spike = x_t * 0.0
        H_t = V_t_1 + x_t
        
        # Group_size = 4
        # if H_t.shape[-1] == 3072:
        #     B,H,C = H_t.shape
        #     H_t_group = H_t.reshape(B,H,C//Group_size,Group_size).abs()
        #     H_t_group = H_t_group.mean(-1)
        #     mid_value = torch.quantile(H_t_group,0.5,interpolation='nearest')
        #     mask = (H_t_group >= mid_value).unsqueeze(-1)
        #     spike_condition = ((H_t >= v_th) & (T_t_1-T_max < 0)).reshape(B,H,C//Group_size,Group_size) & mask
        #     neg_spike_condition = ((H_t < 0) & (T_t_1-T_min > 0)).reshape(B,H,C//Group_size,Group_size) & mask
        #     spike_condition = spike_condition.reshape(B,H,C)
        #     neg_spike_condition = neg_spike_condition.reshape(B,H,C)
        # else:
        spike_condition = (H_t >= v_th) & (T_t_1-T_max < 0)
        neg_spike_condition = (H_t < 0) & (T_t_1-T_min > 0) 
        
        # spike[torch.logical_and((torch.ge(H_t-v_th,0)), (torch.lt(T_t_1-T_max,0)))] = 1
        # spike[torch.logical_and((torch.lt(H_t,0)), (torch.gt(T_t_1-T_min,0)))] = -1


        spike = torch.where(spike_condition, torch.ones_like(H_t),
                                      torch.where(neg_spike_condition, -torch.ones_like(H_t),
                                                  torch.zeros_like(H_t)))

        V_t = H_t - v_th * spike
        T_t = T_t_1 + spike

        ctx.save_for_backward(T_t_1,H_t,v_th,T_max,T_min,t)
        
        return spike, V_t, T_t

    @staticmethod
    def backward(ctx, grad_spike_t: torch.Tensor, grad_v_t: torch.Tensor, grad_T_t: torch.Tensor):

        T_t_1,H_t,v_th,T_max,T_min,t = ctx.saved_tensors
        
        grad_T_t_to_H_t = (theta_backward(H_t - v_th)*theta(T_max - T_t_1)+theta_backward(-H_t)*theta(T_t_1 - T_min))
        grad_Y_t_to_T_t_1 = -(theta_eq(H_t-v_th)*theta_backward(T_max - T_t_1)+theta(-H_t)*theta_backward(T_t_1 - T_min))
        
        tmp = grad_spike_t - v_th*grad_v_t + grad_T_t
        grad_X_t = tmp*grad_T_t_to_H_t + grad_v_t
        grad_T_t_1 = tmp*grad_Y_t_to_T_t_1 + grad_T_t
        grad_V_t_1 = grad_X_t + 0.0
        # print("t:",t,"grad_V_t_1",grad_X_t.mean().item(),"grad_T_t_1",grad_T_t_1.mean().item(),"grad_v_t",grad_v_t.mean().item(),"grad_T_t",grad_T_t.mean().item())
        return grad_X_t, grad_V_t_1, grad_T_t_1, None, None, None, None

class ST_BIFNeuron_SS(nn.Module):
    def __init__(self, q_threshold, level, sym=False, first_neuron=False, need_spike_tracer=False, T=8, C=384, step=None, qkvIF=False):
        super(ST_BIFNeuron_SS, self).__init__()
        self.need_spike_tracer = need_spike_tracer
        # 状态追踪
        self.acc_q = None
        self.T = T
        level_value = int(level.item()) if torch.is_tensor(level) else int(level)
        self.step = int(step) if step is not None else level_value // 2 - 1
        self.qkvIF = bool(qkvIF)
        self.first_neuron = first_neuron
        self.suppress_over_fire = True
        self.overfireLoss = 0.0
        self.name = ""
        self.debug = False
        self.dim = 197
        self.block_sparsity_role = ""
        
        # === 参数初始化 (保持与 MS 版本完全一致) ===
        init_list = []
        self.param_number = self.step
        if self.param_number == 1:
            init_list.append(1 / self.step)
        else:
            for i in range(self.param_number - 1):
                if i < self.step - 1:
                    init_list.append(1 / (self.step))
                else:
                    init_list.append(0.0)

        # biasAllocator shape: [step, C]
        self.biasAllocator = nn.Parameter(
            torch.tensor(init_list).unsqueeze(1).repeat(1, C).float(), 
            requires_grad=True
        )
        self.bias_channel = nn.Parameter(torch.zeros(C), requires_grad=False).to(torch.float32)

        self.q_threshold = nn.Parameter(torch.tensor(q_threshold), requires_grad=False)
        self.level = torch.tensor(level)
        self.sym = sym
        
        if sym:
            self.register_buffer("pos_max", torch.tensor(level // 2 - 1))
            self.register_buffer("neg_min", torch.tensor(-level // 2 - 1))
        else:
            self.register_buffer("pos_max", torch.tensor(level - 1))
            self.register_buffer("neg_min", torch.tensor(0))
            
        self.register_buffer("prefire", torch.tensor(0.0))
        self.init = True
        self.eps = 0

        # === Single-step 专用状态 ===
        self.current_step = 0
        self.v_state = None
        self.t_state = None

    def reset(self):
        """重置所有状态"""
        self.current_step = 0
        self.v_state = None
        self.t_state = None
        if self.need_spike_tracer:
            self.acc_q = 0.0

    def forward(self, input):
        # print("ST_BIF_SS input:", input.abs().mean())
        # input shape: [B, N, C] 或 [B, H, N, C] (当前时刻的输入)
        # 注意：这里 input 已经是单步的，所以维度比 MS 版本少一个 T 维度
        
        ori_shape = input.shape
        
        # === 1. 计算 Bias Allocation ===
        effect_T = min(self.T, self.param_number)
        
        # 只有在有效时间步内才应用 Bias
        if apply_bias_allocation_forward and self.current_step < effect_T:
            # 动态构建完整的 allocator (为了梯度正确，必须在 forward 中构建)
            if self.param_number == 1:
                # 对应 MS: biasAllocator = torch.tensor([1.0])
                # 当前步一定是第0步，系数为 1.0
                current_alpha = torch.tensor(1.0, device=input.device)
                # 注意：如果 param_number=1 但 self.biasAllocator shape 是 [1, C]
                # 这里为了严谨，我们直接取 step 对应的切片
                # 但根据 MS 代码逻辑：biasAllocator = torch.tensor([1.0])[:effect_T]
                # 这是一个标量。
                # 修正：MS 代码中 param_number=1 时，biasAllocator 是 Tensor([1.0])
                step_bias_alloc = torch.ones(1, input.shape[-1], device=input.device) # [1, C]
            else:
                # 对应 MS: torch.cat([1 - sum(...), self.biasAllocator], dim=0)
                first_elem = 1 - torch.sum(self.biasAllocator, dim=0, keepdim=True) # [1, C]
                full_allocator = torch.cat([first_elem, self.biasAllocator], dim=0) # [step+1, C]
                
                # 取出当前 step 的系数 [C] -> [1, C] 以便广播
                step_bias_alloc = full_allocator[self.current_step].unsqueeze(0)

            # 计算最终 Bias: alpha * bias_channel
            # bias_channel: [C]
            # step_bias: [1, C]
            step_bias = step_bias_alloc * self.bias_channel.unsqueeze(0)
            
            # 处理形状匹配
            # MS 代码中有两种 reshape 逻辑：
            # 1. len=4 (T, B, N, C) -> bias (T, 1, 1, C)
            #    SS Input: (B, N, C) -> bias (1, 1, C)
            # 2. len=5 (T, B, H, N, C) -> Transpose logic -> bias (T, 1, 1, C) applied to C*H dim?
            #    Let's look closely at MS logic for len=5:
            #    input = input.transpose(2,3).reshape(T, B, N, C*H)
            #    bias_term view is (T, 1, 1, -1) implies broadcasting over C*H
            #    This means bias_channel is broadcasted.
            
            if input.dim() == 3: # [B, N, C]
                # Bias shape needs to be [1, 1, C]
                bias_term = step_bias.view(1, 1, -1)
                input = input + bias_term
                
            elif input.dim() == 4: # [B, H, N, C]
                # MS Logic:
                # input (T, B, H, N, C) -> (T, B, N, H, C) -> (T, B, N, H*C)
                # bias applied to last dim.
                # biasAllocator (step, C).
                # Wait, if MS code repeats biasAllocator to C, then `biasAllocator` is [step, C].
                # If input is [T, B, H, N, C], and C=384.
                # The MS code: input.transpose(2,3).reshape(..., C1*Head1)
                # bias_term = biasAllocator... * bias_channel...
                # This suggests biasAllocator's C dimension matches input's last dimension?
                # User Init: repeat(1, C). So it matches C.
                # If Input has Head, then reshaped to C*Head.
                # BUT biasAllocator is only init with C.
                # It seems in 5D case, the bias is broadcasted across Heads implicitly or explicit?
                # MS Code: `bias_term = biasAllocator.view(effect_T, 1, 1, -1) * self.bias_channel.view(1, 1, 1, -1)`
                # The last dim is -1.
                # If reshaped input has last dim C*Head, and bias has last dim C. This would fail unless Head=1?
                # 假设：bias_channel 和 biasAllocator 的 C 维度 对应的是 Input 的 Channel 维度。
                # 在 5D 情况下，为了稳健，我们假设 Bias 是加在最后一个维度 C 上，并对 H 广播。
                
                # Correct SS logic for [B, H, N, C]:
                # Apply bias to C dimension.
                # bias_term shape: [1, 1, 1, C]
                if input.shape[-1] != input.shape[-2]:
                    B1,Head1,N1,C1 = input.shape
                    bias_term = step_bias.view(1, 1, 1, -1)
                    input = input.transpose(1,2).reshape(B1,N1,C1*Head1)
                    input = input + bias_term
                    input = input.reshape(B1,N1,Head1,C1).transpose(1,2)

        # === 2. Normalization ===
        input = input / self.q_threshold

        # === 3. Core Neuron Kernel (Single Step) ===
        # Flatten B and other dims to [Batch_Total, Features]
        # input: [B, ...]
        flat_input = input.flatten(start_dim=0, end_dim=-2).flatten(start_dim=1) 
        # Above flatten is risky if we don't know Feature dim.
        # MS code: input.flatten(2). Apply on [T, B, N, C] -> [T, B, N*C]? No.
        # MS code: `ST_BIFNodeATGF_MS_CUDA.apply(input.flatten(2), ...)`
        # Input to apply is [T, B, Features].
        # MS input before flatten: [T, B, N, C] (4D) or [T, B, N, H, C] (5D -> reshaped logic)
        
        # Let's standardize input to [Batch_Size, Features] for the kernel
        # Kernel expects `x` as [B, F].
        # Here `input` is [B, N, C] -> flatten(1) -> [B, N*C]
        # Or [B, H, N, C] -> flatten(1) -> [B, H*N*C]
        
        # 保存原始形状用于恢复
        features_shape = input.shape # [B, N, C]
        
        # Flatten all except Batch dim (dim 0)
        x_in = input.flatten(start_dim=1) # [B, Total_Features]
        
        # 初始化状态 (如果需要)
        if self.v_state is None or self.current_step == 0:
            v_init = (0.5 + self.prefire) * 1.0 # v_th is normalized to 1.0 here
            self.v_state = torch.full_like(x_in, v_init)
            self.t_state = torch.zeros_like(x_in)
            
        # 调用 SS Function
        # 注意：这里传入的 v_th 是 1.0 (因为 input 已经被 q_threshold 归一化了)
        spike, v_next, T_next = ST_BIFNodeATGF_SS_CUDA.apply(
            x_in, 
            self.v_state, 
            self.t_state, 
            torch.tensor(1.0, device=input.device), # v_th
            self.pos_max.float(), 
            self.neg_min.float(), 
            self.prefire,
            self.current_step
        )

        # 恢复形状
        spike = spike.view(features_shape)
        if _should_apply_block_sparsity(self):
            block_height, block_width, threshold_k, mask_steps = _block_sparsity_config()
            if self.current_step < mask_steps:
                spike = _apply_block_sparsity_mask_once(
                    spike, block_height, block_width, threshold_k)
            retained_spike = spike.reshape_as(x_in)
            one = torch.tensor(1.0, device=input.device, dtype=input.dtype)
            pos_max = self.pos_max.to(device=input.device, dtype=input.dtype)
            prefire = self.prefire.to(device=input.device, dtype=input.dtype)
            prefire_denom = pos_max.clamp_min(torch.finfo(input.dtype).eps)

            h_t = self.v_state + x_in
            reset_term = retained_spike
            if self.current_step < float(self.pos_max.detach().cpu().item()):
                reset_term = reset_term + prefire / prefire_denom
            self.v_state = h_t - reset_term
            self.t_state = self.t_state + retained_spike
        else:
            self.v_state = v_next
            self.t_state = T_next

        self.current_step += 1
        
        # === 4. Post-processing ===
        if self.need_spike_tracer:
            # T_state needs to be reshaped too if accessed
            self.acc_q = self.t_state.view(features_shape)

        # print("ST_BIF_SS output:", spike.abs().mean())

        return spike * self.q_threshold


class ST_BIFNodeATGF_MS(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x_seq: torch.Tensor, v_th: torch.Tensor, T_max: torch.Tensor, T_min: torch.Tensor, prefire: torch.Tensor):

        Time = x_seq.shape[0]
        device = x_seq.device
        total_neurons = x_seq[0].numel()  # B * N * C
        max_spikes = max(1, int(total_neurons * 0.4))  # 至少允许 1 个
        
        v_seq = []
        T_seq = []
        H_seq = []
        spike_seq = []
        v = x_seq[0]*0 + 0.5*v_th
        T = x_seq[0]*0
        spike = x_seq[0]*0
        T_seq.append(T)
        spike_seq.append(spike)
        H_seq.append(v)
        
        for t in range(Time):
            spike = spike * 0.0
            v = v + x_seq[t]
            H_seq.append(v)
            spike[torch.logical_and((torch.ge(v-v_th,0)), (torch.lt(T-T_max,0)))] = 1
            spike[torch.logical_and((torch.lt(v,0)), (torch.gt(T-T_min,0)))] = -1

            # ---------------- Gate机制：全局最多10%神经元发放 ----------------
            spike_mask = spike != 0
            num_spike = spike_mask.sum().item()
            if num_spike > max_spikes:
                # 扁平化
                v_flat = v.reshape(-1)            # (total_neurons,)
                mask_flat = spike_mask.reshape(-1)  # bool

                # 把非脉冲位置的 v 置为 -inf，保证 topk 只从脉冲位置中选
                # 使用 masked_fill 更安全（保持 dtype/device）
                v_masked = v_flat.clone()
                v_masked = v_masked.masked_fill(~mask_flat, float('-inf'))

                # 选出 top-k 的扁平索引
                topk = torch.topk(v_masked, k=max_spikes, largest=True)
                keep_idx_flat = topk.indices  # 长度 = max_spikes

                # 构造保留 mask（扁平）
                keep_mask_flat = torch.zeros_like(mask_flat, dtype=torch.bool, device=device)
                keep_mask_flat[keep_idx_flat] = True

                # reshape 回原始形状并应用到 spike（保留符号）
                keep_mask = keep_mask_flat.view_as(spike_mask)
                spike = spike * keep_mask
            # ---------------------------------------------------------------

            if t < T_max:
                v = v - v_th * spike
            else:
                v = v - v_th * spike
            T = T + spike
            T_seq.append(T)
            spike_seq.append(spike)

        H_seq = torch.stack(H_seq,dim=0)
        T_seq = torch.stack(T_seq,dim=0)
        spike_seq = torch.stack(spike_seq,dim=0)
        
        ctx.save_for_backward(spike_seq,T_seq,H_seq,v_th,T_max,T_min)
        
        return spike_seq[1:,], v, T_seq[1:,]

    @staticmethod
    def backward(ctx, grad_spike_seq: torch.Tensor, grad_v_seq: torch.Tensor, grad_T_seq: torch.Tensor):

        spike_seq, T_seq, H_seq, v_th, T_max, T_min = ctx.saved_tensors
        Time = spike_seq.shape[0] - 1
        grad_x_seq = []

        grad_Y_seq = grad_spike_seq
        
        grad_V = 0.0 # t
        grad_T = 0.0 # t
        for t in range(Time, 0, -1):
            grad_T_t_to_H_t = (theta_backward(H_seq[t] - v_th)*theta(T_max - T_seq[t-1])+theta_backward(-H_seq[t])*theta(T_seq[t-1] - T_min))
            grad_Y_t_to_T_t_1 = -(theta_eq(H_seq[t]-v_th)*theta_backward(T_max - T_seq[t-1])+theta(-H_seq[t])*theta_backward(T_seq[t-1] - T_min))
            
            grad_X = (grad_Y_seq[t-1] - v_th*grad_V + grad_T)*grad_T_t_to_H_t + grad_V
            grad_T = (grad_Y_seq[t-1] - v_th*grad_V + grad_T)*grad_Y_t_to_T_t_1 + grad_T
            grad_V = grad_X + 0.0
            grad_x_seq.append(grad_X)
        
        grad_x_seq = torch.flip(torch.stack(grad_x_seq,dim=0),dims=[0])
        return grad_x_seq, None, None, None


class ST_BIFNeuron_MS(nn.Module):
    def __init__(self,q_threshold,level,sym=False, first_neuron=False, need_spike_tracer=False, T=8, C=384, step=None, qkvIF=False):
        super(ST_BIFNeuron_MS,self).__init__()
        # self.q = 0.0
        self.need_spike_tracer = need_spike_tracer
        if self.need_spike_tracer:
            self.acc_q = 0.0
        self.T = T
        # self.step = int(step) if step is not None else level//2 - 1
        self.step = T
        self.qkvIF = bool(qkvIF)
        self.first_neuron = first_neuron
        self.suppress_over_fire = True
        self.overfireLoss = 0.0
        self.name = ""
        self.debug = False
        self.block_sparsity_role = ""

        self.dim = 197
        if self.debug:
            print("self.T",self.T, "C",C)
        # self.time_allocator = nn.Parameter(torch.ones(self.T - 1, 1, 1, 1),requires_grad=True)
        q_threshold_tensor = torch.as_tensor(
            q_threshold, dtype=torch.float32).detach().clone().abs()
        q_threshold_scalar = q_threshold_tensor.reshape(-1).mean()
        self.q_threshold = nn.Parameter(q_threshold_scalar.clone(), requires_grad=False)
        
        init_list = []
        self.param_number = self.step
        # self.param_number = self.T
        if self.param_number == 1:
            init_list.append(q_threshold_scalar.new_tensor(0.0))
        else:
            # if self.qkvIF:
            #     for t in range(2, self.step + 1):
            #         b_t = q_threshold_scalar * (
            #             math.sqrt(t / self.step)
            #             - math.sqrt((t - 1) / self.step)
            #             - 1.0 / self.step
            #         )
            #         init_list.append(b_t)
            # else:
            for i in range(self.param_number-1):
                if i < self.step - 1:
                    init_list.append(q_threshold_scalar.new_tensor(0.0))
                else:
                    init_list.append(q_threshold_scalar.new_tensor(0.0))


        global bias_type
        init_values = torch.stack([
            value.reshape(()) if torch.is_tensor(value)
            else q_threshold_scalar.new_tensor(value)
            for value in init_list
        ])
        if bias_type == "channel":        
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, C),
                requires_grad=True
            )
        elif bias_type == "layer":
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, 1),
                requires_grad=True
            )
        else:
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, 1),
                requires_grad=False
            )

        self.bias_channel = nn.Parameter(torch.zeros(C), requires_grad=False).to(torch.float32)

        self.level = torch.tensor(level)
        self.sym = sym
        if sym:
            self.register_buffer("pos_max",torch.tensor(level//2 - 1))
            self.register_buffer("neg_min",torch.tensor(-level//2 - 1))
            # self.pos_max = torch.tensor(level//2 - 1)
            # self.neg_min = torch.tensor(-level//2)
        else:
            self.register_buffer("pos_max",torch.tensor(level - 1))
            self.register_buffer("neg_min",torch.tensor(0))
            # self.pos_max = torch.tensor(level - 1)
            # self.neg_min = torch.tensor(0)
        self.register_buffer("prefire",torch.tensor(0.0))
        self.init = True
        self.eps = 0

    # def __repr__(self):
    #     return f"ST_BIFNeuron_MS(level={self.level}, sym={self.sym}, pos_max={self.pos_max}, neg_min={self.neg_min}, q_threshold={self.q_threshold})"
    
    def reset(self):
        # print("IFNeuron reset")
        # self.q = 0.0
        if self.need_spike_tracer:
            self.acc_q = 0.0

    def _forward_block_sparsity_rollback(self, input):
        block_height, block_width, threshold_k, mask_steps = _block_sparsity_config()
        x_seq = input.flatten(2).contiguous()
        one = torch.tensor(1.0, device=input.device, dtype=input.dtype)
        pos_max = self.pos_max.to(device=input.device, dtype=input.dtype)
        neg_min = self.neg_min.to(device=input.device, dtype=input.dtype)
        prefire = self.prefire.to(device=input.device, dtype=input.dtype)
        prefire_steps = float(self.pos_max.detach().cpu().item())
        prefire_denom = pos_max.clamp_min(torch.finfo(input.dtype).eps)

        v_state = torch.zeros_like(x_seq[0]) + (0.5 + prefire) * one
        t_state = torch.zeros_like(x_seq[0])
        spike_seq = []
        v_seq = []
        t_seq = []

        for t in range(int(self.T)):
            spike_flat, _v_next, _t_next = ST_BIFNodeATGF_SS_CUDA.apply(
                x_seq[t],
                v_state,
                t_state,
                one,
                pos_max,
                neg_min,
                prefire,
                t,
            )
            if t < mask_steps:
                spike_t = spike_flat.reshape(input.shape[1:])
                output_t = _apply_block_sparsity_mask_once(
                    spike_t, block_height, block_width, threshold_k)
                output_flat = output_t.reshape_as(spike_flat)
            else:
                output_flat = spike_flat

            # Spike rollback: canceled spikes do not reset the membrane or update T.
            h_t = v_state + x_seq[t]
            reset_term = output_flat
            if t < prefire_steps:
                reset_term = reset_term + prefire / prefire_denom
            v_state = h_t - reset_term
            t_state = t_state + output_flat

            spike_seq.append(output_flat.reshape(input.shape[1:]))
            v_seq.append(v_state.reshape(input.shape[1:]))
            t_seq.append(t_state.reshape(input.shape[1:]))

        return (
            torch.stack(spike_seq, dim=0),
            torch.stack(v_seq, dim=0),
            torch.stack(t_seq, dim=0),
        )

    def forward(self,input):
        # print(self.name)
        N = input.shape[0]
        ori_shape = input.shape
        # print("self.q_threshold",self.q_threshold.data.item())
        # print("self.bias_channel",self.bias_channel)

        input = input.reshape(torch.Size([int((self.T)),N//int((self.T))]) + input.shape[1:])
        # print("ST_BIF_MS:", input[0].abs().mean())
        # print("ST_BIFNeuron_MS input.sum(dim=0).abs().mean()",input.sum(dim=0).abs().mean(),input.dtype)            
        # print("ST_BIFNeuron_MS input.abs().mean()",input.abs().mean(),input.dtype)            
        
        bias_term = None
        if apply_bias_allocation_forward:
            effect_T = min(self.T, self.param_number)
            biasAllocator = _build_active_bias_allocator(
                self.biasAllocator,
                effect_T,
                0.0,
                self.param_number,
            )

            # print("biasAllocator",biasAllocator.mean(dim=-1),self.biasAllocator.mean(dim=-1))

            if len(input.shape) == 3:
                bias_term = biasAllocator.view(effect_T, 1, -1)
                input = torch.cat([
                    input[:effect_T] + bias_term,
                    input[effect_T:]
                ], dim=0)
            elif len(input.shape) == 4:
                bias_term = biasAllocator.view(effect_T, 1, 1, -1)
                # print(self.biasAllocator.shape, biasAllocator.shape, bias_term.shape)
                input = torch.cat([
                    input[:effect_T] + bias_term,
                    input[effect_T:]
                ], dim=0)
            elif len(input.shape) == 5:
                C_bias = int(self.bias_channel.numel())
                # CNN pattern: [T, B, C, H, W] (common for VGG/ResNet conv features)
                if input.shape[2] == C_bias:
                    bias_term = biasAllocator.view(effect_T, 1, C_bias, 1, 1)
                    input = torch.cat([
                        input[:effect_T] + bias_term,
                        input[effect_T:]
                    ], dim=0)
                # Transformer value/feature pattern: [T, B, Head, N, C_head]
                elif input.shape[2] * input.shape[-1] == C_bias and input.shape[-1] != input.shape[-2]:
                    T1, B1, Head1, N1, C1 = input.shape
                    bias_term = biasAllocator.view(effect_T, 1, 1, -1)  # [-1] == Head1*C1
                    input = input.transpose(2, 3).reshape(T1, B1, N1, C1 * Head1)
                    input = torch.cat([
                        input[:effect_T] + bias_term,
                        input[effect_T:]
                    ], dim=0)
                    input = input.reshape(T1, B1, N1, Head1, C1).transpose(2, 3)
                # Transformer attention matrix pattern: [T, B, Head, N, N]
                else:
                    T1, B1, Head1, N1, N2 = input.shape
                    # Here bias is applied on the last dim (N2). This branch is kept for
                    # existing attention-matrix use; caller should set C to match N2 if needed.
                    bias_term = biasAllocator.view(effect_T, 1, 1, 1, -1)
                    input = torch.cat([
                        input[:effect_T] + bias_term,
                        input[effect_T:]
                    ], dim=0)

        # print("bias_term",bias_term)

        input = input / self.q_threshold
        if _should_apply_block_sparsity(self):
            spike_seq, v_seq, T_seq = self._forward_block_sparsity_rollback(input)
        else:
            spike_seq, v_seq, T_seq = ST_BIFNodeATGF_MS_CUDA.apply(input.flatten(2), torch.tensor(1.0).to(input.device), self.pos_max, self.neg_min, self.prefire)
        # self.q = v
        # print(self.q[self.q>0].mean())
        if self.need_spike_tracer:
            self.acc_q = T_seq.reshape(ori_shape)
        # print("ST_BIFNeuron_MS output.abs().mean()",(spike_seq*self.q_threshold).abs().mean(),input.dtype)            
        # print("ST_BIFNeuron_MS output.sum(dim=0).abs().mean()",(spike_seq*self.q_threshold).sum(dim=0).abs().mean(),spike_seq.dtype)
        spike_seq = spike_seq.reshape(ori_shape)
        # print("ST_BIF_MS output", spike_seq.reshape(torch.Size([int((self.T)),N//int((self.T))]) + spike_seq.shape[1:])[0].abs().mean())
        if legacy_neuron_overfire_loss_enabled and len(input.shape) == 4 and self.suppress_over_fire:
            spike_seq_1 = spike_seq.reshape(torch.Size([int((self.T)),N//int((self.T))]) + spike_seq.shape[1:])
            # print(spike_seq_1.shape)
            self.overfireLoss = (spike_seq_1.abs().sum(dim=0) - spike_seq_1.sum(dim=0).abs()).sum() * 1e-5
            # print("self.overfireLoss",self.overfireLoss, spike_seq_1.abs().sum(dim=0).sum(), spike_seq_1.sum(dim=0).abs().sum())
            # if len(spike_seq.shape) == 3:
            #     # print(spike_seq.shape)
            #     channel_dist = (spike_seq).abs().mean(dim=1)
            #     mask = channel_dist < 1.0 * channel_dist.mean(dim=1,keepdim=True)
            #     # print(channel_dist.max(), channel_dist.min(), channel_dist.mean())
            #     self.overfireLoss = (channel_dist * mask).sum() * 2e-5
            # self.overfireLoss = spike_seq.abs().sum() / spike_seq.numel()
            # self.overfireLoss = spike_seq[6:].abs().sum() * 1e-6

        if self.debug:
            import torch.nn.functional as F
            
            # 1. 重塑形状: [T, Batch_Size, Channels, H, W]
            # N 是总的样本数 (Batch * T)，所以 N // self.T 得到实际的 Batch Size
            spike_seq_T = spike_seq.reshape(torch.Size([int((self.T)), N//int((self.T))]) + spike_seq.shape[1:])
            
            # 2. 定义 QANN Feature (作为 Ground Truth)
            # 这里的假设是：SNN 在 T 时刻的完整累积值等效于 QANN 的激活值
            # Shape: [Batch_Size, Channels, H, W]
            QANN_feature = spike_seq_T.sum(dim=0)
            
            # 3. 计算 0-t 的累积和 (SNN 在每个时间步的中间状态)
            # torch.cumsum 会在 dim=0 (时间维度) 上进行累加
            # index 0 是 t=1 的输出, index 1 是 t=1+2 的输出, 以此类推
            # Shape: [T, Batch_Size, Channels, H, W]
            snn_accumulated_features = torch.cumsum(spike_seq_T, dim=0)

            # 4. 扁平化特征 (Flatten) 以计算余弦相似度
            # Cosine Similarity 通常是在向量之间计算的。
            # 我们将 (Channels * H * W) 拉平为一个特征向量。
            # snn_flat Shape: [T, Batch_Size, Feature_Dim]
            snn_flat = snn_accumulated_features.view(int(self.T), snn_accumulated_features.shape[1], -1)
            
            # qann_flat Shape: [Batch_Size, Feature_Dim]
            qann_flat = QANN_feature.view(QANN_feature.shape[0], -1)
            
            # 5. 计算余弦相似度
            # qann_flat.unsqueeze(0) 将形状变为 [1, Batch_Size, Feature_Dim] 以便与 T 维度广播
            # dim=2 表示沿着特征向量的维度计算相似度
            # Result Shape: [T, Batch_Size]
            cosine_sims = F.cosine_similarity(snn_flat.float(), qann_flat.unsqueeze(0).float(), dim=2, eps=1e-8)
            
            # 6. 计算整个 Batch 的平均相似度 (用于打印或绘图)
            # Result Shape: [T] (包含 t=1 到 t=T 每个时间步的平均相似度)
            mean_cosine_sim_per_step = cosine_sims.mean(dim=1)
            abs_mean = (spike_seq_T.abs() < 1e-5).float().flatten(start_dim=1).mean(dim=1)
            
            print(f"{self.name} Mean Cosine Similarity per Time-Step: {mean_cosine_sim_per_step.detach().cpu().numpy()}")        
            # print(f"{self.name} Mean Absolution Value per Time-Step: {abs_mean.detach().cpu().numpy()}")   
            # if bias_term is not None:    
            #     print(f"{self.name} Bias Channel per Time-Step: {((bias_term/(bias_term.sum(dim=0)+0.00001)).mean(dim=-1)).detach().cpu().numpy()}") 
            # if self.name.count("blocks.0.attn.attn_softmax_IF") > 0:
            #     torch.save(spike_seq_T[0], f"{self.name}_feature.pth")
            # if self.name.count("blocks.11.attn.attn_softmax_IF") > 0:
                # torch.save(spike_seq_T[0], f"{self.name}_feature.pth")

        return spike_seq*self.q_threshold


class spiking_BatchNorm2d_MS(nn.Module):
    def __init__(self,bn:nn.BatchNorm1d,level,input_allcate=False):
        super(spiking_BatchNorm2d_MS, self).__init__()
        self.level = level
        self.bn = bn
        self.bn.running_mean.requires_grad = False
        self.bn.running_var.requires_grad = False

    def forward(self, input):
        P = input.shape[0]
        # x = input.reshape(torch.Size([int((self.level)),P//int((self.level))]) + input.shape[1:]).detach()
        # self.bn(x.sum(dim=0))

        # print("before BatchNorm",input.reshape(4,32,384,197).sum(dim=0).abs().mean())
        input_shape = len(input.shape)
        if input_shape == 4:
            B,H,N,C = input.shape
            input = input.reshape(B*H,N,C)
        if input_shape == 2:
            input = input.unsqueeze(1)
        input = input.transpose(-1,-2)
        # output = self.bn(input)
        output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()/self.level,running_var=self.bn.running_var.detach(),weight=self.bn.weight,bias=self.bn.bias/self.level,eps=self.bn.eps)
        output = output.transpose(-1,-2)
        # print(input.mean(),output.mean())
        if input_shape == 2:
            output = output.squeeze(1)
        if input_shape == 4:
            output = output.reshape(B,H,N,C)
        
        # print("after BatchNorm",output.reshape(4,32,384,197).detach().sum(dim=0).abs().mean())
        return output
        
        
class spiking_BatchNorm2d(nn.Module):
    def __init__(self,bn:nn.BatchNorm2d,level,input_allcate):
        super(spiking_BatchNorm2d, self).__init__()
        self.level = level
        self.fire_time = 0
        self.bn = bn
        self.bn.momentum = None
        self.input_allcate = input_allcate
        if self.input_allcate:
            self.input_allocator = torch.nn.Parameter(torch.ones(torch.Size([self.level-1, self.bn.running_mean.shape[0]]))/self.level,requires_grad=True)
        self.eps = bn.eps
        self.accu_input = 0.0
    
    def reset(self):
        # print("spiking_BatchNorm2d reset")
        self.fire_time = 0
        self.accu_input = 0.0
    
    def forward(self, input):
        self.bn.eval()
        self.accu_input = self.accu_input + input
        # print("self.bn.running_mean",self.bn.running_mean.mean())
        # print("self.fire_time",self.fire_time,"self.level",self.level,"self.bn.running_mean",self.bn.running_mean.mean().item(),"self.bn.running_var",self.bn.running_var.mean().item(),"self.bn.weight",self.bn.weight.mean().item(),"self.bn.bias",self.bn.bias.mean().item())
        if self.fire_time < self.level - 1:
            # self.bn.running_mean.data = self.bn.running_mean*self.input_allocator[self.fire_time].detach()
            # self.bn.bias.data = self.bn.bias*self.input_allocator[self.fire_time]
            input_shape = len(input.shape)
            if input_shape == 4:
                B,H,N,C = input.shape
                input = input.reshape(B*H,N,C)
            if input_shape == 2:
                input = input.unsqueeze(1)
            if self.input_allcate:
                input = input.transpose(-1,-2)
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()*self.input_allocator[self.fire_time].detach(),running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias*self.input_allocator[self.fire_time],eps=self.eps)
                output = output.transpose(-1,-2)
            else:
                input = input.transpose(-1,-2)
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()/self.level,running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias/self.level,eps=self.eps)
                output = output.transpose(-1,-2)
            if input_shape == 2:
                output = output.squeeze(1)
            if input_shape == 4:
                output = output.reshape(B,H,N,C)
            self.fire_time = self.fire_time + 1
            return output
        elif self.fire_time == self.level - 1:
            input_shape = len(input.shape)
            if input_shape == 4:
                B,H,N,C = input.shape
                input = input.reshape(B*H,N,C)
            if input_shape == 2:
                input = input.unsqueeze(1)
            if self.input_allcate:
                input = input.transpose(-1,-2)
                allocate = 1.0 - torch.sum(self.input_allocator,dim=0)
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()*allocate.detach(),running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias*allocate,eps=self.eps)
                output = output.transpose(-1,-2)
            else:
                input = input.transpose(-1,-2)
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()/self.level,running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias/self.level,eps=self.eps)
                output = output.transpose(-1,-2)
            self.fire_time = self.fire_time + 1
            if input_shape == 2:
                output = output.squeeze(1)
            if self.training:
                self.bn.train()
                accu_input = self.accu_input.transpose(-1,-2)
                if input_shape == 4:
                    B,H,N,C = self.accu_input.shape
                    accu_input = self.accu_input.reshape(B*H,N,C).transpose(-1,-2)
                if input_shape == 2:
                    accu_input = self.accu_input.unsqueeze(0).transpose(-1,-2)
                self.bn(accu_input)
            if input_shape == 4:
                output = output.reshape(B,H,N,C)
            return output
        else:
            input_shape = len(input.shape)
            if input_shape == 4:
                B,H,N,C = input.shape
                input = input.reshape(B*H,N,C)
            if input_shape == 2:
                input = input.unsqueeze(1)
            input = input.transpose(-1,-2)
            temp1 = self.bn.running_mean.clone()
            temp2 = self.bn.bias.clone()
            self.bn.running_mean.data = self.bn.running_mean*0.0
            self.bn.bias.data = self.bn.bias*0.0
            output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()/self.level,running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias/self.level,eps=self.eps)
            self.bn.running_mean.data = temp1
            self.bn.bias.data = temp2
            output = output.transpose(-1,-2)
            if input_shape == 2:
                output = output.squeeze(1)
            if input_shape == 4:
                output = output.reshape(B,H,N,C)
            return output


class spiking_BatchNorm2d_SS(nn.Module):
    def __init__(self,bn:nn.BatchNorm2d,level,input_allcate):
        super(spiking_BatchNorm2d_SS, self).__init__()
        self.level = level
        self.fire_time = 0
        self.bn = bn
        self.bn.momentum = 0.1
        self.input_allcate = input_allcate
        # self.register_buffer("running_mean",bn.running_mean.unsqueeze(-1).unsqueeze(-1))
        # self.register_buffer("running_var",bn.running_var.unsqueeze(-1).unsqueeze(-1))
        # self.register_buffer("eps",bn.eps)
        # self.running_mean = torch.nn.Parameter(bn.running_mean,requires_grad=False)
        # self.running_var = torch.nn.Parameter(bn.running_var,requires_grad=False)
        # self.weight = torch.nn.Parameter(bn.weight,requires_grad=False)
        # self.bias = torch.nn.Parameter(bn.bias,requires_grad=False)
        if self.input_allcate:
            self.input_allocator = torch.nn.Parameter(torch.ones(torch.Size([self.level-1, self.bn.running_mean.shape[0]]))/self.level,requires_grad=True)
        self.eps = bn.eps
        self.accu_input = 0.0
    
    def reset(self):
        # print("spiking_BatchNorm2d reset")
        self.fire_time = 0
        self.accu_input = 0.0
    
    def forward(self, input):
        self.bn.eval()
        self.accu_input = self.accu_input + input
        if self.fire_time < self.level - 1:
            if self.input_allcate:
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()*self.input_allocator[self.fire_time].detach(),running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias*self.input_allocator[self.fire_time],eps=self.eps)
            else:
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()/self.level,running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias/self.level,eps=self.eps)
            self.fire_time = self.fire_time + 1
            return output
        elif self.fire_time == self.level - 1:
            if self.input_allcate:
                allocate = 1.0 - torch.sum(self.input_allocator,dim=0)
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()*allocate.detach(),running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias*allocate,eps=self.eps)
            else:
                output = F.batch_norm(input=input, running_mean=self.bn.running_mean.detach()/self.level,running_var=self.bn.running_var,weight=self.bn.weight,bias=self.bn.bias/self.level,eps=self.eps)
            # output = ((input - self.running_mean*alloca)/torch.sqrt(self.running_var+self.eps))*self.weight + self.bias*alloca
            self.fire_time = self.fire_time + 1
            return output
        else:
            temp1 = self.bn.running_mean.clone()
            temp2 = self.bn.bias.clone()
            self.bn.running_mean.data = self.bn.running_mean*0.0
            self.bn.bias.data = self.bn.bias*0.0
            output = self.bn(input)
            # print("stable input",input.abs().mean().item(),output.abs().mean().item())
            self.bn.running_mean.data = temp1
            self.bn.bias.data = temp2
            return output


class Release_attn(nn.Module):
    def __init__(self,step):
        super(Release_attn, self).__init__()
        self.X = 0.0
        self.Y_pre = None
        self.step = step
        self.t = 0
    
    def reset(self):
        # print("Spiking_LayerNorm reset")
        self.X = 0.0
        self.Y_pre = None
        self.t = 0
        
    def forward(self,input):
        self.t = self.t + 1
        self.X = input + (self.X.detach() if torch.is_tensor(self.X) else self.X)
        if self.t <= self.step:
            Y = self.X * (self.step/self.t)
        else:
            Y = self.X
        if self.Y_pre is not None:
            Y_pre = self.Y_pre.detach().clone()
        else:
            Y_pre = 0.0
        self.Y_pre = Y
        return Y - Y_pre

# class Spiking_LayerNorm(nn.Module):
#     def __init__(self,dim,T,step, eps=1e-5, elementwise_affine=True):
#         super(Spiking_LayerNorm, self).__init__()
#         # self.layernorm = nn.LayerNorm(dim)
#         self.X = 0.0
#         self.Y_pre = None
#         self.eps = eps
#         self.T = T
#         self.step = step
#         self.t = 0 
#         self.last_mean = 0.0
#         self.last_var = 0.0
#         self.elementwise_affine = elementwise_affine
#         if self.elementwise_affine:
#             self.weight = nn.Parameter(torch.ones(dim))
#             self.bias = nn.Parameter(torch.zeros(dim))
#         else:
#             self.register_parameter('weight', None)
#             self.register_parameter('bias', None)

#     def reset(self):
#         # print("Spiking_LayerNorm reset")
#         self.X = 0.0
#         self.Y_pre = None
#         self.t = 0
        
#     def forward(self,input):
#         output = []
#         input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
#         self.X = 0.0 
#         for t in range(self.T):
#             self.X = input[t] + self.X
#             if torch.is_tensor(self.last_mean):
#                 this_mean = self.X.mean(dim=-1, keepdim=True) * (t/(self.T-1)) + self.last_mean * ((self.T-1-t)/(self.T-1))
#                 this_var = self.X.var(dim=-1, unbiased=False, keepdim=True) * (t/(self.T-1)) + self.last_var * ((self.T-1-t)/(self.T-1))
                
#                 Y = (self.X - this_mean) / torch.sqrt(this_var + self.eps)

#                 if self.elementwise_affine:
#                     Y = Y * self.weight + self.bias                
#             else:
#                 this_mean = self.X.mean(dim=-1, keepdim=True)
#                 this_var = self.X.var(dim=-1, unbiased=False, keepdim=True)                

#                 Y = (self.X - this_mean) / torch.sqrt(this_var + self.eps)

#                 if self.elementwise_affine:
#                     Y = Y * self.weight + self.bias                

#             if self.Y_pre is not None:
#                 Y_pre = self.Y_pre.detach().clone()
#             else:
#                 Y_pre = 0.0
#             self.Y_pre = Y
#             output.append(Y - Y_pre)

#         self.last_mean = self.X.mean(dim=[0,-1], keepdim=True)
#         self.last_var = self.X.var(dim=[0,-1], unbiased=False, keepdim=True)

#         return torch.cat(output, dim=0)

class Spiking_LayerNorm(nn.Module):
    def __init__(self,dim,T,step):
        super(Spiking_LayerNorm, self).__init__()
        self.layernorm = None
        self.X = 0.0
        self.Y_pre = None
        self.weight = None
        self.bias = None
        self.T = T
        self.t = 0
        self.step = step

        init_list = []
        self.param_number = self.step
        if self.param_number == 1:
            init_list.append(1 / self.step)
        else:
            for i in range(self.param_number-1):
                if i < self.step - 1:
                    init_list.append((i+1)/(self.step))
                else:
                    init_list.append(1.0)
        
        init_list.append(1.0)
        self.biasAllocator = nn.Parameter(torch.tensor(init_list),requires_grad=False)


    def reset(self):
        # print("Spiking_LayerNorm reset")
        self.X = 0.0
        self.Y_pre = None
        self.t = 0
        
    def forward(self,input):
        output = []
        input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
        # print("input.sum(dim=0).abs().mean()",input.sum(dim=0).abs().mean(), "after layernorm:", self.layernorm(input.sum(dim=0)).abs().mean())
        for t in range(self.T):
            self.X = input[t] + self.X
            if t < self.step:
                Y = self.layernorm(self.X)*self.biasAllocator[t]
            else:
                Y = self.layernorm(self.X)
            if self.Y_pre is not None:
                Y_pre = self.Y_pre.detach().clone()
            else:
                Y_pre = 0.0
            self.Y_pre = Y
            output.append(Y - Y_pre)
        return torch.cat(output, dim=0)
            # print("t=",t,"Y - Y_pre",(Y - Y_pre).mean())
        # ori_shape = input.shape
        # input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
        # input = torch.cumsum(input, dim=0)
        # output = self.layernorm(input)
        # output = torch.diff(output,dim=0,prepend=(output[0]*0.0).unsqueeze(0))
        # return output.reshape(ori_shape)

class Spiking_LayerNorm_SS(nn.Module):
    def __init__(self, dim, T, step, layernorm_instance=None):
        super(Spiking_LayerNorm_SS, self).__init__()
        
        # 共享或创建 LayerNorm
        if layernorm_instance is None:
            self.layernorm = nn.LayerNorm(dim)
        else:
            self.layernorm = layernorm_instance

        self.T = T
        self.step = step

        # === 初始化 scaling 参数 (复制原逻辑) ===
        init_list = []
        self.param_number = self.step
        if self.param_number == 1:
            init_list.append(1 / self.step)
        else:
            for i in range(self.param_number - 1):
                if i < self.step - 1:
                    init_list.append((i + 1) / (self.step))
                else:
                    init_list.append(1.0)
        init_list.append(1.0)
        self.biasAllocator = nn.Parameter(torch.tensor(init_list), requires_grad=False)
        
        # === 内部状态 ===
        self.sum_x = None      # 对应 self.X
        self.last_y = None     # 对应 self.Y_pre
        self.current_t = 0     # 时间步计数器

    def reset(self):
        """每个 Batch 开始前调用"""
        self.sum_x = None
        self.last_y = None
        self.current_t = 0
        
    def forward(self, x):
        # x shape: [B, C] (当前时刻输入)
        
        # 1. 初始化状态 (如果是 t=0)
        if self.current_t == 0 or self.sum_x is None:
            self.sum_x = torch.zeros_like(x)
            # 初始 last_y 为 0 (对应 MS 代码中的 Y_pre=0.0)
            self.last_y = 0.0 

        # 2. 累加 (Accumulation)
        self.sum_x = self.sum_x + x
        
        # 3. LayerNorm + Scaling
        # 计算当前的 LayerNorm 结果
        # 注意：这里直接使用 self.layernorm，因为它已经是指向同一个对象了
        normed_x = self.layernorm(self.sum_x)
        
        # 应用时间系数
        if self.current_t < self.step:
            current_y = normed_x * self.biasAllocator[self.current_t]
        else:
            current_y = normed_x
            
        # 4. 差分 (Diff)
        # 获取上一时刻的 Y (detach)
        # 对应 MS 代码 logic: Y_pre = self.Y_pre.detach().clone()
        if isinstance(self.last_y, torch.Tensor):
            y_pre_val = self.last_y.detach() # clone 不是必须的，因为这里只读
        else:
            y_pre_val = 0.0
            
        output = current_y - y_pre_val
        
        # 更新状态
        self.last_y = current_y
        self.current_t += 1
        
        return output



class spiking_dyt(nn.Module):
    def __init__(self,dyt,step,T):
        super(spiking_dyt, self).__init__()
        self.X = 0.0
        # self.gamma = dyt.gamma
        # self.alpha = dyt.alpha
        self.beta = nn.Parameter(dyt.beta.data, requires_grad=True)
        self.dyt = dyt
        self.dyt.beta.data = self.dyt.beta * 0.0
        self.dyt.beta.requires_grad = False
        # self.dyt.gamma.requires_grad = False
        # self.dyt.alpha.requires_grad = False
        self.step = step
        self.t = 0
        self.T = T
        # self.divide = torch.tensor([min(1.0,1.0*(i+1)/self.step) for i in range(self.T)])
        # print(self.divide)
        
    
    def reset(self):
        # print("spiking_softmax reset")
        self.X = 0.0
        self.t = 0
    
    def forward(self,input):
        # ori_shape = input.shape
        # input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
        # self.X = torch.cumsum(input, dim=0) - input
        # Y = self.gamma * torch.sinh(self.alpha * input) / (torch.cosh(self.alpha*self.X) * torch.cosh(self.alpha*(input + self.X))) + self.beta/self.T
        # return Y.reshape(ori_shape)
        ori_shape = input.shape
        input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
        input = torch.cumsum(input, dim=0)
        output = self.dyt(input)
        output = torch.diff(output,dim=0,prepend=(output[0]*0.0).unsqueeze(0))
        output[:self.step] = output[:self.step] + self.beta/self.step
        return output.reshape(ori_shape)
        
        
class SpikeMaxPooling_SS(nn.Module):
    def __init__(self,maxpool:nn.MaxPool2d,step,T):
        # take from 
        super(SpikeMaxPooling_SS, self).__init__()
        self.X = None
        self.Y_pre = None
        self.step = step
        self.maxpool = maxpool
        self.stride = maxpool.stride
        self.t = 0
        self.T = T
        # print(self.divide)
    
    def reset(self):
        # print("spiking_softmax reset")
        self.X = None
        self.Y_pre = None       
        self.t = 0
    
    def forward(self,input):
        if self.X is None:
            output = self.maxpool(input)
            self.X = input
        else:
            output = self.maxpool(self.X + input) - self.maxpool(self.X)
            self.X = self.X + input
        return output




class SDyHT_Softmax_MS(nn.Module):
    def __init__(self, H, init_alpha=1.0, level=256,
                 init_scale_factor=196 / 1600, T=32, step=None,
                 neuron_layer=None):
        super().__init__()
        self.H = H
        self.alpha_init_value = float(init_alpha)
        self.scale_factor_init_value = float(init_scale_factor)
        self.kernel_size = 3
        self.T = T
        self.step = int(step) if step is not None else int(level // 2 - 1)
        self.level = level
        self.neuron_layer = neuron_layer or ST_BIFNeuron_MS

        self.alpha = nn.Parameter(torch.full((H,), self.alpha_init_value))
        self.gamma = nn.Parameter(torch.ones(1))
        self.lammba = nn.Parameter(torch.ones(1), requires_grad=True)
        self.scale_factor = nn.Parameter(
            torch.ones(1) * self.scale_factor_init_value)

        self.quan1 = self.neuron_layer(
            q_threshold=torch.tensor(1.0), level=level, sym=False, T=T,
            C=H, step=self.step, qkvIF=False)
        self.quan2 = self.neuron_layer(
            q_threshold=torch.tensor(1.0), level=level, sym=True, T=T,
            C=H, step=self.step, qkvIF=False)
        self.quan3 = self.neuron_layer(
            q_threshold=torch.tensor(1.0), level=level, sym=True, T=T,
            C=H, step=self.step, qkvIF=False)
        self._set_default_quan_range(self.quan1, sym=False)
        self._set_default_quan_range(self.quan2, sym=True)
        self._set_default_quan_range(self.quan3, sym=True)

    def _set_default_quan_range(self, neuron, sym=False):
        device = neuron.pos_max.device
        neuron.pos_max = torch.tensor(self.level // 2 - 1, device=device)
        if sym:
            neuron.neg_min = torch.tensor(-self.level // 2 + 1, device=device)
        else:
            neuron.neg_min = torch.tensor(0, device=device)

    def _copy_quan_state(self, neuron, quan):
        if quan.pos_max == 'full':
            raise ValueError("SDyHT_Softmax_MS does not support level >= 512 quantizers.")
        device = neuron.q_threshold.device
        threshold = torch.minimum(
            quan.s.detach().abs().to(device),
            quan.s_max.detach().abs().to(device))
        neuron.q_threshold.data.copy_(threshold)
        neuron.pos_max = quan.pos_max_buf.detach().clone().to(device)
        neuron.neg_min = quan.neg_min_buf.detach().clone().to(device)
        if hasattr(neuron, "sym"):
            neuron.sym = quan.sym
        if (hasattr(neuron, "bias_channel")
                and hasattr(quan, "bias_channel")
                and neuron.bias_channel.shape == quan.bias_channel.shape):
            neuron.bias_channel.data.copy_(quan.bias_channel.detach().to(device))
        if hasattr(neuron, "init"):
            neuron.init = True

    def load_from_qdyht(self, qdyht):
        with torch.no_grad():
            self.alpha.data.copy_(qdyht.alpha.detach().to(self.alpha.device))
            self.gamma.data.copy_(qdyht.gamma.detach().to(self.gamma.device))
            self.lammba.data.copy_(qdyht.lammba.detach().to(self.lammba.device))
            self.scale_factor.data.copy_(
                qdyht.scale_factor.detach().to(self.scale_factor.device))
            self._copy_quan_state(self.quan1, qdyht.quan1)
            self._copy_quan_state(self.quan2, qdyht.quan2)
            self._copy_quan_state(self.quan3, qdyht.quan3)
        return self

    def reset_parameters(self):
        nn.init.constant_(self.alpha, self.alpha_init_value)
        nn.init.constant_(self.gamma, 1.0)
        nn.init.constant_(self.lammba, 1.0)
        nn.init.constant_(self.scale_factor, self.scale_factor_init_value)

    def reset(self):
        self.quan1.reset()
        self.quan2.reset()
        self.quan3.reset()

    def extra_repr(self):
        return f"SDyHT_Softmax_MS(H={self.H}, T={self.T}, neuron_layer={self.neuron_layer.__name__}, alpha_init={self.alpha_init_value}, gamma={self.gamma.item():.4f}, lammba={self.lammba.mean().item():.4f})"

    def _low_pass(self, x):
        B, H, N_q, N_k = x.shape
        x_low = F.avg_pool1d(
            x.view(B * H, N_q, N_k),
            kernel_size=self.kernel_size,
            padding=1,
            stride=1)
        return x_low.view(B, H, N_q, N_k)

    def _forward_raw(self, x):
        alpha_view = self.alpha.view(1, -1, 1, 1).to(x.dtype)
        lammba_view = self.lammba.view(1, -1, 1, 1).to(x.dtype)
        use_inference_memory_path = (
            not self.training and not torch.is_grad_enabled()
        )

        x = x * self.scale_factor.to(x.dtype)
        x_low = self.quan1(x)
        x_low = self._low_pass(x_low)
        if use_inference_memory_path:
            x_low.mul_(lammba_view)
        else:
            x_low = x_low * lammba_view
        x_low = self.quan2(x_low)
        x = self.quan3(x)
        if use_inference_memory_path:
            return x.sub_(x_low).mul_(alpha_view)
        return (x - x_low) * alpha_view

    def forward(self, x):
        # out = torch.clip(self._forward_raw(x), 0.0, 1.0)
        out = self._forward_raw(x)
        if not self.training and not torch.is_grad_enabled():
            return out.mul_(self.gamma.to(x.dtype))
        return out * self.gamma.to(x.dtype)


class SDyHT_Softmax_SS(nn.Module):
    def __init__(self, H, init_alpha=1.0, level=256,
                 init_scale_factor=196 / 1600, T=32, step=None,
                 neuron_layer=None):
        super().__init__()
        self.H = H
        self.alpha_init_value = float(init_alpha)
        self.scale_factor_init_value = float(init_scale_factor)
        self.kernel_size = 3
        self.T = T
        self.step = int(step) if step is not None else int(level // 2 - 1)
        self.level = level
        self.neuron_layer = neuron_layer or ST_BIFNeuron_SS

        self.alpha = nn.Parameter(torch.full((H,), self.alpha_init_value))
        self.gamma = nn.Parameter(torch.ones(1))
        self.lammba = nn.Parameter(torch.ones(1), requires_grad=True)
        self.scale_factor = nn.Parameter(
            torch.ones(1) * self.scale_factor_init_value)

        self.quan1 = self.neuron_layer(
            q_threshold=torch.tensor(1.0), level=level, sym=False, T=T,
            C=H, step=self.step, qkvIF=False)
        self.quan2 = self.neuron_layer(
            q_threshold=torch.tensor(1.0), level=level, sym=True, T=T,
            C=H, step=self.step, qkvIF=False)
        self.quan3 = self.neuron_layer(
            q_threshold=torch.tensor(1.0), level=level, sym=True, T=T,
            C=H, step=self.step, qkvIF=False)
        self._set_default_quan_range(self.quan1, sym=False)
        self._set_default_quan_range(self.quan2, sym=True)
        self._set_default_quan_range(self.quan3, sym=True)

    def _set_default_quan_range(self, neuron, sym=False):
        device = neuron.pos_max.device
        neuron.pos_max = torch.tensor(self.level // 2 - 1, device=device)
        if sym:
            neuron.neg_min = torch.tensor(-self.level // 2 + 1, device=device)
        else:
            neuron.neg_min = torch.tensor(0, device=device)

    def _copy_quan_state(self, neuron, quan):
        if quan.pos_max == 'full':
            raise ValueError("SDyHT_Softmax_SS does not support level >= 512 quantizers.")
        device = neuron.q_threshold.device
        threshold = torch.minimum(
            quan.s.detach().abs().to(device),
            quan.s_max.detach().abs().to(device))
        neuron.q_threshold.data.copy_(threshold)
        neuron.pos_max = quan.pos_max_buf.detach().clone().to(device)
        neuron.neg_min = quan.neg_min_buf.detach().clone().to(device)
        if hasattr(neuron, "sym"):
            neuron.sym = quan.sym
        if (hasattr(neuron, "bias_channel")
                and hasattr(quan, "bias_channel")
                and neuron.bias_channel.shape == quan.bias_channel.shape):
            neuron.bias_channel.data.copy_(quan.bias_channel.detach().to(device))
        if hasattr(neuron, "init"):
            neuron.init = True

    def load_from_qdyht(self, qdyht):
        with torch.no_grad():
            self.alpha.data.copy_(qdyht.alpha.detach().to(self.alpha.device))
            self.gamma.data.copy_(qdyht.gamma.detach().to(self.gamma.device))
            self.lammba.data.copy_(qdyht.lammba.detach().to(self.lammba.device))
            self.scale_factor.data.copy_(
                qdyht.scale_factor.detach().to(self.scale_factor.device))
            self._copy_quan_state(self.quan1, qdyht.quan1)
            self._copy_quan_state(self.quan2, qdyht.quan2)
            self._copy_quan_state(self.quan3, qdyht.quan3)
        return self

    def reset_parameters(self):
        nn.init.constant_(self.alpha, self.alpha_init_value)
        nn.init.constant_(self.gamma, 1.0)
        nn.init.constant_(self.lammba, 1.0)
        nn.init.constant_(self.scale_factor, self.scale_factor_init_value)

    def reset(self):
        self.quan1.reset()
        self.quan2.reset()
        self.quan3.reset()

    def extra_repr(self):
        return f"SDyHT_Softmax_SS(H={self.H}, T={self.T}, neuron_layer={self.neuron_layer.__name__}, alpha_init={self.alpha_init_value}, gamma={self.gamma.item():.4f}, lammba={self.lammba.mean().item():.4f})"

    def _low_pass(self, x):
        B, H, N_q, N_k = x.shape
        x_low = F.avg_pool1d(
            x.view(B * H, N_q, N_k),
            kernel_size=self.kernel_size,
            padding=1,
            stride=1)
        return x_low.view(B, H, N_q, N_k)

    def _forward_raw(self, x):
        alpha_view = self.alpha.view(1, -1, 1, 1).to(x.dtype)
        lammba_view = self.lammba.view(1, -1, 1, 1).to(x.dtype)
        use_inference_memory_path = (
            not self.training and not torch.is_grad_enabled()
        )

        x = x * self.scale_factor.to(x.dtype)
        x_low = self.quan1(x)
        x_low = self._low_pass(x_low)
        if use_inference_memory_path:
            x_low.mul_(lammba_view)
        else:
            x_low = x_low * lammba_view
        x_low = self.quan2(x_low)
        x = self.quan3(x)
        if use_inference_memory_path:
            return x.sub_(x_low).mul_(alpha_view)
        return (x - x_low) * alpha_view

    def forward(self, x):
        out = self._forward_raw(x)
        if not self.training and not torch.is_grad_enabled():
            return out.mul_(self.gamma.to(x.dtype))
        return out * self.gamma.to(x.dtype)


class spiking_softmax(nn.Module):
    def __init__(self,step,T):
        super(spiking_softmax, self).__init__()
        self.X = 0.0
        self.Y_pre = None
        self.step = step
        self.t = 0
        self.T = T
        # print(self.divide)

        init_list = []
        self.param_number = self.step
        if self.param_number == 1:
            init_list.append(self.step)
        else:
            for i in range(self.param_number-1):
                if i < self.step - 1:
                    init_list.append((self.step)/(i+1))
                else:
                    init_list.append(1.0)
        
        init_list.append(1.0)
        self.biasAllocator = nn.Parameter(torch.tensor(init_list),requires_grad=False)
    
    def reset(self):
        # print("spiking_softmax reset")
        self.X = 0.0
        self.Y_pre = None       
        self.t = 0
    
    def forward(self, input):
        ori_shape = input.shape
        # 维度重塑
        input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
        
        # 累加操作
        input = torch.cumsum(input, dim=0)
        
        # 【修改部分开始】
        # 使用列表收集每一时刻的结果，避免原位修改(in-place)导致的梯度报错
        processed_input = []
        limit = min(self.step, self.T)
        
        for i in range(self.T):
            if i < limit:
                # 对前 step 个时间步进行加权（非原位操作）
                processed_input.append(input[i] * self.biasAllocator[i])
            else:
                # 其他时间步保持不变
                processed_input.append(input[i])
        
        # 将列表重新堆叠回张量
        input = torch.stack(processed_input, dim=0)
        # 【修改部分结束】

        output = F.softmax(input, dim=-1)  
        
        # 差分操作 (这里保持原样，prepend的处理是安全的)
        output = torch.diff(output, dim=0, prepend=(output[0]*0.0).unsqueeze(0))
        
        return output.reshape(ori_shape)

class spiking_softmax_SS(nn.Module):
    def __init__(self, step, T):
        super(spiking_softmax_SS, self).__init__()
        self.step = step
        self.T = T
        
        # === 参数初始化 (完全复制 MS 的逻辑) ===
        init_list = []
        self.param_number = self.step
        if self.param_number == 1:
            init_list.append(self.step)
        else:
            for i in range(self.param_number - 1):
                if i < self.step - 1:
                    init_list.append((self.step) / (i + 1))
                else:
                    init_list.append(1.0)
        init_list.append(1.0)
        self.biasAllocator = nn.Parameter(torch.tensor(init_list), requires_grad=False)

        # === 内部状态定义 ===
        self.sum_input = None       # 对应 MS 的 cumsum
        self.last_softmax = None    # 对应 MS 的 diff (保存 t-1 的结果)
        self.current_t = 0          # 当前时间步计数

    def reset(self):
        """
        每个 Batch 开始前必须调用
        """
        self.sum_input = None
        self.last_softmax = None
        self.current_t = 0
    
    def forward(self, x):
        # x: [B, N, C] or [B, C] (当前时刻的输入)
        
        # 1. 状态初始化 (如果是时间步 0)
        if self.current_t == 0 or self.sum_input is None:
            self.sum_input = torch.zeros_like(x)
            # last_softmax 初始为 0，因为 diff 的 prepend 是 0
            self.last_softmax = torch.zeros_like(x) 

        # 2. 累加 (CumSum)
        # 注意：不要用 += (in-place)，为了梯度安全用 = +
        self.sum_input = self.sum_input + x
        
        # 3. Apply Scaling (分步加权)
        limit = min(self.step, self.T)
        scale_factor = 1.0
        
        if self.current_t < limit:
            scale_factor = self.biasAllocator[self.current_t]
        
        # 计算当前时刻的加权输入
        scaled_input = self.sum_input * scale_factor
        
        # 4. Softmax
        current_softmax = F.softmax(scaled_input, dim=-1)
        
        # 5. Diff (差分)
        # y_t = softmax_t - softmax_{t-1}
        output = current_softmax - self.last_softmax
        
        # 更新状态供下一时刻使用
        self.last_softmax = current_softmax
        self.current_t += 1
        
        return output

def grad_scale(x, scale):
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad

def floor_pass(x):
    y = x.floor()
    y_grad = x
    return (y - y_grad).detach() + y_grad

def round_pass(x):
    y = x.round()
    y_grad = x
    return (y - y_grad).detach() + y_grad

def threshold_optimization(data, quantization_level=255, n_trial=300, eps=1e-10):
    '''
    This function collect the activation data and find the optimized clipping
    threshold using KL_div as metric. Since this method is originated from
    post-training quantization which adopted in Tensor-RT, we keep the number of
    bits here.
    Args:
        data(numpy array): activation data
        n_bit(int):
        n_trial(int): the searching steps.
        eps(float): add eps at the average bin step for numberical stability.

    '''

    n_lvl = quantization_level  # quantization levels
    n_half_lvls = (quantization_level)//2
    n_bin_edge = n_lvl * n_trial + 1

    data_max = np.max(np.abs(data))
    hist, bin_edge = np.histogram(data.flatten(),
                                  bins=np.linspace(-data_max,
                                                   data_max,
                                                   num=n_bin_edge))

    mid_idx = int((len(hist)) / 2)
    start_idx = 100
    # log the threshold and corresponding KL-divergence
    kl_result = np.empty([len(range(start_idx, n_trial + 1)), 2])

    for i in range(start_idx, n_trial + 1):
        ref_dist = np.copy(hist[mid_idx - i * n_half_lvls:mid_idx +
                                i * n_half_lvls])
        # merge the outlier
        ref_dist[0] += hist[:mid_idx - i * n_half_lvls].sum()
        ref_dist[-1] += hist[mid_idx + i * n_half_lvls:].sum()
        # perform quantization: bins merge and expansion
        reshape_dim = int(len(ref_dist) / n_lvl)
        ref_dist_reshape = ref_dist.reshape(n_lvl, i)
        # merge bins for quantization
        ref_dist_merged = ref_dist_reshape.sum(axis=1)
        nonzero_mask = (ref_dist_reshape != 0
                        )  # obtain the mask of non-zero bins
        # in each merged large bin, get the average bin_count
        average_bin_count = ref_dist_merged / (nonzero_mask.sum(1) + eps)
        # expand the merged bins back
        expand_bin_count = np.expand_dims(average_bin_count,
                                          axis=1).repeat(i, axis=1)
        candidate_dist = (nonzero_mask * expand_bin_count).flatten()
        kl_div = scipy.stats.entropy(candidate_dist / candidate_dist.sum(),
                                     ref_dist / ref_dist.sum())
        #log threshold and KL-divergence
        current_th = np.abs(
            bin_edge[mid_idx - i * n_half_lvls])  # obtain current threshold
        kl_result[i -
                  start_idx, 0], kl_result[i -
                                           start_idx, 1] = current_th, kl_div

    # based on the logged kl-div result, find the threshold correspond to the smallest kl-div
    th_sel = kl_result[kl_result[:, 1] == kl_result[:, 1].min()][0, 0]
    print(f"Threshold calibration of current layer finished!, calculate threshold {th_sel}")

    return th_sel

def set_init_false(model):
    def set_init_false_inner(model):
        children = list(model.named_children())
        for name, child in children:
            if isinstance(child, QAttention_without_softmax) or isinstance(child, QWindowAttention):
                child.init = True
            if isinstance(child, MyQuan) or isinstance(child, MyQuanRound):
                child.init_state = child.batch_init
                child.s.data = child.s.data * child.pos_max_buf.data / child.pos_max
                child.s_max.data = child.s_max.data * child.pos_max_buf.data / child.pos_max
                device = child.pos_max_buf.device
                child.pos_max_buf.data = torch.tensor(child.pos_max).to(device)
                child.neg_min_buf.data = torch.tensor(child.neg_min).to(device)
                # print("child.pos_max_buf",child.pos_max_buf,"child.neg_min_buf", child.neg_min_buf, "child.s.data", child.s.data)
            else:
                set_init_false_inner(child)
    set_init_false_inner(model)

def cal_overfire_loss(model):
    if _overfire_group_lasso_terms:
        total_group_norm = torch.stack(
            [group_norm_sum for group_norm_sum, _ in _overfire_group_lasso_terms]
        ).sum()
        total_group_count = sum(
            group_norm_count for _, group_norm_count in _overfire_group_lasso_terms
        )
        return total_group_norm / total_group_count

    if model is not None:
        for param in model.parameters():
            return param.new_zeros(())
        for buffer in model.buffers():
            return buffer.new_zeros(())
    return torch.tensor(0.0)

def clip(x, eps):
    x_clip = torch.where(x > eps, x, eps)
    return x - x.detach() + x_clip.detach()

@triton.jit
def _quant_fwd_kernel(
    X_ptr,          # 输入数据指针
    Bias_ptr,       # Channel Bias 指针
    S_ptr,          # Scale S 指针
    Out_ptr,        # 输出数据指针
    stride_xm, stride_xn,      # X 的 stride
    stride_outm, stride_outn,  # Output 的 stride
    M, N,           # M: Flatten后的行数, N: Channel数
    min_val, max_val, # 量化截断范围
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    mask_n = offs_n < N
    
    # --- Load Data ---
    # 计算指针
    bias_ptrs = Bias_ptr + offs_n
    x_ptrs = X_ptr + (offs_m[:, None] * stride_xm + offs_n[None, :] * stride_xn)
    
    # Load
    x = tl.load(x_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
    
    # [FIX] 错误修正点：
    # bias_ptrs 是 1D 的，所以 mask 也必须用 1D 的 mask_n，不能用 mask_n[None, :]
    bias = tl.load(bias_ptrs, mask=mask_n, other=0.0)
    
    s = tl.load(S_ptr)
    
    # --- Compute ---
    # bias 读进来是 1D [BLOCK_N]，x 是 2D [BLOCK_M, BLOCK_N]
    # 在 Triton 中我们需要显式广播或者依赖隐式广播，这里用 bias[None, :] 显式广播更安全
    x_biased = x + bias[None, :]
    
    x_scaled = x_biased / s
    
    # 使用 libdevice.nearbyint 进行四舍五入 (对应 round to even)
    # 如果你的 triton 版本找不到这个，可以用 tl.math.round 或 tl.extra.cuda.libdevice.nearbyint
    x_rounded = tl.floor(x_scaled + 0.5)
 
    x_clamped = tl.clamp(x_rounded, min_val, max_val)
    output = x_clamped * s
    
    # --- Store ---
    out_ptrs = Out_ptr + (offs_m[:, None] * stride_outm + offs_n[None, :] * stride_outn)
    tl.store(out_ptrs, output, mask=mask_m[:, None] & mask_n[None, :])
# =============================================================================
# 3. Autograd Function (连接 PyTorch 和 Triton)
# =============================================================================

class TritonQuantFunc(Function):
    @staticmethod
    def forward(ctx, x, s, bias, pos_max, neg_min, s_max, grad_scale_func):
        # 1. 形状分析
        channel_num = bias.numel()
        original_shape = x.shape
        total_elements = x.numel()
        
        # 标记是否处于“特殊模式”（即无法匹配 channel_num，需要忽略 bias）
        use_bias = False
        is_4d_special = False
        
        # 尝试匹配形状
        if x.shape[-1] == channel_num:
            # 情况 A: 标准 (B, ..., C) -> Flatten
            x_2d = x.reshape(-1, channel_num).contiguous()
            use_bias = True
        
        elif x.dim() == 4 and (x.shape[1] * x.shape[3] == channel_num):
             # 情况 B: 特殊转置 (B, H, N, C) -> (B, N, H*C)
             # 注意：原代码逻辑是 H*C 对应 channel_num (例如 6*64=384)
             x_2d = x.permute(0, 2, 1, 3).reshape(-1, channel_num).contiguous()
             is_4d_special = True
             use_bias = True
             
        else:
             # 情况 C (即你报错的情况): 维度完全对不上 (例如 Attention Map: B, H, N, N)
             # 此时无法应用 384 维的 Bias。
             # 策略：完全 Flatten 为 (Total, 1)，并使用一个全是 0 的 Dummy Bias。
             # 这对应原代码中的 `else: x_q = x` (即不加 bias)
             x_2d = x.reshape(-1, 1).contiguous()
             use_bias = False 

        M, N = x_2d.shape
        
        # 2. 准备 Bias
        if use_bias:
            bias_ptr = bias
        else:
            # 创建一个临时的 0 bias (长度为 1)
            # 注意：必须在同设备上
            bias_ptr = torch.zeros(1, dtype=x.dtype, device=x.device)

        # 3. 启动 Kernel
        output = torch.empty_like(x_2d)
        
        BLOCK_M = 32
        BLOCK_N = triton.next_power_of_2(N)
        
        # 边界检查: 如果 N=1 (情况C)，Block_N=1
        if BLOCK_N < 16: BLOCK_N = 16 # 避免太小效率低，虽然 N=1 但我们会 mask 掉多余的
        
        grid = (triton.cdiv(M, BLOCK_M), )
        f_min = float(neg_min.item()) if isinstance(neg_min, torch.Tensor) else float(neg_min)
        f_max = float(pos_max.item()) if isinstance(pos_max, torch.Tensor) else float(pos_max)

        _quant_fwd_kernel[grid](
            x_2d, bias_ptr, s, output,
            x_2d.stride(0), x_2d.stride(1),
            output.stride(0), output.stride(1),
            M, N,
            f_min, f_max,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N
        )
        
        # 4. Save Context
        ctx.save_for_backward(x_2d, s, bias, s_max)
        ctx.grad_scale_func = grad_scale_func
        ctx.quant_params = (f_min, f_max)
        
        # 记录恢复形状所需的信息
        ctx.shape_info = (is_4d_special, original_shape, use_bias)
        
        # 5. 还原形状
        if is_4d_special:
             B, Head, N, C = original_shape
             return output.view(B, N, Head, C).permute(0, 2, 1, 3)
        else:
             return output.view(original_shape)

    @staticmethod
    def backward(ctx, grad_output):
        x, s, bias, s_max = ctx.saved_tensors
        f_min, f_max = ctx.quant_params
        grad_scale_func = ctx.grad_scale_func
        is_4d_special, original_shape, use_bias = ctx.shape_info
        
        # 1. Reshape grad_output
        if is_4d_special:
             grad_output_2d = grad_output.permute(0, 2, 1, 3).reshape(-1, bias.numel()).contiguous()
        elif use_bias:
             grad_output_2d = grad_output.reshape(-1, bias.numel()).contiguous()
        else:
             # Case C: Flatten to (-1, 1)
             grad_output_2d = grad_output.reshape(-1, 1).contiguous()

        # 2. Re-compute (Rematerialization)
        with torch.enable_grad():
            x_in = x.detach().requires_grad_(True)
            s_in = s.detach().requires_grad_(True)
            # 如果用了 bias，才计算 bias 的梯度；否则用 dummy
            if use_bias:
                bias_in = bias.detach().requires_grad_(True)
            else:
                bias_in = torch.zeros(1, device=x.device, dtype=x.dtype).requires_grad_(True)
            
            Q = abs(f_max)
            s_grad_scale = 1.0 / math.sqrt(Q * x_in.numel())
            
            s_scale_calc = grad_scale_func(torch.min(s_in, s_max), s_grad_scale)
            bias_scale_calc = grad_scale_func(bias_in, s_grad_scale)
            
            # Logic
            if use_bias:
                x_q = x_in + bias_scale_calc
            else:
                # 显式广播：x_in 是 (M, 1), bias_scale 是 (1)
                x_q = x_in # 实际上忽略 bias
            
            inv_s = 1.0 / s_scale_calc
            q_unrounded = x_q * inv_s
            q = q_unrounded.round()
            q_ste = (q - q_unrounded).detach() + q_unrounded
            q_clamped = torch.clamp(q_ste, min=f_min, max=f_max)
            out_recomputed = q_clamped * s_scale_calc
            
            out_recomputed.backward(grad_output_2d)
        
        # 3. Restore Gradients
        grad_x = x_in.grad
        if grad_x is not None:
            if is_4d_special:
                B, Head, N, C = original_shape
                grad_x = grad_x.view(B, N, Head, C).permute(0, 2, 1, 3)
            else:
                grad_x = grad_x.view(original_shape)
        
        grad_bias = bias_in.grad if use_bias else None
        
        return grad_x, s_in.grad, grad_bias, None, None, None, None
# =============================================================================
# 4. 完整的 Module 类
# =============================================================================

class MyQuan(nn.Module):
    def __init__(self, 
                 level, 
                 sym=False, 
                 cal_loss=False, 
                 channel_num=384, 
                 use_checkpoint=False, 
                 **kwargs):
        super(MyQuan, self).__init__()

        self.s_init = 0.0
        self.level = level
        self.sym = sym
        self.channel_num = channel_num
        self.use_checkpoint = use_checkpoint # 注意：Triton版本自带类似ckpt的显存优化

        # ---------- 量化范围初始化 ----------
        if level >= 512:
            print("level", level)
            self.pos_max = 'full'
            self.neg_min = None
            self.register_buffer("pos_max_buf", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("neg_min_buf", torch.tensor(0.0, dtype=torch.float32))
        else:
            # print("level", level) # Optional print
            if sym:
                pos = float(level // 2 - 1)
                neg = float(-level // 2 + 1)
            else:
                pos = float(level // 2 - 1)
                neg = float(0.0)

            self.pos_max = pos
            self.neg_min = neg

            self.register_buffer("pos_max_buf", torch.tensor(pos, dtype=torch.float32))
            self.register_buffer("neg_min_buf", torch.tensor(neg, dtype=torch.float32))

        # ---------- 参数 ----------
        self.s = nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.batch_init = 20
        self.s_max = nn.Parameter(torch.tensor(1000.0, dtype=torch.float32), requires_grad=False)
        self.bias_channel = nn.Parameter(
            torch.zeros(self.channel_num, dtype=torch.float32),
            requires_grad=False
        )

        self.init_state = 0
        self.debug = False
        self.tfwriter = None
        self.global_step = 0.0
        self.name = "myquan_triton"
        self.record = True
        self.cal_loss = cal_loss
        self.print_dist = False
        self.use_smax_forward = False

    def __repr__(self):
        return (f"MyQuanTriton(level={self.level}, sym={self.sym}, "
                f"pos_max={self.pos_max_buf.data.item()}, neg_min={self.neg_min_buf.data.item()}, "
                f"s={self.s.data}, s_max={self.s_max.data})")

    def reset(self):
        self.history_max = torch.tensor(0.0)
        self.init_state = 0
        self.is_init = True

    def profiling(self, name, tfwriter, global_step):
        self.debug = True
        self.name = name
        self.tfwriter = tfwriter
        self.global_step = global_step

    # ---------------------- 内部：初始化 s ---------------------- #
    def _init_scale(self, x_for_init):
        if (not self.training) or self.init_state != 0 or self.pos_max == 'full':
            return False

        with torch.no_grad():
            # mean_abs = x_for_init.detach().abs().mean().to(torch.float32)
            # Q = float(abs(self.pos_max))
            # if self.sym:
            #     s_val = mean_abs * 2.0 / math.sqrt(Q)
            # else:
            #     s_val = mean_abs * 4.0 / math.sqrt(Q)

            # s_val = torch.clamp(s_val, min=1e-3)
            
            x_scale = x_for_init.detach().to(torch.float32)
            s_base = (x_scale.max() - x_scale.min()) / (self.pos_max - self.neg_min)
            s_base = torch.abs(s_base).clamp_min(1e-6)

            flat = x_scale.reshape(-1)
            max_search_elements = 131072
            if flat.numel() > max_search_elements:
                step = math.ceil(flat.numel() / max_search_elements)
                flat = flat[::step][:max_search_elements]

            min_val = torch.as_tensor(self.neg_min, device=flat.device, dtype=flat.dtype)
            max_val = torch.as_tensor(self.pos_max, device=flat.device, dtype=flat.dtype)
            best_s = s_base
            best_err = None
            for ratio in torch.linspace(0.25, 1.25, steps=21, device=flat.device, dtype=flat.dtype):
                s_candidate = (s_base * ratio).clamp_min(1e-6)
                q = torch.clamp(torch.round(flat / s_candidate), min=min_val, max=max_val)
                err = torch.mean((q * s_candidate - flat).pow(2))
                err_value = err.item()
                if best_err is None or err_value < best_err:
                    best_err = err_value
                    best_s = s_candidate
            s_val = best_s
            
            self.s.data.copy_(s_val)
            self.init_state = 1

        return True

    # ---------------------- Forward ---------------------- #
    def forward(self, x):
        # 1. 检查是否跳过量化
        if self.pos_max == 'full':
            return x
        # return F.relu(x)

        input_dtype = x.dtype

        # 2. 动态初始化 (Training only)
        if self.training and self.init_state == 0:
            # 这里的逻辑和原版保持一致：如果输入是 FP16，先转 BF16 计算 init 值
            if input_dtype == torch.float16:
                x_init = x.to(torch.bfloat16)
            else:
                x_init = x
            
            did_init = self._init_scale(x_init)
            if did_init:
                return x

        # 3. 准备参数
        # 确保 min/max 是 tensor 且在正确的设备上
        min_val = self.neg_min_buf
        max_val = self.pos_max_buf
        
        # 4. 调用 Triton 算子
        # 算子内部会自动处理 (x + bias) / s -> round -> clamp -> * s
        # 并且通过 AutogradFunction 实现了 Backward 时的重计算 (Rematerialization)，极大节省显存
        s_forward = torch.abs(self.s)
        if self.use_smax_forward:
            s_forward = torch.minimum(s_forward, self.s_max.detach().abs().to(s_forward.device))
        output = TritonQuantFunc.apply(
            x, 
            s_forward, 
            self.bias_channel, 
            max_val, 
            min_val, 
            self.s_max,
            grad_scale # 传入全局定义的 grad_scale 函数
        )

        # 5. 可选：TensorBoard Debug (比较耗时，只在 profiling 开时跑)
        if self.debug and self.tfwriter is not None:
             with torch.no_grad():
                 # 为了画图，简单重算一下整数部分
                 # 注意：这里只做近似计算用于画图，不需要十分精确
                 Q = float(abs(self.pos_max))
                 s_val = self.s
                 bias_val = self.bias_channel
                 
                 # 简单模拟一下形状广播
                 if x.dim() == 4 and x.shape[-1] != self.channel_num:
                     # 4D 特殊情况近似
                     x_view = x.transpose(1, 2).reshape(-1, self.channel_num)
                     x_before = x_view + bias_val
                 else:
                     x_before = x + bias_val.view([1] * (x.dim()-1) + [-1])

                 q_int = (x_before / s_val).round().clamp(min_val, max_val)
                 
                 self.tfwriter.add_histogram(
                     tag="before_quan/" + self.name + "_data",
                     values=x_before.detach().cpu(),
                     global_step=self.global_step
                 )
                 self.tfwriter.add_histogram(
                     tag="after_quan/" + self.name + "_data",
                     values=q_int.detach().cpu(),
                     global_step=self.global_step
                 )
             self.debug = False
             self.tfwriter = None
             self.name = ""
             self.global_step = 0.0

        # 6. 可选：Cal Loss
        if self.cal_loss:
            self.l1_loss = (output.abs() / self.s.detach()).sum() * 1e-8

        # 确保输出 dtype 一致
        if output.dtype != input_dtype:
            return output.to(input_dtype)
        
        return output



class MyQuanRound(nn.Module):
    def __init__(self,level,sym = False, **kwargs):
        super(MyQuanRound,self).__init__()
        # self.level_init = level
        self.s_init = 0.0
        self.level = level
        self.sym = sym
        if level >= 512:
            print("level",level)
            self.pos_max = 'full'
        else:
            print("level",level)
            self.pos_max = torch.tensor(level)
            if sym:
                self.pos_max = torch.tensor(float(level//2 - 1))
                self.neg_min = torch.tensor(float(-level//2 + 1))
            else:
                self.pos_max = torch.tensor(float(level//2 - 1))
                self.neg_min = torch.tensor(float(0))

        self.s = nn.Parameter(torch.tensor(1.0)).to(torch.float32)
        self.batch_init = 20
        self.init_state = 0
        self.debug = False
        self.tfwriter = None
        self.global_step = 0.0
        self.name = "myquan"
        self.record = True

    def __repr__(self):
        return f"MyQuan(level={self.level}, sym={self.sym}, pos_max={self.pos_max}, neg_min={self.neg_min}, s={self.s.data})"

    def reset(self):
        self.history_max = torch.tensor(0.0)
        self.init_state = 0
        self.is_init = True

    def profiling(self,name,tfwriter,global_step):
        self.debug = True
        self.name = name
        self.tfwriter = tfwriter
        self.global_step = global_step

    def forward(self, x):
        input_detype = x.dtype
        if self.pos_max == 'full':
            return x
        if str(self.neg_min.device) == 'cpu':
            self.neg_min = self.neg_min.to(x.device)
        if str(self.pos_max.device) == 'cpu':
            self.pos_max = self.pos_max.to(x.device)
        min_val = self.neg_min
        max_val = self.pos_max

        # according to LSQ, the grad scale should be proportional to sqrt(1/(quantize_state*neuron_number))
        s_grad_scale = 1.0 / ((max_val.detach().abs().mean() * x.numel()) ** 0.5)

        if self.init_state == 0 and self.training:
            self.s.data = (torch.tensor(x.detach().abs().mean() * 2 / (self.pos_max ** 0.5)).cuda() if self.sym \
                            else torch.tensor(x.detach().abs().mean() * 4 / (self.pos_max ** 0.5)).cuda())
            self.init_state += 1
            print("myquanRound init")
            return x

        self.s.data = min(torch.tensor(1/self.pos_max,device=x.device), self.s.data)
        s_scale = grad_scale(self.s, s_grad_scale)
        output = torch.clamp(torch.round(x/s_scale), min=min_val, max=max_val)*s_scale

        if self.debug and self.tfwriter is not None:
            self.tfwriter.add_histogram(tag="before_quan/".format(s_scale.item())+self.name+'_data', values=(x).detach().cpu(), global_step=self.global_step)
            self.tfwriter.add_histogram(tag="after_quan/".format(s_scale.item())+self.name+'_data', values=((torch.clamp(floor_pass(x/s_scale + 0.5), min=min_val, max=max_val))).detach().cpu(), global_step=self.global_step)
            self.debug = False
            self.tfwriter = None
            self.name = ""
            self.global_step = 0.0

        output = output.to(input_detype)
        # print("MyQuan output.abs().mean()",output.abs().mean(),output.dtype)

        # x_abs = torch.abs(output)/self.s
        # self.l2_loss = l2_loss1 + (x_abs - (1/147)*x_abs*x_abs*x_abs).sum()
        # self.absvalue = (torch.abs(output)/self.s).sum()
        # output = floor_pass(x/s_scale)*s_scale
        # print(output.abs().mean(), self.s.data.item())
        return output


class QAttention_without_softmax(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            level = 2,
            is_softmax = True,
            use_dyht_softmax = True,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.level = level
        self.is_softmax = is_softmax
        self.qkv_bias = qkv_bias
        self.use_dyht_softmax = use_dyht_softmax

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.quan_q = MyQuan(self.level,sym=True)
        self.quan_k = MyQuan(self.level,sym=True)
        self.quan_v = MyQuan(self.level,sym=True)
        # self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        # self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.attn_quan = MyQuan(self.level,sym=False)
        self.attn_quan.s_max.data = torch.tensor(1.0/self.attn_quan.pos_max)
        # self.attn_quan.s.data = torch.tensor(0.125)
        # self.attn_quan.init_state = self.attn_quan.batch_init
        # self.attn_quan.s.requires_grad = False
        self.proj_drop = nn.Dropout(proj_drop)
        if self.is_softmax:
            self.attn_softmax_quan = MyQuan(self.level,sym=True)
        self.after_attn_quan = MyQuan(self.level,sym=True)
        if self.use_dyht_softmax:
            self.QDyHT_Softmax = QDyHT_Softmax(H=num_heads, level=self.level)
        # self.quan_proj = MyQuan(self.level,sym=True)
        self.init = False
                
    def forward(self, x):
        B, N, C = x.shape
        # print("x.abs().mean()",x.abs().mean())
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.quan_q(q)
        k = self.quan_k(k)
        v = self.quan_v(v)
        # print("q.abs().mean()",q.abs().mean())
        # print("k.abs().mean()",k.abs().mean())
        # print("v.abs().mean()",v.abs().mean())

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        attn = self.attn_drop(attn)
        # print("attn.abs().mean() before",attn.abs().mean())
        if self.use_dyht_softmax:
            attn = self.QDyHT_Softmax(attn)
            attn = self.attn_quan(attn)
        elif self.init == False and self.training:
            attn = torch.clamp(attn / N, max=0.99, min=-0.01)
            attn = self.attn_quan(attn)
        else:
            attn = self.attn_quan(attn / N)
        if self.init == False and self.training:
            self.init = True
            print("QAttention_without_softmax init")
        # print("attn.abs().mean()",attn.abs().mean())

        x = attn @ v
        x = self.after_attn_quan(x)
        x = x.transpose(1, 2).reshape(B, N, C)
        # print("x.abs().mean()",x.abs().mean())

        x = self.proj(x)
        x = self.proj_drop(x)
        # x = self.quan_proj(x)
        # print("x.abs().mean()",x.abs().mean())
        return x


class QAttention_without_softmax_qkvfusion(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            level = 2,
            is_softmax = True,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.level = level
        self.is_softmax = is_softmax
        self.qkv_bias = qkv_bias

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.quan_qkv = MyQuan(self.level,sym=True)
        # self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        # self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.attn_quan = MyQuanRound(self.level,sym=False)
        self.attn_quan.s.data = torch.tensor(0.125)
        self.attn_quan.init_state = self.attn_quan.batch_init
        self.attn_quan.s.requires_grad = False
        self.proj_drop = nn.Dropout(proj_drop)
        if self.is_softmax:
            self.attn_softmax_quan = MyQuan(self.level,sym=True)
        self.after_attn_quan = MyQuan(self.level,sym=True)
        self.quan_proj = MyQuan(self.level,sym=True)
        self.init = False
                
    def forward(self, x):
        B, N, C = x.shape
        # print("x.abs().mean()",x.abs().mean())
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        qkv = self.quan_qkv(qkv)
        q, k, v = qkv.unbind(0)
        # print("q.abs().mean()",q.abs().mean())
        # print("k.abs().mean()",k.abs().mean())
        # print("v.abs().mean()",v.abs().mean())

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        attn = self.attn_drop(attn)
        # print("attn.abs().mean() before",attn.abs().mean())
        if self.init == False and self.training:
            attn = torch.clamp(attn/N, max=0.99, min=-0.01)
            self.init = True
        else:
            attn = self.attn_quan(attn/N)
        # print("attn.abs().mean()",attn.abs().mean())

        x = attn @ v
        x = self.after_attn_quan(x)
        x = x.transpose(1, 2).reshape(B, N, C)
        # print("x.abs().mean()",x.abs().mean())

        x = self.proj(x)
        x = self.proj_drop(x)
        x = self.quan_proj(x)
        # print("x.abs().mean()",x.abs().mean())
        return x


class QAttention(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            level = 2,
            is_softmax = True,
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.level = level
        self.is_softmax = is_softmax
        self.qkv_bias = qkv_bias

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.quan_q = MyQuan(self.level,sym=True)
        self.quan_k = MyQuan(self.level,sym=True)
        self.quan_v = MyQuan(self.level,sym=True)
        # self.q_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        # self.k_norm = norm_layer(self.head_dim) if qk_norm else nn.Identity()
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.attn_quan = MyQuan(self.level,sym=False)
        self.proj_drop = nn.Dropout(proj_drop)
        if self.is_softmax:
            self.attn_softmax_quan = MyQuan(self.level,sym=True)
        self.after_attn_quan = MyQuan(self.level,sym=True)
        # self.quan_proj = MyQuan(self.level,sym=True)
        
    def forward(self, x):
        B, N, C = x.shape
        # print("x.abs().mean()",x.abs().mean())
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        # q, k = self.q_norm(q), self.k_norm(k)
        q = self.quan_q(q)
        k = self.quan_k(k)
        v = self.quan_v(v)
        # print("q.abs().mean()",q.abs().mean())
        # print("k.abs().mean()",k.abs().mean())
        # print("v.abs().mean()",v.abs().mean())
        # if self.training:
        #     print("q,k,v",q.abs().mean().item(),k.abs().mean().item(),v.abs().mean().item())
        q = q * self.scale
        attn = q @ k.transpose(-2, -1)
        # if self.training:
        #     print("attn",attn.abs().mean().item())
        if self.is_softmax:
            # attn = self.attn_quan(attn)
            attn = attn.softmax(dim=-1)
            attn = self.attn_softmax_quan(attn)
        else:
            attn = self.attn_quan(attn)/N
        
        attn = self.attn_drop(attn)
        x = attn @ v
        # if self.training:
        #     print("after_attn",x.abs().mean().item())
        x = self.after_attn_quan(x)
        # if self.training:
        #     print("after_attn_quan",x.abs().mean().item())

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        # if self.training:
        #     print("proj",x.abs().mean().item())
        x = self.proj_drop(x)
        # x = self.quan_proj(x)

        return x

class AttentionMulti(nn.Module):
    def __init__(self):
        super(AttentionMulti,self).__init__()

    def forward(self, x1_t,x2_t,x1_sum_t,x2_sum_t):
        _record_overfire_group_lasso_input(x1_t)
        _record_overfire_group_lasso_input(x2_t)
        x1_t, x2_t, x1_sum_t, x2_sum_t = _apply_attention_block_sparsity(
            x1_t, x2_t, x1_sum_t, x2_sum_t)
        return (x1_t + x1_sum_t) @ x2_t.transpose(-2, -1) + x1_t @ x2_sum_t.transpose(-2, -1)
    
class AttentionMulti1(nn.Module):
    def __init__(self):
        super(AttentionMulti1,self).__init__()

    def forward(self, x1_t,x2_t,x1_sum_t,x2_sum_t):
        _record_overfire_group_lasso_input(x1_t)
        _record_overfire_group_lasso_input(x2_t)
        x1_t, x2_t, x1_sum_t, x2_sum_t = _apply_attention_block_sparsity(
            x1_t, x2_t, x1_sum_t, x2_sum_t)
        return  (x1_t + x1_sum_t) @ x2_t + x1_t @ x2_sum_t

def multi(x1_t,x2_t,x1_sum_t,x2_sum_t):
    _record_overfire_group_lasso_input(x1_t)
    _record_overfire_group_lasso_input(x2_t)
    x1_t, x2_t, x1_sum_t, x2_sum_t = _apply_attention_block_sparsity(
        x1_t, x2_t, x1_sum_t, x2_sum_t)
    return (x1_t + x1_sum_t) @ x2_t.transpose(-2, -1) + x1_t @ x2_sum_t.transpose(-2, -1)

def multi1(x1_t,x2_t,x1_sum_t,x2_sum_t):
    _record_overfire_group_lasso_input(x1_t)
    _record_overfire_group_lasso_input(x2_t)
    x1_t, x2_t, x1_sum_t, x2_sum_t = _apply_attention_block_sparsity(
        x1_t, x2_t, x1_sum_t, x2_sum_t)
    return  (x1_t + x1_sum_t) @ x2_t + x1_t @ x2_sum_t


class SAttention(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            neuron_layer = ST_BIFNeuron_MS,
            level = 2,
            is_softmax = True,
            T = 32,
            token_count = None,
            step = 4,
            q_threshold = 1.0,
            k_threshold = 1.0,
            v_threshold = 1.0,
            
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = (self.head_dim ** -0.5)
        self.neuron_layer = neuron_layer
        self.level = level
        self.is_softmax = is_softmax
        self.token_count = token_count
        self.step = step
        attn_bias_channels = int(token_count) if token_count is not None else dim

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_IF = self.neuron_layer(q_threshold=q_threshold,level=self.level,sym=True, need_spike_tracer=True, T=T, C=dim, step=self.step, qkvIF=True)
        self.k_IF = self.neuron_layer(q_threshold=k_threshold,level=self.level,sym=True, need_spike_tracer=True, T=T, C=dim, step=self.step, qkvIF=True)
        self.v_IF = self.neuron_layer(q_threshold=v_threshold,level=self.level,sym=True, need_spike_tracer=True, T=T, C=dim, step=self.step, qkvIF=True)
        # self.spikeBN_q = spiking_BatchNorm2d(bn=torch.nn.BatchNorm1d(self.head_dim),level=self.level//2-1,input_allcate=False)
        # self.spikeBN_k = spiking_BatchNorm2d(bn=torch.nn.BatchNorm1d(self.head_dim),level=self.level//2-1,input_allcate=False)
        # self.spikeBN_v = spiking_BatchNorm2d(bn=torch.nn.BatchNorm1d(self.head_dim),level=self.level//2-1,input_allcate=False)
        self.attn_drop = nn.Dropout(attn_drop)
        # self.attn_ReLU = nn.ReLU()
        self.attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=False, need_spike_tracer=not is_softmax, T=T, C=attn_bias_channels, step=self.step, qkvIF=False)
        # self.attn_IF.prefire.data = torch.tensor(0.2)
        # self.spikeBN_attn = spiking_BatchNorm2d(bn=torch.nn.BatchNorm1d(197),level=self.level,input_allcate=False)
        # if self.is_softmax:
        self.attn_softmax_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, need_spike_tracer=is_softmax, T=T, C=attn_bias_channels, step=self.step, qkvIF=False)
        self.attn_softmax_IF.prefire.data = torch.tensor(0.2)
        # self.spikeBN_after_attn = spiking_BatchNorm2d(bn=torch.nn.BatchNorm1d(self.head_dim),level=self.level//2-1,input_allcate=False)
        self.after_attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T=T, C=dim, step=self.step, qkvIF=False)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.proj_drop = nn.Dropout(proj_drop)
        # self.spikeBN_proj = spiking_BatchNorm2d(bn=torch.nn.BatchNorm1d(dim),level=self.level//2-1,input_allcate=False)
        # self.proj_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        if self.is_softmax:
            self.Ssoftmax = spiking_softmax(self.level//2 - 1, T)
        self.T = T
        self.multi = AttentionMulti()
        self.multi1 = AttentionMulti1()
        _tag_attention_block_sparsity_roles(self)

        # self.Release_attn1 = Release_attn(self.level//2 - 1)
        # self.Release_attn2 = Release_attn(self.level//2 - 1)

        # saving mid feature
        self.t = 0
        self.first = False        
        self.name = ""

    def reset(self):
        # print("SAttention reset")
        self.q_IF.reset()
        self.k_IF.reset()
        self.v_IF.reset()
        self.attn_IF.reset()
        self.attn_softmax_IF.reset()
        self.after_attn_IF.reset()
        # self.proj_IF.reset()
        if self.is_softmax:
            self.Ssoftmax.reset()
        # self.qkv.reset()
        # self.proj.reset()
        self.t = 0
        self.accu_q_in = None
        self.accu_k_in = None
        self.accu_v_in = None
        self.accu_attn_in = None

    def forward(self, x):
        self.t = self.t + 1
        B, N, C = x.shape
        
        if self.first:
            self.accu_input.append(x[0].unsqueeze(0)+0)
            if self.t == self.T:
                save_input_for_bin_snn_4dim(torch.stack(self.accu_input), glo.get_value("output_bin_snn_dir"),self.name+"_qkv.in")
                del self.accu_input

        # print("x.abs().mean()",x.reshape(self.T,32,197,384).sum(dim=0).abs().mean())
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) # 3 B self.num_heads N self.head_dim

        q, k, v = qkv.unbind(0)
        q = self.q_IF(q)
        k = self.k_IF(k)
        v = self.v_IF(v)
        
        q = q * self.scale
        q_acc = self.q_IF.acc_q * self.scale * self.q_IF.q_threshold
        attn = self.multi(q,k,q_acc - q.detach(),self.k_IF.acc_q*self.k_IF.q_threshold - k.detach())

        if not self.is_softmax:
            attn = self.attn_IF(attn)
        
        if self.is_softmax:
            attn = self.Ssoftmax(attn)
            attn = self.attn_softmax_IF(attn)
            # B,H,N,_ = attn.shape
            # attn_print = attn.reshape(4,B//4,H,N,N)
            # for t in range(4):
            #     print(f"ST_BIFNeuron_MS attn_print[{t}].abs().mean()",attn_print[t].abs().mean(),attn_print.dtype)

        if not self.is_softmax:
            attn = attn/N

        attn = self.attn_drop(attn)

        if not self.is_softmax:
            x = self.multi1(attn,v,(self.attn_IF.acc_q*self.attn_IF.q_threshold - attn.detach()),(self.v_IF.acc_q*self.v_IF.q_threshold - v.detach()))
        else:
            x = self.multi1(attn,v,(self.attn_softmax_IF.acc_q*self.attn_softmax_IF.q_threshold - attn.detach()),(self.v_IF.acc_q*self.v_IF.q_threshold - v.detach()))
            # B,H,N,C1 = x.shape
            # x_print = x.reshape(4,B//4,H,N,C1)
            # for t in range(4):
            #     print(f"ST_BIFNeuron_MS x_print[{t}].abs().mean()",x_print[t].abs().mean(),x_print.dtype)

        x = self.after_attn_IF(x)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        # print("after proj",x.abs().mean())
        x = self.proj_drop(x)
        # x = self.spikeBN_proj(x)
        # print("after spikeBN_proj",x.abs().mean())
        # x = self.proj_IF(x)
        # print("after proj_IF",x.abs().mean())

        return x


class SAttention_SS(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            neuron_layer = ST_BIFNeuron_SS,
            level = 2,
            is_softmax = True,
            T = 32,
            token_count = None,
            step = 4,
            q_threshold = 1.0,
            k_threshold = 1.0,
            v_threshold = 1.0,
            
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = (self.head_dim ** -0.5)
        self.neuron_layer = neuron_layer
        self.level = level
        self.is_softmax = is_softmax
        self.token_count = token_count
        self.step = step
        attn_bias_channels = int(token_count) if token_count is not None else dim
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_IF = self.neuron_layer(q_threshold=q_threshold,level=self.level,sym=True, need_spike_tracer=True, T=T, C=dim, step=self.step, qkvIF=True)
        self.k_IF = self.neuron_layer(q_threshold=k_threshold,level=self.level,sym=True, need_spike_tracer=True, T=T, C=dim, step=self.step, qkvIF=True)
        self.v_IF = self.neuron_layer(q_threshold=v_threshold,level=self.level,sym=True, need_spike_tracer=True, T=T, C=dim, step=self.step, qkvIF=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=False, need_spike_tracer=not is_softmax, T=T, C=attn_bias_channels, step=self.step, qkvIF=False)
        self.attn_softmax_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, need_spike_tracer=is_softmax, T=T, C=attn_bias_channels, step=self.step, qkvIF=False)
        self.attn_softmax_IF.prefire.data = torch.tensor(0.2)
        self.after_attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T=T, C=dim, step=self.step, qkvIF=False)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.proj_drop = nn.Dropout(proj_drop)
        if self.is_softmax:
            self.Ssoftmax = spiking_softmax_SS(self.level//2 - 1, T)
        self.T = T
        self.multi = AttentionMulti()
        self.multi1 = AttentionMulti1()
        _tag_attention_block_sparsity_roles(self)
        # saving mid feature
        self.t = 0
        self.first = False        
        self.name = ""

    def reset(self):
        self.q_IF.reset()
        self.k_IF.reset()
        self.v_IF.reset()
        self.attn_IF.reset()
        self.attn_softmax_IF.reset()
        self.after_attn_IF.reset()
        if self.is_softmax:
            self.Ssoftmax.reset()
        if hasattr(self.qkv, "reset"):
            self.qkv.reset()
        if hasattr(self.proj, "reset"):
            self.proj.reset()
        self.t = 0

    def forward(self, x):
        self.t = self.t + 1
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) # 3 B self.num_heads N self.head_dim

        q, k, v = qkv.unbind(0)
        q = self.q_IF(q)
        k = self.k_IF(k)
        v = self.v_IF(v)
        
        q = q * self.scale
        q_acc = self.q_IF.acc_q * self.scale * self.q_IF.q_threshold
        attn = self.multi(q,k,q_acc - q.detach(),self.k_IF.acc_q*self.k_IF.q_threshold - k.detach())

        if not self.is_softmax:
            attn = self.attn_IF(attn)

        if self.is_softmax:
            attn = self.Ssoftmax(attn)
            attn = self.attn_softmax_IF(attn)

        if not self.is_softmax:
            attn = attn / N

        attn = self.attn_drop(attn)

        if not self.is_softmax:
            x = self.multi1(attn,v,(self.attn_IF.acc_q*self.attn_IF.q_threshold - attn.detach()),(self.v_IF.acc_q*self.v_IF.q_threshold - v.detach()))
        else:
            x = self.multi1(attn,v,(self.attn_softmax_IF.acc_q*self.attn_softmax_IF.q_threshold - attn.detach()),(self.v_IF.acc_q*self.v_IF.q_threshold - v.detach()))

        x = self.after_attn_IF(x)

        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)

        x = self.proj_drop(x)


        return x

class SAttention_without_softmax(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            neuron_layer = ST_BIFNeuron_MS,
            level = 2,
            is_softmax = True,
            T = 32,
            token_count = None,
            step = 4,
            q_threshold = 1.0,
            k_threshold = 1.0,
            v_threshold = 1.0,
            attn_threshold = 1.0,
            use_dyht_softmax = True,
            
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = (self.head_dim ** -0.5)
        self.neuron_layer = neuron_layer
        self.level = level
        self.is_softmax = is_softmax
        self.token_count = token_count
        self.use_dyht_softmax = use_dyht_softmax
        attn_bias_channels = int(token_count) if token_count is not None else dim

        self.step = step
        self.T = T
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_IF = self.neuron_layer(q_threshold=q_threshold,level=self.level,sym=False, need_spike_tracer=True, T = self.T, C=dim, step=self.step, qkvIF=True)
        self.k_IF = self.neuron_layer(q_threshold=k_threshold,level=self.level,sym=False, need_spike_tracer=True, T = self.T, C=dim, step=self.step, qkvIF=True)
        self.v_IF = self.neuron_layer(q_threshold=v_threshold,level=self.level,sym=True, need_spike_tracer=True, T = self.T, C=dim, step=self.step, qkvIF=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_IF = self.neuron_layer(q_threshold=attn_threshold,level=self.level,sym=False, need_spike_tracer=not is_softmax, T = self.T, C=attn_bias_channels, step=self.step, qkvIF=True)
        # self.attn_IF.prefire.data = torch.tensor(0.2)
        if self.use_dyht_softmax:
            self.DyHT_Softmax = SDyHT_Softmax_MS(
                H=num_heads, level=self.level, T=self.T, step=self.step, neuron_layer=self.neuron_layer)
        self.after_attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T = self.T, C=dim, step=self.step, qkvIF=False)
        self.feature_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T = self.T, C=dim, step=self.step, qkvIF=False)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.proj_drop = nn.Dropout(proj_drop)
        # self.proj_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T = self.T, C=197)
        self.multi = AttentionMulti()
        self.multi1 = AttentionMulti1()
        _tag_attention_block_sparsity_roles(self)

        # saving mid feature
        self.t = 0
        self.first = False        
        self.accu_input = []
        self.accu_qkv = []
        self.accu_q = []
        self.accu_k = []
        self.accu_v = []
        self.accu_q_scale = []
        self.accu_q_scale_acc = []
        self.accu_k_acc = []
        self.accu_v_acc = []
        self.accu_qk = []
        self.accu_qk_softmax = []
        self.accu_qk_acc = []
        self.accu_attn = []
        self.accu_proj_input = []
        self.accu_proj = []
        self.accu = []
        self.accu1 = []
        self.accu_q_in = None
        self.accu_k_in = None
        self.accu_v_in = None
        self.accu_attn_in = None
        self.name = ""

    def reset(self):
        self.q_IF.reset()
        self.k_IF.reset()
        self.v_IF.reset()
        if self.use_dyht_softmax:
            self.DyHT_Softmax.reset()
        self.attn_IF.reset()
        self.after_attn_IF.reset()
        self.t = 0
        self.accu_q_in = None
        self.accu_k_in = None
        self.accu_v_in = None
        self.accu_attn_in = None

    def forward(self, x):
        self.t = self.t + 1
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) # 3 B self.num_heads N self.head_dim
        # print("x.abs().mean()",x.reshape(self.T,8,197,768).sum(dim=0).abs().mean())
        # print("x.abs().mean()",x.abs().mean())

        q, k, v = qkv.unbind(0)
        q = self.q_IF(q)
        k = self.k_IF(k)
        v = self.v_IF(v)
        # print("q.abs().mean()",q.reshape(self.T,8,12,197,64).sum(dim=0).abs().mean())
        # print("k.abs().mean()",k.reshape(self.T,8,12,197,64).sum(dim=0).abs().mean())
        # print("v.abs().mean()",v.reshape(self.T,8,12,197,64).sum(dim=0).abs().mean())
        # print("q.abs().mean()",q.abs().mean())
        # print("k.abs().mean()",k.abs().mean())
        # print("v.abs().mean()",v.abs().mean())
                        
        q = q * self.scale
        q_acc = self.q_IF.acc_q * self.scale * self.q_IF.q_threshold

        attn = self.multi(q,k,q_acc - q,self.k_IF.acc_q*self.k_IF.q_threshold - k)

        # ori_attn_shape = attn.shape
        # attn = attn.reshape(torch.Size([self.T, attn.shape[0] // self.T]) + attn.shape[1:])
        # attn_out = attn.clone()
        # for t in range(0, self.T):
        #     if t == 0:
        #         scale = self.step / (t+1)
        #         attn_out[t] = scale * attn[t] 
        #     else:
        #         scale1 = self.step / t
        #         scale2 = self.step / (t + 1)
        #         attn_out[t] = scale2 * attn[t] - scale1 * attn[t - 1] + attn[t - 1]
        # attn = attn_out.reshape(ori_attn_shape).type(attn.dtype)        

        if not self.use_dyht_softmax:
            attn = attn / N
        attn = self.attn_drop(attn)
        # print("attn.abs().mean() before",attn.reshape(self.T,8,12,197,197).sum(dim=0).abs().mean())
        # print("attn.abs().mean() before",attn.abs().mean())
        if self.use_dyht_softmax:
            attn = self.DyHT_Softmax(attn)
        attn = self.attn_IF(attn)
        # print("attn.abs().mean()",attn.reshape(self.T,8,12,197,197).sum(dim=0).abs().mean())
        # print("attn.abs().mean()",attn.abs().mean())


        x = self.multi1(attn,v,(self.attn_IF.acc_q*self.attn_IF.q_threshold - attn),(self.v_IF.acc_q*self.v_IF.q_threshold - v))

        # ori_x_shape = x.shape
        # x = x.reshape(torch.Size([self.T, x.shape[0] // self.T]) + x.shape[1:])
        # x_out = x.clone()
        # for t in range(0, self.T):
        #     if t == 0:
        #         scale = self.step / (t + 1)
        #         x_out[t] = scale * x[t] 
        #     else:
        #         scale1 = self.step / t
        #         scale2 = self.step / (t + 1)
        #         x_out[t] = scale2 * x[t] - scale1 * x[t - 1] + x[t - 1]
        # x = x_out.reshape(ori_x_shape).type(x.dtype)


        x = self.after_attn_IF(x)
        x = x.transpose(1, 2).reshape(B, N, C)
        # print("x.abs().mean()",x.reshape(self.T,8,197,768).sum(dim=0).abs().mean())
        # print("x.abs().mean()",x.abs().mean())

        x = self.proj(x)
        x = self.proj_drop(x)
        # x = self.proj_IF(x)
        # print("x.abs().mean()",x.reshape(self.T,8,197,768).sum(dim=0).abs().mean())
        # print("x.abs().mean()",x.abs().mean())

        return x


class SAttention_without_softmax_SS(nn.Module):

    def __init__(
            self,
            dim,
            num_heads=8,
            qkv_bias=False,
            qk_norm=False,
            attn_drop=0.,
            proj_drop=0.,
            norm_layer=nn.LayerNorm,
            neuron_layer = ST_BIFNeuron_SS,
            level = 2,
            is_softmax = True,
            T = 32,
            token_count = None,
            step = 4,
            q_threshold = 1.0,
            k_threshold = 1.0,
            v_threshold = 1.0,
            attn_threshold = 1.0,
            use_dyht_softmax = True,
            
    ):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = (self.head_dim ** -0.5)
        self.neuron_layer = neuron_layer
        self.level = level
        self.is_softmax = is_softmax
        self.token_count = token_count
        self.use_dyht_softmax = use_dyht_softmax
        attn_bias_channels = int(token_count) if token_count is not None else dim

        self.step = step
        self.T = T
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_IF = self.neuron_layer(q_threshold=q_threshold,level=self.level,sym=False, need_spike_tracer=True, T = self.T, C=dim, step=self.step, qkvIF=True)
        self.k_IF = self.neuron_layer(q_threshold=k_threshold,level=self.level,sym=False, need_spike_tracer=True, T = self.T, C=dim, step=self.step, qkvIF=True)
        self.v_IF = self.neuron_layer(q_threshold=v_threshold,level=self.level,sym=True, need_spike_tracer=True, T = self.T, C=dim, step=self.step, qkvIF=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_IF = self.neuron_layer(q_threshold=attn_threshold,level=self.level,sym=False, need_spike_tracer=not is_softmax, T = self.T, C=attn_bias_channels, step=self.step, qkvIF=True)
        if self.use_dyht_softmax:
            self.DyHT_Softmax = SDyHT_Softmax_SS(
                H=num_heads, level=self.level, T=self.T, step=self.step, neuron_layer=self.neuron_layer)
        self.after_attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T = self.T, C=dim, step=self.step, qkvIF=False)
        self.feature_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, T = self.T, C=dim, step=self.step, qkvIF=False)
        self.proj = nn.Linear(dim, dim,bias=True)
        self.proj_drop = nn.Dropout(proj_drop)
        # self.proj_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        self.multi = AttentionMulti()
        self.multi1 = AttentionMulti1()
        _tag_attention_block_sparsity_roles(self)

        # saving mid feature
        self.t = 0
        self.first = False
        self.accu_q_in = None
        self.accu_k_in = None
        self.accu_v_in = None
        self.accu_attn_in = None
        self.name = ""

    def reset(self):
        self.q_IF.reset()
        self.k_IF.reset()
        self.v_IF.reset()
        if self.use_dyht_softmax:
            self.DyHT_Softmax.reset()
        self.attn_IF.reset()
        self.after_attn_IF.reset()
        if hasattr(self.qkv, "reset"):
            self.qkv.reset()
        if hasattr(self.proj, "reset"):
            self.proj.reset()
        self.t = 0
        self.accu_q_in = None
        self.accu_k_in = None
        self.accu_v_in = None
        self.accu_attn_in = None

    def forward(self, x):
        self.t = self.t + 1
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4) # 3 B self.num_heads N self.head_dim
        # print("x.abs().mean()",x.reshape(self.T,8,197,768).sum(dim=0).abs().mean())

        q, k, v = qkv.unbind(0)
        q = self.q_IF(q)
        k = self.k_IF(k)
        v = self.v_IF(v)
        # print("q.abs().mean()",q.reshape(self.T,8,12,197,64).sum(dim=0).abs().mean())
        # print("k.abs().mean()",k.reshape(self.T,8,12,197,64).sum(dim=0).abs().mean())
        # print("v.abs().mean()",v.reshape(self.T,8,12,197,64).sum(dim=0).abs().mean())
                        
        q = q * self.scale
        q_acc = self.q_IF.acc_q * self.scale * self.q_IF.q_threshold

        attn = self.multi(q,k,q_acc - q,self.k_IF.acc_q*self.k_IF.q_threshold - k)
        if not self.use_dyht_softmax:
            attn = attn / N
        attn = self.attn_drop(attn)
        # print("attn.abs().mean() before",attn.reshape(self.T,8,12,197,197).sum(dim=0).abs().mean())
        if self.use_dyht_softmax:
            attn = self.DyHT_Softmax(attn)
        attn = self.attn_IF(attn)
        # print("attn.abs().mean()",attn.reshape(self.T,8,12,197,197).sum(dim=0).abs().mean())


        x = self.multi1(attn,v,(self.attn_IF.acc_q*self.attn_IF.q_threshold - attn),(self.v_IF.acc_q*self.v_IF.q_threshold - v))

        x = self.after_attn_IF(x)
        x = x.transpose(1, 2).reshape(B, N, C)
        # print("x.abs().mean()",x.reshape(self.T,8,197,768).sum(dim=0).abs().mean())

        x = self.proj(x)
        x = self.proj_drop(x)
        # x = self.proj_IF(x)
        # print("x.abs().mean()",x.reshape(self.T,8,197,768).sum(dim=0).abs().mean())

        return x


class DyT(nn.Module):
    def __init__(self, C, init_alpha=0.5):
        super(DyT, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(torch.ones(1) * init_alpha))
        self.gamma = nn.Parameter(torch.tensor(torch.ones(C)))
        self.beta = nn.Parameter(torch.tensor(torch.zeros(C)))

    def forward(self,x):
        x = torch.tanh(self.alpha*x)
        return self.gamma * x + self.beta

class DyHT_ReLU(nn.Module):
    def __init__(self, C, init_alpha=0.25):
        super(DyHT_ReLU, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(torch.ones(C) * init_alpha))
        self.gamma = nn.Parameter(torch.tensor(torch.ones(1)))
        self.beta = nn.Parameter(torch.tensor(torch.zeros(C)))

    def forward(self,x):
        # B = x.shape[0]
        # print("QANN INPUT DyHT.abs().mean()",x.abs().mean())
        x = (torch.nn.functional.hardtanh(self.alpha*x + self.beta, min_val=0.0, max_val=1.0))
        # print("QANN DyHT.abs().mean()",x.abs().mean())
        # print("self.gamma min",self.gamma.min(),"self.gamma max",self.gamma.max())
        
        return x * self.gamma

class STEClip(torch.autograd.Function):
    """
    自定义的 Clip 函数：
    Forward: 严格执行 clamp(min, max)
    Backward: 在范围外使用 leaky_slope (默认0.1) 代替 0，实现 Straight-Through / Leaky 梯度
    """
    @staticmethod
    def forward(ctx, input, min_val=-1.0, max_val=1.0, leaky_slope=0.1):
        # 1. 保存输入用于反向传播判断范围
        ctx.save_for_backward(input)
        ctx.min_val = min_val
        ctx.max_val = max_val
        ctx.leaky_slope = leaky_slope
        
        # 2. 前向传播：标准的硬截断
        return input.clamp(min_val, max_val)

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        min_val = ctx.min_val
        max_val = ctx.max_val
        leaky_slope = ctx.leaky_slope
        
        # 3. 反向传播：构建代理梯度
        grad_input = grad_output.clone()
        
        # 找到超出范围的索引 ( < min 或 > max )
        mask_out_of_range = (input < min_val) | (input > max_val)
        
        # 对超出范围的部分，给予一个微小的梯度 (leaky_slope)，而不是默认的 0
        # 如果 leaky_slope=0，则退化回普通的 hardtanh
        # 如果 leaky_slope=1，则是完全的 Straight-Through (此时就像只有线性层一样)
        grad_input[mask_out_of_range] *= leaky_slope
        
        # 返回对应 forward 参数的梯度 (input, min_val, max_val, leaky_slope)
        # 后三个参数不需要梯度，返回 None
        return grad_input, None, None, None


def _dyht_softmax_core_eager(x, alpha, gamma, lammba, kernel_size: int = 3):
    # 将一维参数 view 成 (1, H, 1, 1) 的形状，利用广播机制直接与 (B, H, N, N) 对齐
    lammba_view = lammba.view(1, -1, 1, 1)
    alpha_view = alpha.view(1, -1, 1, 1)
    
    # 计算局部均值
    B, H, N_q, N_k = x.shape
    x_low = F.avg_pool1d(F.relu(x.view(B*H, N_q, N_k)), kernel_size=kernel_size, padding=1, stride=1).view(B, H, N_q, N_k) * lammba_view

    # 核心高通滤波与激活计算 (全程保持显存连续)
    out = x - x_low
    out = torch.clip(out * alpha_view, 0.0, 1.0) * gamma
    
    return out


class DyHTSoftmaxFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, gamma, lammba, kernel_size: int = 3):
        with torch.enable_grad():
            x_ref = x.detach().requires_grad_(True)
            alpha_ref = alpha.detach().requires_grad_(True)
            gamma_ref = gamma.detach().requires_grad_(True)
            lammba_ref = lammba.detach().requires_grad_(True)
            out = _dyht_softmax_core_eager(x_ref, alpha_ref, gamma_ref, lammba_ref, kernel_size)

        ctx.save_for_backward(x_ref, alpha_ref, gamma_ref, lammba_ref, out)
        ctx.kernel_size = kernel_size
        return out.detach()

    @staticmethod
    def backward(ctx, grad_output):
        x_ref, alpha_ref, gamma_ref, lammba_ref, out = ctx.saved_tensors
        grads = torch.autograd.grad(
            outputs=out,
            inputs=(x_ref, alpha_ref, gamma_ref, lammba_ref),
            grad_outputs=grad_output,
            retain_graph=False,
            create_graph=False,
            allow_unused=False,
        )
        return grads[0], grads[1], grads[2], grads[3], None


def _dyht_softmax_core_reference(x, alpha, gamma, lammba, kernel_size: int = 3):
    return DyHTSoftmaxFunction.apply(x, alpha, gamma, lammba, kernel_size)


@triton.jit
def _dyht_softmax_forward_kernel(
    x_ptr,
    out_ptr,
    alpha_ptr,
    gamma_ptr,
    lambda_ptr,
    B,
    H,
    NQ,
    NK,
    stride_x_b,
    stride_x_h,
    stride_x_q,
    stride_x_k,
    stride_out_b,
    stride_out_h,
    stride_out_q,
    stride_out_k,
    num_k_tiles,
    BLOCK_K: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    b = pid0
    h = pid1
    q = pid2 // num_k_tiles
    tile_k = pid2 % num_k_tiles

    offs_k = tile_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < NK

    x_row_ptrs = x_ptr + b * stride_x_b + h * stride_x_h + q * stride_x_q + offs_k * stride_x_k
    x_row = tl.load(x_row_ptrs, mask=mask_k, other=0.0)
    zero = x_row * 0
    one = zero + 1
    relu_row = tl.maximum(x_row, zero)

    left_valid = offs_k > 0
    right_valid = offs_k + 1 < NK
    left = tl.load(x_row_ptrs - stride_x_k, mask=mask_k & left_valid, other=0.0)
    center = relu_row
    right = tl.load(x_row_ptrs + stride_x_k, mask=mask_k & right_valid, other=0.0)
    left = tl.maximum(left, zero)
    right = tl.maximum(right, zero)

    three = one + one + one
    x_low = (left + center + right) / three

    alpha = tl.load(alpha_ptr + h).to(x_row.dtype)
    gamma = tl.load(gamma_ptr).to(x_row.dtype)
    lammba = tl.load(lambda_ptr).to(x_row.dtype)
    out = tl.minimum(tl.maximum((x_row - lammba * x_low) * alpha, zero), one) * gamma

    out_row_ptrs = out_ptr + b * stride_out_b + h * stride_out_h + q * stride_out_q + offs_k * stride_out_k
    tl.store(out_row_ptrs, out, mask=mask_k)


@triton.jit
def _dyht_softmax_backward_kernel(
    x_ptr,
    grad_out_ptr,
    dx_ptr,
    alpha_ptr,
    gamma_ptr,
    lambda_ptr,
    grad_alpha_part_ptr,
    grad_gamma_part_ptr,
    grad_lambda_part_ptr,
    B,
    H,
    NQ,
    NK,
    stride_x_b,
    stride_x_h,
    stride_x_q,
    stride_x_k,
    stride_go_b,
    stride_go_h,
    stride_go_q,
    stride_go_k,
    stride_dx_b,
    stride_dx_h,
    stride_dx_q,
    stride_dx_k,
    stride_ga_b,
    stride_ga_h,
    stride_ga_q,
    stride_ga_t,
    num_k_tiles,
    BLOCK_K: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid1 = tl.program_id(1)
    pid2 = tl.program_id(2)

    b = pid0
    h = pid1
    q = pid2 // num_k_tiles
    tile_k = pid2 % num_k_tiles

    offs_k = tile_k * BLOCK_K + tl.arange(0, BLOCK_K)
    mask_k = offs_k < NK

    x_ptrs = x_ptr + b * stride_x_b + h * stride_x_h + q * stride_x_q + offs_k * stride_x_k
    x = tl.load(x_ptrs, mask=mask_k, other=0.0)
    zero = x * 0
    one = zero + 1

    alpha = tl.load(alpha_ptr + h).to(x.dtype)
    gamma = tl.load(gamma_ptr).to(x.dtype)
    lammba = tl.load(lambda_ptr).to(x.dtype)

    left_valid = offs_k > 0
    right_valid = offs_k + 1 < NK
    x_left = tl.load(x_ptrs - stride_x_k, mask=mask_k & left_valid, other=0.0)
    x_right = tl.load(x_ptrs + stride_x_k, mask=mask_k & right_valid, other=0.0)

    relu_x = tl.maximum(x, zero)
    relu_left = tl.maximum(x_left, zero)
    relu_right = tl.maximum(x_right, zero)
    three = one + one + one
    pool = (relu_left + relu_x + relu_right) / three

    base = x - lammba * pool
    u = base * alpha
    clipped = tl.minimum(tl.maximum(u, zero), one)
    clip_mask = (u >= zero) & (u <= one) & mask_k

    grad_out_ptrs = grad_out_ptr + b * stride_go_b + h * stride_go_h + q * stride_go_q + offs_k * stride_go_k
    grad_out = tl.load(grad_out_ptrs, mask=mask_k, other=0.0)
    du = grad_out * gamma * clip_mask

    prev_offs = offs_k - 1
    prev_mask = prev_offs >= 0
    prev_ptrs = x_ptr + b * stride_x_b + h * stride_x_h + q * stride_x_q + prev_offs * stride_x_k
    x_prev = tl.load(prev_ptrs, mask=prev_mask, other=0.0)
    x_prev_left = tl.load(prev_ptrs - stride_x_k, mask=prev_mask & (prev_offs > 0), other=0.0)
    x_prev_right = tl.load(prev_ptrs + stride_x_k, mask=prev_mask & (prev_offs + 1 < NK), other=0.0)
    pool_prev = (
        tl.maximum(x_prev_left, zero)
        + tl.maximum(x_prev, zero)
        + tl.maximum(x_prev_right, zero)
    ) / three
    u_prev = (x_prev - lammba * pool_prev) * alpha
    clip_prev = (u_prev >= zero) & (u_prev <= one) & prev_mask
    grad_out_prev = tl.load(grad_out_ptr + b * stride_go_b + h * stride_go_h + q * stride_go_q + prev_offs * stride_go_k, mask=prev_mask, other=0.0)
    du_prev = grad_out_prev * gamma * clip_prev

    next_offs = offs_k + 1
    next_mask = next_offs < NK
    next_ptrs = x_ptr + b * stride_x_b + h * stride_x_h + q * stride_x_q + next_offs * stride_x_k
    x_next = tl.load(next_ptrs, mask=next_mask, other=0.0)
    x_next_left = tl.load(next_ptrs - stride_x_k, mask=next_mask & (next_offs > 0), other=0.0)
    x_next_right = tl.load(next_ptrs + stride_x_k, mask=next_mask & (next_offs + 1 < NK), other=0.0)
    pool_next = (
        tl.maximum(x_next_left, zero)
        + tl.maximum(x_next, zero)
        + tl.maximum(x_next_right, zero)
    ) / three
    u_next = (x_next - lammba * pool_next) * alpha
    clip_next = (u_next >= zero) & (u_next <= one) & next_mask
    grad_out_next = tl.load(grad_out_ptr + b * stride_go_b + h * stride_go_h + q * stride_go_q + next_offs * stride_go_k, mask=next_mask, other=0.0)
    du_next = grad_out_next * gamma * clip_next

    relu_grad = (x > zero).to(x.dtype)
    dx = alpha * (du - lammba * relu_grad * (du_prev + du + du_next) / three)
    dx_ptrs = dx_ptr + b * stride_dx_b + h * stride_dx_h + q * stride_dx_q + offs_k * stride_dx_k
    tl.store(dx_ptrs, dx, mask=mask_k)

    grad_alpha = tl.sum(tl.where(mask_k, (du * base).to(tl.float32), 0.0), axis=0)
    grad_gamma = tl.sum(tl.where(mask_k, (grad_out * clipped).to(tl.float32), 0.0), axis=0)
    grad_lambda = tl.sum(tl.where(mask_k, (du * (-alpha * pool)).to(tl.float32), 0.0), axis=0)

    grad_part_offset = b * stride_ga_b + h * stride_ga_h + q * stride_ga_q + tile_k * stride_ga_t
    tl.store(grad_alpha_part_ptr + grad_part_offset, grad_alpha)
    tl.store(grad_gamma_part_ptr + grad_part_offset, grad_gamma)
    tl.store(grad_lambda_part_ptr + grad_part_offset, grad_lambda)


class DyHTSoftmaxTritonFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha, gamma, lammba, kernel_size: int = 3):
        if kernel_size != 3:
            raise NotImplementedError("DyHTSoftmax Triton path currently supports kernel_size=3 only")
        if not x.is_cuda:
            raise ValueError("DyHTSoftmax Triton path requires CUDA input")

        x_contig = x.contiguous()
        B, H, NQ, NK = x_contig.shape
        block_k = 256
        num_k_tiles = triton.cdiv(NK, block_k)
        out = _dyht_softmax_forward_triton_impl(x_contig, alpha, gamma, lammba, kernel_size)
        ctx.save_for_backward(x_contig, alpha, gamma, lammba)
        ctx.kernel_size = kernel_size
        ctx.block_k = block_k
        ctx.num_k_tiles = num_k_tiles
        return out

    @staticmethod
    def backward(ctx, grad_output):
        x, alpha, gamma, lammba = ctx.saved_tensors
        dx, grad_alpha, grad_gamma, grad_lammba = _dyht_softmax_backward_triton_impl(
            x, grad_output, alpha, gamma, lammba, ctx.kernel_size
        )
        return dx, grad_alpha, grad_gamma, grad_lammba, None


def _dyht_softmax_core_triton(x, alpha, gamma, lammba, kernel_size: int = 3):
    return DyHTSoftmaxTritonFunction.apply(x, alpha, gamma, lammba, kernel_size)


def _dyht_softmax_forward_triton_impl(x, alpha, gamma, lammba, kernel_size: int = 3):
    if kernel_size != 3:
        raise NotImplementedError("DyHTSoftmax Triton path currently supports kernel_size=3 only")
    if not x.is_cuda:
        raise ValueError("DyHTSoftmax Triton path requires CUDA input")

    x_contig = x.contiguous()
    out = torch.empty_like(x_contig)

    B, H, NQ, NK = x_contig.shape
    block_k = 256
    num_k_tiles = triton.cdiv(NK, block_k)
    grid = (B, H, NQ * num_k_tiles)

    _dyht_softmax_forward_kernel[grid](
        x_contig,
        out,
        alpha,
        gamma,
        lammba,
        B,
        H,
        NQ,
        NK,
        x_contig.stride(0),
        x_contig.stride(1),
        x_contig.stride(2),
        x_contig.stride(3),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        out.stride(3),
        num_k_tiles,
        BLOCK_K=block_k,
    )
    return out


def _dyht_softmax_backward_triton_impl(x, grad_output, alpha, gamma, lammba, kernel_size: int = 3):
    if kernel_size != 3:
        raise NotImplementedError("DyHTSoftmax Triton path currently supports kernel_size=3 only")
    if not x.is_cuda:
        raise ValueError("DyHTSoftmax Triton path requires CUDA input")

    x = x.contiguous()
    grad_output = grad_output.contiguous()
    dx = torch.empty_like(x)

    B, H, NQ, NK = x.shape
    block_k = 256
    num_k_tiles = triton.cdiv(NK, block_k)
    grad_alpha_part = torch.empty((B, H, NQ, num_k_tiles), device=x.device, dtype=torch.float32)
    grad_gamma_part = torch.empty_like(grad_alpha_part)
    grad_lambda_part = torch.empty_like(grad_alpha_part)

    grid = (B, H, NQ * num_k_tiles)
    _dyht_softmax_backward_kernel[grid](
        x,
        grad_output,
        dx,
        alpha,
        gamma,
        lammba,
        grad_alpha_part,
        grad_gamma_part,
        grad_lambda_part,
        B,
        H,
        NQ,
        NK,
        x.stride(0),
        x.stride(1),
        x.stride(2),
        x.stride(3),
        grad_output.stride(0),
        grad_output.stride(1),
        grad_output.stride(2),
        grad_output.stride(3),
        dx.stride(0),
        dx.stride(1),
        dx.stride(2),
        dx.stride(3),
        grad_alpha_part.stride(0),
        grad_alpha_part.stride(1),
        grad_alpha_part.stride(2),
        grad_alpha_part.stride(3),
        num_k_tiles,
        BLOCK_K=block_k,
    )
    grad_alpha = grad_alpha_part.sum(dim=(0, 2, 3)).to(alpha.dtype)
    grad_gamma = grad_gamma_part.sum().reshape_as(gamma).to(gamma.dtype)
    grad_lammba = grad_lambda_part.sum().reshape_as(lammba).to(lammba.dtype)
    return dx, grad_alpha, grad_gamma, grad_lammba


def _dyht_softmax_forward_reduced_precision(x, alpha, gamma, lammba, kernel_size: int = 3):
    if kernel_size != 3:
        raise NotImplementedError("DyHTSoftmax reduced-precision path currently supports kernel_size=3 only")

    B, H, NQ, NK = x.shape
    relu_x = x.clamp_min(0)
    pooled = F.avg_pool2d(
        relu_x.view(B * H, 1, NQ, NK),
        kernel_size=(1, kernel_size),
        stride=(1, 1),
        padding=(0, kernel_size // 2),
    ).view(B, H, NQ, NK)

    alpha_view = alpha.view(1, -1, 1, 1)
    gamma_view = gamma.view(1, -1, 1, 1)
    lammba_view = lammba.view(1, -1, 1, 1)

    base = x - pooled * lammba_view
    out = torch.clamp(base * alpha_view, 0.0, 1.0) * gamma_view
    return out


def _dyht_softmax_backward_reduced_precision(x, grad_output, alpha, gamma, lammba, kernel_size: int = 3):
    if kernel_size != 3:
        raise NotImplementedError("DyHTSoftmax reduced-precision path currently supports kernel_size=3 only")

    B, H, NQ, NK = x.shape
    relu_x = x.clamp_min(0)
    pooled = F.avg_pool2d(
        relu_x.view(B * H, 1, NQ, NK),
        kernel_size=(1, kernel_size),
        stride=(1, 1),
        padding=(0, kernel_size // 2),
    ).view(B, H, NQ, NK)

    alpha_view = alpha.view(1, -1, 1, 1)
    gamma_view = gamma.view(1, -1, 1, 1)
    lammba_view = lammba.view(1, -1, 1, 1)

    base = x - pooled * lammba_view
    u = base * alpha_view
    clipped = torch.clamp(u, 0.0, 1.0)
    clip_mask = ((u >= 0.0) & (u <= 1.0)).to(grad_output.dtype)

    grad_u = grad_output * gamma_view * clip_mask
    grad_base = grad_u * alpha_view

    grad_alpha = (grad_u * base).sum(dim=(0, 2, 3)).to(alpha.dtype)
    grad_gamma = (grad_output * clipped).sum().reshape_as(gamma).to(gamma.dtype)
    grad_lammba = (grad_base * (-pooled.float())).sum().reshape_as(lammba).to(lammba.dtype)

    grad_pool = (-grad_base * lammba_view).to(x.dtype)
    grad_relu = torch.ops.aten.avg_pool2d_backward(
        grad_pool.view(B * H, 1, NQ, NK),
        relu_x.view(B * H, 1, NQ, NK),
        [1, kernel_size],
        [1, 1],
        [0, kernel_size // 2],
        False,
        True,
        None,
    ).view(B, H, NQ, NK)

    dx = grad_base.to(x.dtype) + grad_relu * (x > 0).to(x.dtype)
    return dx, grad_alpha, grad_gamma, grad_lammba


def _dyht_softmax_forward_triton_cast(x, alpha, gamma, lammba, kernel_size: int = 3):
    x = x.contiguous()
    if x.dtype == torch.float32:
        return _dyht_softmax_forward_triton_impl(
            x,
            alpha.float(),
            gamma.float(),
            lammba.float(),
            kernel_size,
        )
    if x.dtype in (torch.float16, torch.bfloat16):
        return _dyht_softmax_forward_reduced_precision(x, alpha.float(), gamma.float(), lammba.float(), kernel_size)

    x_fp32 = x.float()
    return _dyht_softmax_forward_triton_impl(
        x_fp32,
        alpha.float(),
        gamma.float(),
        lammba.float(),
        kernel_size,
    )


def _dyht_softmax_backward_triton_cast(x, grad_output, alpha, gamma, lammba, kernel_size: int = 3):
    x = x.contiguous()
    grad_output = grad_output.contiguous()
    if x.dtype == torch.float32:
        grad_output_fp32 = grad_output if grad_output.dtype == torch.float32 else grad_output.float()
        return _dyht_softmax_backward_triton_impl(
            x,
            grad_output_fp32,
            alpha.float(),
            gamma.float(),
            lammba.float(),
            kernel_size,
        )
    if x.dtype in (torch.float16, torch.bfloat16):
        grad_output_fp32 = grad_output if grad_output.dtype == torch.float32 else grad_output.float()
        return _dyht_softmax_backward_reduced_precision(
            x,
            grad_output_fp32,
            alpha.float(),
            gamma.float(),
            lammba.float(),
            kernel_size,
        )

    return _dyht_softmax_backward_triton_impl(
        x.float(),
        grad_output.float(),
        alpha.float(),
        gamma.float(),
        lammba.float(),
        kernel_size,
    )


@_optional_torch_compile(backend="inductor")
def _dyht_softmax_core(x, alpha, gamma, lammba, kernel_size: int = 3):
    return _dyht_softmax_core_eager(x, alpha, gamma, lammba, kernel_size)


class DyHT_Softmax(nn.Module):
    def __init__(self, H, init_alpha=1.0):
        super().__init__()
        self.H = H
        self.alpha_init_value = float(init_alpha)
        self.kernel_size = 3
        
        # 优化 2：避免 torch.tensor(torch.ones()) 这种冗余且容易报警告的初始化写法
        self.alpha = nn.Parameter(torch.full((H,), self.alpha_init_value))
        self.gamma = nn.Parameter(torch.ones(1))
        self.lammba = nn.Parameter(torch.ones(1), requires_grad=True)

    def reset_parameters(self):
        # 优化 3：使用原生的 inplace 填充方法
        nn.init.constant_(self.alpha, self.alpha_init_value)
        nn.init.constant_(self.gamma, 1.0)
        nn.init.constant_(self.lammba, 1.0)

    def extra_repr(self):
        # 打印标量或形状，避免打印完整 tensor 导致 log 极其冗长
        return f"DyHT_Softmax(H={self.H}, alpha_init={self.alpha_init_value}, gamma={self.gamma.item():.4f}, lammba={self.lammba.mean().item():.4f})"

    def forward(self, x):
        # x 的期望形状为 (B, H, N, N)
        # 直接调用编译好的纯函数
        return _dyht_softmax_core(x, self.alpha, self.gamma, self.lammba, self.kernel_size)

    def forward_eager(self, x):
        return _dyht_softmax_core_eager(x, self.alpha, self.gamma, self.lammba, self.kernel_size)

    def forward_reference(self, x):
        return _dyht_softmax_core_reference(x, self.alpha, self.gamma, self.lammba, self.kernel_size)

    def forward_triton(self, x):
        # Current custom Triton backward is only validated against the reference path in CUDA fp32.
        # Half-precision paths are kept on the reference autograd implementation to preserve exact training semantics.
        if (not x.is_cuda) or x.dtype != torch.float32:
            return _dyht_softmax_core_reference(x, self.alpha, self.gamma, self.lammba, self.kernel_size)
        return _dyht_softmax_core_triton(x, self.alpha, self.gamma, self.lammba, self.kernel_size)


class DyHT_Softmax_Naive(nn.Module):
    def __init__(self, H, init_alpha=1.0):
        super().__init__()
        self.H = H
        self.alpha_init_value = float(init_alpha)
        self.kernel_size = 3

    def extra_repr(self):
        # 打印标量或形状，避免打印完整 tensor 导致 log 极其冗长
        return f"DyHT_Softmax_Naive(H={self.H})"

    def forward(self, x):
        # x 的期望形状为 (B, H, N, N)
        # 直接调用编译好的纯函数
        B, H, N_q, N_k = x.shape
        x_low = F.avg_pool1d(F.relu(x.view(B*H, N_q, N_k)), kernel_size=self.kernel_size, padding=1, stride=1).view(B, H, N_q, N_k)

        # 核心高通滤波与激活计算 (全程保持显存连续)
        out = x - x_low
        out = torch.clip(out, 0.0, 1.0)
        return out


def _qdyht_softmax_core(x, alpha, gamma, lammba, kernel_size: int = 3, quan1=None, quan2=None, quan3=None):
    # 将一维参数 view 成 (1, H, 1, 1) 的形状，利用广播机制直接与 (B, H, N, N) 对齐
    lammba_view = lammba.view(1, -1, 1, 1)
    alpha_view = alpha.view(1, -1, 1, 1)
    
    # 计算局部均值
    B, H, N_q, N_k = x.shape
    x_low = quan1(x)
    x_low = F.avg_pool1d(F.relu(x_low.view(B*H, N_q, N_k)), kernel_size=kernel_size, padding=1, stride=1).view(B, H, N_q, N_k) * lammba_view

    # 核心高通滤波与激活计算 (全程保持显存连续)
    x_low = quan2(x_low)
    x = quan3(x)
    out = x - x_low
    out = torch.clip(out * alpha_view, 0.0, 1.0) * gamma
    return out


class QDyHT_Softmax(nn.Module):
    def __init__(self, H, init_alpha=1.0, level=256, init_scale_factor=196 / 1600):
        super().__init__()
        self.H = H
        self.alpha_init_value = float(init_alpha)
        self.scale_factor_init_value = float(init_scale_factor)
        self.kernel_size = 3
        
        # 优化 2：避免 torch.tensor(torch.ones()) 这种冗余且容易报警告的初始化写法
        self.alpha = nn.Parameter(torch.full((H,), self.alpha_init_value))
        self.gamma = nn.Parameter(torch.ones(1))
        self.lammba = nn.Parameter(torch.ones(1), requires_grad=True)
        self.scale_factor = nn.Parameter(
            torch.ones(1) * self.scale_factor_init_value)
        self.level = level
        self.quan1 = MyQuan(level=level, sym=False)
        # self.quan1 = nn.Identity()
        self.quan2 = MyQuan(level=level, sym=True)
        self.quan3 = MyQuan(level=level, sym=True)
        # self.quan2 = nn.Identity()

    def reset_parameters(self):
        # 优化 3：使用原生的 inplace 填充方法
        nn.init.constant_(self.alpha, self.alpha_init_value)
        nn.init.constant_(self.gamma, 1.0)
        nn.init.constant_(self.lammba, 1.0)
        nn.init.constant_(self.scale_factor, self.scale_factor_init_value)


    def extra_repr(self):
        # 打印标量或形状，避免打印完整 tensor 导致 log 极其冗长
        return f"DyHT_Softmax(H={self.H}, alpha={self.alpha.mean().item():.4f}, gamma={self.gamma.item():.4f}, lammba={self.lammba.mean().item():.4f})"

    def forward(self, x):
        # x 的期望形状为 (B, H, N, N)
        # 直接调用编译好的纯函数
        # print("=================1====================")
        out = _qdyht_softmax_core(x * self.scale_factor, self.alpha, self.gamma, self.lammba, self.kernel_size, self.quan1, self.quan2, self.quan3)
        # print("=================2====================")        
        return out


# class DyHT_Softmax(nn.Module):
#     def __init__(self, H, init_alpha=1.0):
#         super(DyHT_Softmax, self).__init__()
#         self.H = H
#         self.alpha_init_value = init_alpha
#         self.alpha = nn.Parameter(torch.tensor(torch.ones(H) * init_alpha), requires_grad=True)

#     def reset_parameters(self):
#         self.alpha.data.fill_(self.alpha_init_value)

#     def extra_repr(self):
#         return f"DyHT_Softmax(self.H={self.H}, alpha_init_value={self.alpha_init_value})"

#     def forward(self,x):
#         # x = x.permute(0,2,3,1) # B,N,N,H
#         N = x.shape[-1]

#         # print(self.alpha.mean().item())
#         alpha = self.alpha.view(1,self.H,1,1)
#         x = torch.clip(torch.relu(x*alpha/N), 0.0, 1.0)
#         # x = torch.clip(x, 0.0, 1.0)
                
#         # x = x.permute(0,3,1,2) # B,H,N,N
        
#         return x


class DyHT(nn.Module):
    def __init__(self, C, init_alpha=0.5):
        super(DyHT, self).__init__()
        self.alpha = nn.Parameter(torch.tensor(torch.ones(C) * init_alpha))
        self.gamma = nn.Parameter(torch.tensor(torch.ones(1)))
        self.beta = nn.Parameter(torch.tensor(torch.zeros(C)))

    def forward(self,x):
        # B = x.shape[0]
        # print("QANN INPUT DyHT.abs().mean()",x.abs().mean())
        x = torch.nn.functional.hardtanh(self.alpha*x + self.beta, min_val=-1.0, max_val=1.0)
        # print("QANN DyHT.abs().mean()",x.abs().mean())
        # print("self.gamma min",self.gamma.min(),"self.gamma max",self.gamma.max())
        
        return x * self.gamma



# class DyHT(nn.Module):
#     def __init__(self, C, init_alpha=0.25, leaky_slope=0.1):
#         """
#         leaky_slope: 控制截断区梯度的“泄露”程度。
#                      0.1 是一个经验值，既能提供梯度，又不会破坏截断的物理意义。
#         """
#         super(DyHT, self).__init__()
#         # 初始化参数建议使用 nn.Parameter 配合 torch.ones/zeros 的标准写法，避免 warning
#         self.alpha = nn.Parameter(torch.ones(C) * init_alpha)
#         self.gamma = nn.Parameter(torch.ones(1))
#         self.beta = nn.Parameter(torch.zeros(C))
        
#         self.leaky_slope = leaky_slope

#     def forward(self, x):
#         # 1. 计算线性部分: ax + b
#         pre_act = self.alpha * x + self.beta
        
#         # 2. 使用自定义的 STE Clip 函数
#         # 前向等价于: x = torch.clamp(pre_act, -1.0, 1.0)
#         # 反向时: 即使被截断，也会回传 0.1 倍的梯度
#         x = STEClip.apply(pre_act, -1.0, 1.0, self.leaky_slope)
        
#         # 3. 乘上 gamma
#         return x * self.gamma


class SDyHT_SS(nn.Module):
    def __init__(self, C, init_alpha=0.25, step=1, T=1):
        super(SDyHT_SS, self).__init__()
        self.step = step
        self.T = T
        self.t = 0
        self.alpha = nn.Parameter(torch.tensor(torch.ones(C) * init_alpha))
        self.gamma = nn.Parameter(torch.tensor(torch.ones(1)))
        self.beta = nn.Parameter(torch.tensor(torch.zeros(C)))
        init_list = []
        self.param_number = self.step
        if self.param_number == 1:
            init_list.append(1 / self.step)
        else:
            for i in range(self.param_number - 1):
                if i < self.step - 1:
                    init_list.append(1 / self.step)
                else:
                    init_list.append(0.0)
        init_values = torch.tensor(init_list)
        global bias_type
        if bias_type == "channel":
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, C),
                requires_grad=True
            )
        elif bias_type == "layer":
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, 1),
                requires_grad=True
            )
        else:
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, 1),
                requires_grad=False
            )
        self.accu1 = 0.0
        self.accu2 = 0.0
    
    def reset(self):
        self.t = 0
    
    def forward(self,x):
        self.t = self.t + 1
        x = self.alpha * self.gamma * x
        if apply_bias_allocation_forward and self.t <= self.step:
            x = x + self.beta * self.gamma/self.step
        return x

class SDyHT(nn.Module):
    def __init__(self, C, init_alpha=0.25, step=3, T=32, min_val=-1.0):
        super(SDyHT, self).__init__()
        self.step = step
        self.T = T
        self.min_val = float(min_val)
        self.alpha = nn.Parameter(torch.tensor(torch.ones(C) * init_alpha))
        self.gamma = nn.Parameter(torch.tensor(torch.ones(1)))
        self.beta = nn.Parameter(torch.tensor(torch.zeros(C)))

        # self.param_number = self.step
        self.param_number = T
        init_list = []

        if self.param_number == 1:
            init_list.append(1 / self.step)
        else:
            for i in range(self.param_number-1):
                if i < self.step - 1:
                    init_list.append(1/(self.step))
                else:
                    init_list.append(0.0)
        
        init_values = torch.tensor(init_list)
        global bias_type
        if bias_type == "channel":        
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, C),
                requires_grad=True
            )
        elif bias_type == "layer":
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, 1),
                requires_grad=True
            )
        else:
            self.biasAllocator = nn.Parameter(
                init_values.unsqueeze(1).repeat(1, 1),
                requires_grad=False
            )



    def __repr__(self):
        return f"SDyHT(self.gamma={self.gamma.data[0]})"

    def forward(self,x):
        gamma = self.gamma.to(device=x.device, dtype=x.dtype)
        beta = self.beta.to(device=x.device, dtype=x.dtype)
        # print("self.biasAllocator",self.biasAllocator.shape, torch.cat([1 - torch.sum(self.biasAllocator,dim=0,keepdim=True), self.biasAllocator], dim=0).mean(dim=-1))
        if x.dim() == 3:
            B,N,C = x.shape
            # print("SNN INPUT DyHT.abs().mean()",x.reshape(32,8,-1).sum(dim=0).abs().mean())
            x = x.reshape(self.T,B//self.T,N,C)
            x = self.alpha * gamma * x
            if apply_bias_allocation_forward:
                effect_T = min(self.T, self.param_number)
                biasAllocator = _build_active_bias_allocator(
                    self.biasAllocator,
                    effect_T,
                    1.0,
                    self.param_number,
                ).to(device=x.device, dtype=x.dtype)
                bias_term = biasAllocator.view(effect_T, 1, 1, -1) * gamma * beta.view(1, 1, 1, -1)
                x = torch.cat([
                    x[:effect_T] + bias_term,
                    x[effect_T:]
                ], dim=0)
            x = x.reshape(B,N,C)
            # print("SNN DyHT.abs().mean()",x.reshape(32,8,-1).sum(dim=0).abs().mean())
        elif x.dim() == 4:
            B,H,W,C = x.shape
            x = x.reshape(self.T,B//self.T,H,W,C)
            x = self.alpha * gamma * x
            if apply_bias_allocation_forward:
                effect_T = min(self.T, self.param_number)
                biasAllocator = _build_active_bias_allocator(
                    self.biasAllocator,
                    effect_T,
                    1.0,
                    self.param_number,
                ).to(device=x.device, dtype=x.dtype)
                bias_term = biasAllocator.view(effect_T, 1, 1, 1, -1) * gamma * beta.view(1, 1, 1, 1, -1)
                x = torch.cat([
                    x[:effect_T] + bias_term,
                    x[effect_T:]
                ], dim=0)
            x = x.reshape(B,H,W,C)
        elif x.dim() == 2:
            B,C = x.shape
            # print("SNN INPUT DyHT.abs().mean()",x.reshape(32,8,-1).sum(dim=0).abs().mean())
            x = x.reshape(self.T,B//self.T,C)
            x = self.alpha * gamma * x
            if apply_bias_allocation_forward:
                effect_T = min(self.T, self.param_number)
                biasAllocator = _build_active_bias_allocator(
                    self.biasAllocator,
                    effect_T,
                    1.0,
                    self.param_number,
                ).to(device=x.device, dtype=x.dtype)
                bias_term = biasAllocator.view(effect_T, 1, -1) * gamma * beta.view(1, 1, -1)
                x = torch.cat([
                    x[:effect_T] + bias_term,
                    x[effect_T:]
                ], dim=0)
            x = x.reshape(B,C)
        else:
            raise ValueError(f"Unexpected x shape: {x.shape}")
        
        # print("self.beta",self.beta.data)        
        
        return x

class WindowAttention_no_softmax(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # self.attnBatchNorm = MyBatchNorm1d(dim=coords_h.shape[0]*coords_w.shape[0])
        self.attnBatchNorm = DyT(coords_h.shape[0]*coords_w.shape[0])
        self.tokenNum = coords_h.shape[0]*coords_w.shape[0]
        self.ReLU = nn.ReLU()

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)
        self.name = "attention"

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        # if torch.isnan(qkv).any():
        #     print(f"{self.name}.qkv: NAN!!!!")

        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
        # q = torch.clamp(q,min=-6.0,max=6.0)
        # k = torch.clamp(k,min=-6.0,max=6.0)
        # v = torch.clamp(v,min=-6.0,max=6.0)

        # print("q",self.name, q.abs().max())
        # print("k",self.name, k.abs().max())
        # print("v",self.name, v.abs().max())
        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        # if torch.isnan(attn).any():
        #     print(f"{self.name}.attn: NAN!!!!")
        # print("attn1.abs()",self.name, attn.abs().max())

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        # if torch.isnan(attn).any():
        #     print(f"{self.name}.attn_after_softmax: NAN!!!!")

        attn = self.attn_drop(attn)
        # print("attn2.abs()",self.name, attn.abs().max())

        attn = torch.clamp(attn/N, max=0.99, min=-0.01)

        # print("attn3",self.name, attn.abs().max())
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        # if torch.isnan(x).any():
        #     print(f"{self.name}.proj: NAN!!!!")
        
        return x

class QWindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., level=10):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.level = level
        self.init = False

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.quan_q = MyQuan(self.level,sym=True)
        self.quan_k = MyQuan(self.level,sym=True)
        self.quan_v = MyQuan(self.level,sym=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.after_attn_quan = MyQuan(self.level,sym=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.quan_proj = MyQuan(self.level,sym=True)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.softmax = nn.Softmax(dim=-1)
        self.attn_softmax_quan = MyQuan(self.level,sym=False)

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
        q = self.quan_q(q)
        k = self.quan_k(k)
        v = self.quan_v(v)

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))
        # print("attn",attn.abs().mean())

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        # print(attn.shape,relative_position_bias.unsqueeze(0).shape)
        attn = attn + relative_position_bias.unsqueeze(0)
        # print("relative_position_bias",attn.abs().mean())

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        # print("softmax std",attn.abs().std())
        if self.init == False and self.training:
            attn = torch.clamp(attn/N, max=0.99, min=-0.01)
            attn = self.attn_softmax_quan(attn)
            self.init = True
            print("QAttention_without_softmax init")
        else:
            attn = self.attn_softmax_quan(attn/(N))

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.after_attn_quan(x)
        x = self.proj(x)
        x = self.proj_drop(x)
        # x = self.quan_proj(x)
        return x


class SWindowAttention(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., level=10, T = 32, step=4, neuron_layer = ST_BIFNeuron_MS, q_threshold=1.0, k_threshold=1.0, v_threshold=1.0):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.level = level
        self.T = T
        self.neuron_layer = neuron_layer
        self.step = step

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_IF = self.neuron_layer(q_threshold=q_threshold,level=self.level,sym=True, need_spike_tracer=True,T=self.T, C=dim, step=self.step, qkvIF=True)
        self.k_IF = self.neuron_layer(q_threshold=k_threshold,level=self.level,sym=True, need_spike_tracer=True,T=self.T, C=dim, step=self.step, qkvIF=True)
        self.v_IF = self.neuron_layer(q_threshold=v_threshold,level=self.level,sym=True, need_spike_tracer=True,T=self.T, C=dim, step=self.step, qkvIF=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.after_attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True,T=self.T, C=dim, step=self.step, qkvIF=False)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.proj_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True,T=self.T, C=dim, step=self.step, qkvIF=False)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.Ssoftmax = spiking_softmax(self.step, T)
        self.attn_softmax_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True, need_spike_tracer=True,T=self.T, step=self.step, qkvIF=False)
        self.attn_multi = AttentionMulti()
        self.attn_multi1 = AttentionMulti1()
        _tag_attention_block_sparsity_roles(self)
        # self.attn_softmax_IF.prefire.data = torch.tensor(0.025)

    def reset(self):
        # print("SAttention reset")
        self.q_IF.reset()
        self.k_IF.reset()
        self.v_IF.reset()
        self.attn_softmax_IF.reset()
        self.after_attn_IF.reset()
        self.proj_IF.reset()
        self.Ssoftmax.reset()
        self.t = 0


    def forward(self, x, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
        q = self.q_IF(q)
        k = self.k_IF(k)
        v = self.v_IF(v)
        # print("======================q,k,v======================")

        q = q * self.scale
        q_acc = self.q_IF.acc_q * self.scale * self.q_IF.q_threshold
        # attn = (q @ k.transpose(-2, -1))
        attn = self.attn_multi(q,k,q_acc - q.detach(),self.k_IF.acc_q*self.k_IF.q_threshold - k.detach())
        # attn1 = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
        # print("SNN multi",attn1.sum(dim=0).abs().mean())

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        attn = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
 
        for t in range(self.T):
            if t < self.step:
                attn[t] = attn[t] + relative_position_bias.unsqueeze(0)/self.step
                # print(attn[t].shape,relative_position_bias.unsqueeze(0).shape)
        attn = attn.reshape(torch.Size([attn.shape[0]*attn.shape[1]]) + attn.shape[2:])
        # attn = attn + relative_position_bias.unsqueeze(0)

        # attn1 = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
        # print("SNN relative_position_bias",attn1.sum(dim=0).abs().mean())
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        #     attn = self.Ssoftmax(attn)
        # else:
        #     attn = self.Ssoftmax(attn)
        
        # attn1 = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
        # print("Ssoftmax std",attn1.sum(dim=0).abs().std())
        attn = self.attn_softmax_IF(attn/N)

        attn = self.attn_drop(attn)

        # x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.attn_multi1(attn,v,(self.attn_softmax_IF.acc_q*self.attn_softmax_IF.q_threshold - attn.detach()),(self.v_IF.acc_q*self.v_IF.q_threshold - v.detach())).transpose(1, 2).reshape(B_, N, C)
        x = self.after_attn_IF(x)
        # print("======================after_attn_IF======================")
        x = self.proj(x)
        x = self.proj_drop(x)
        # x = self.proj_IF(x)
        return x

class SWindowAttention_SS(nn.Module):
    r""" Window based multi-head self attention (W-MSA) module with relative position bias.
    It supports both of shifted and non-shifted window.

    Args:
        dim (int): Number of input channels.
        window_size (tuple[int]): The height and width of the window.
        num_heads (int): Number of attention heads.
        qkv_bias (bool, optional):  If True, add a learnable bias to query, key, value. Default: True
        attn_drop (float, optional): Dropout ratio of attention weight. Default: 0.0
        proj_drop (float, optional): Dropout ratio of output. Default: 0.0
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0., level=10, T = 32, step=4, neuron_layer = ST_BIFNeuron_SS):

        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = head_dim ** -0.5
        self.level = level
        self.T = T
        self.neuron_layer = neuron_layer
        self.step = step

        # define a parameter table of relative position bias
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads))  # 2*Wh-1 * 2*Ww-1, nH

        # get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w]))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        self.k_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        self.v_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        self.attn_drop = nn.Dropout(attn_drop)
        self.after_attn_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.proj_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)

        trunc_normal_(self.relative_position_bias_table, std=.02)
        self.Ssoftmax = spiking_softmax(self.step, T)
        self.attn_softmax_IF = self.neuron_layer(q_threshold=torch.tensor(1.0),level=self.level,sym=True)
        self.attn_multi = AttentionMulti()
        self.attn_multi1 = AttentionMulti1()
        _tag_attention_block_sparsity_roles(self)
        self.t = 0
        # self.attn_softmax_IF.prefire.data = torch.tensor(0.025)

    def reset(self):
        self.qkv.reset()
        self.q_IF.reset()
        self.proj.reset()
        self.k_IF.reset()
        self.v_IF.reset()
        self.attn_softmax_IF.reset()
        self.after_attn_IF.reset()
        self.proj_IF.reset()
        self.t = 0


    def forward(self, x, mask: Optional[torch.Tensor] = None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        self.t = self.t + 1
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # make torchscript happy (cannot use tensor as tuple)
        q = self.q_IF(q)
        k = self.k_IF(k)
        v = self.v_IF(v)
        # print("======================q,k,v======================")

        q = q * self.scale
        q_acc = self.q_IF.acc_q * self.scale * self.q_IF.q_threshold
        # attn = (q @ k.transpose(-2, -1))
        attn = self.attn_multi(q,k,q_acc - q.detach(),self.k_IF.acc_q*self.k_IF.q_threshold - k.detach())
        # attn1 = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
        # print("SNN multi",attn1.sum(dim=0).abs().mean())

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        if self.t <= self.step:
            attn = attn + relative_position_bias.unsqueeze(0)/self.step
        # attn1 = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
        # print("SNN relative_position_bias",attn1.sum(dim=0).abs().mean())
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        #     attn = self.Ssoftmax(attn)
        # else:
        #     attn = self.Ssoftmax(attn)
        
        # attn1 = attn.reshape(torch.Size([self.T, B_//self.T]) + attn.shape[1:])
        # print("Ssoftmax std",attn1.sum(dim=0).abs().std())
        attn = self.attn_softmax_IF(attn/N)

        attn = self.attn_drop(attn)

        # x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.attn_multi1(attn,v,(self.attn_softmax_IF.acc_q*self.attn_softmax_IF.q_threshold - attn.detach()),(self.v_IF.acc_q*self.v_IF.q_threshold - v.detach())).transpose(1, 2).reshape(B_, N, C)
        x = self.after_attn_IF(x)
        # print("======================after_attn_IF======================")
        x = self.proj(x)
        x = self.proj_drop(x)
        # x = self.proj_IF(x)
        return x


class SpikeMaxPooling(nn.Module):
    def __init__(self,maxpool:nn.MaxPool2d,step,T):
        # take from 
        super(SpikeMaxPooling, self).__init__()
        self.X = 0.0
        self.Y_pre = None
        self.step = step
        self.maxpool = maxpool
        self.stride = maxpool.stride
        self.t = 0
        self.T = T
        # print(self.divide)
    
    def reset(self):
        # print("spiking_softmax reset")
        self.X = 0.0
        self.Y_pre = None       
        self.t = 0
    
    def forward(self,input):
        ori_shape = input.shape
        input = input.reshape(torch.Size([self.T, input.shape[0]//self.T]) + input.shape[1:])
        input = torch.cumsum(input, dim=0).reshape(ori_shape)
        output = self.maxpool(input)
        ori_shape = output.shape
        output = output.reshape(torch.Size([self.T, output.shape[0]//self.T]) + output.shape[1:])
        output = torch.diff(output,dim=0,prepend=(output[0]*0.0).unsqueeze(0))
        return output.reshape(ori_shape)


# class SpikeMaxPooling(nn.Module):
#     def __init__(self,maxpool):
#         super(SpikeMaxPooling,self).__init__()
#         self.maxpool = maxpool
        
#         self.accumulation = None
    
#     def reset(self):
#         self.accumulation = None

#     def forward(self,x):
#         old_accu = self.accumulation
#         if self.accumulation is None:
#             self.accumulation = x
#         else:
#             self.accumulation = self.accumulation + x
        
#         if old_accu is None:
#             output = self.maxpool(self.accumulation)
#         else:
#             output = self.maxpool(self.accumulation) - self.maxpool(old_accu)

#         # print("output.shape",output.shape)
#         # print(output[0][0][0:4][0:4])
        
#         return output


class Addition(nn.Module):
    def __init__(
        self,
    ):
        super().__init__()
    
    def forward(self,x):
        return x[0]+x[1]


class QuanConv2d(torch.nn.Conv2d):
    def __init__(self, m: torch.nn.Conv2d, quan_w_fn=None):
        assert type(m) == torch.nn.Conv2d
        super().__init__(m.in_channels, m.out_channels, m.kernel_size,
                         stride=m.stride,
                         padding=m.padding,
                         dilation=m.dilation,
                         groups=m.groups,
                         bias=True if m.bias is not None else False,
                         padding_mode=m.padding_mode)
        self.quan_w_fn = quan_w_fn

        self.weight = torch.nn.Parameter(m.weight.detach())
        # self.quan_w_fn.init_from(m.weight)
        if m.bias is not None:
            self.bias = torch.nn.Parameter(m.bias.detach())
        else:
            self.bias = None

    def forward(self, x):
        quantized_weight = self.quan_w_fn(self.weight)
        return self._conv_forward(x, quantized_weight, self.bias)


class QuanLinear(torch.nn.Linear):
    def __init__(self, m: torch.nn.Linear, quan_w_fn=None):
        assert type(m) == torch.nn.Linear
        super().__init__(m.in_features, m.out_features,
                         bias=True if m.bias is not None else False)
        self.quan_w_fn = quan_w_fn

        self.weight = torch.nn.Parameter(m.weight.detach())
        # self.quan_w_fn.init_from(m.weight)
        if m.bias is not None:
            self.bias = torch.nn.Parameter(m.bias.detach())

    def forward(self, x):
        quantized_weight = self.quan_w_fn(self.weight)
        return torch.nn.functional.linear(x, quantized_weight, self.bias)


class LLConv2d(nn.Module):
    def __init__(self,conv:nn.Conv2d,**kwargs):
        super(LLConv2d,self).__init__()
        self.conv = conv
        self.is_work = False
        self.first = True
        self.zero_output = None
        self.neuron_type = kwargs["neuron_type"]
        self.level = kwargs["level"]
        self.steps = self.level//2 - 1
        self.realize_time = self.steps
        self.weight = self.conv.weight
        self.bias = self.conv.bias
        # self.quan_w_fn = self.conv.quan_w_fn
        
    def reset(self):
        self.is_work = False
        self.first = True
        self.zero_output = None
        self.realize_time = self.steps

    def forward(self,input):
        # print("LLConv2d.steps",self.steps)
        x = input
        N,C,H,W = x.shape
        F_h,F_w = self.conv.kernel_size
        S_h,S_w = self.conv.stride
        P_h,P_w = self.conv.padding
        C = self.conv.out_channels
        H = math.floor((H - F_h + 2*P_h)/S_h)+1
        W = math.floor((W - F_w + 2*P_w)/S_w)+1

        if self.zero_output is None:
            # self.zero_output = 0.0
            self.zero_output = torch.zeros(size=(N,C,H,W),device=x.device,dtype=x.dtype)

        if (not torch.is_tensor(x) and (x == 0.0)) or ((x==0.0).all()):
            self.is_work = False
            if self.realize_time > 0:
                output = self.zero_output + (self.conv.bias.data.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)/self.steps if self.conv.bias is not None else 0.0)
                self.realize_time = self.realize_time - 1
                self.is_work = True
                return output
            return self.zero_output

        # output = self.conv(x)
        if self.realize_time > 0:
            output = torch.nn.functional.conv2d(input, self.conv.weight, (self.conv.bias/self.steps if self.conv.bias is not None else 0.0), stride=self.conv.stride, \
                padding=self.conv.padding, dilation=self.conv.dilation,groups=self.conv.groups)
            self.realize_time = self.realize_time - 1
        else:
            output = torch.nn.functional.conv2d(input, self.conv.weight, None, stride=self.conv.stride, \
                padding=self.conv.padding, dilation=self.conv.dilation,groups=self.conv.groups)            
        # if self.neuron_type == 'IF':
        #     pass
        # else:
        #     if self.conv.bias is None:
        #         pass
        #     else:
        #         # if not self.first:
        #         #     output = output - self.conv.bias.data.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
        #         output = output - (self.conv.bias.data.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) if self.conv.bias is not None else 0.0)
        #         if self.realize_time > 0:
        #             output = output + (self.conv.bias.data.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)/self.steps if self.conv.bias is not None else 0.0)
        #             self.realize_time = self.realize_time - 1
        #             # print("conv2d self.realize_time",self.realize_time)
                    

        self.is_work = True
        self.first = False

        return output


# class LLLinear_MS(nn.Module):
#     def __init__(self,linear:nn.Linear,**kwargs):
#         super(LLLinear_MS,self).__init__()
#         self.linear = linear
#         self.level = kwargs["level"]
#         self.T = kwargs["time_step"]
#         self.steps = kwargs["step"]
#         self.overfireLoss = torch.tensor(0.0)
#         self.group_size = 4
    
#     def forward(self,input):
#         B = input.shape[0]//self.T        
#         # print("self.steps",self.steps,"B",B,"self.T",self.T)
#         group_size = self.group_size
        
#         if len(input.shape) == 3:        
#             B1, N, L = input.shape  # 假设 input 是 [B, N, L] 形状
#             pad = (group_size - (N % group_size)) % group_size  # 需要补齐的通道数

#             if pad > 0:
#                 # 在 channel 维度上 padding，pad 后形状为 [B, N + pad, L]
#                 input_pad = F.pad(input+0.0, (0, 0, 0, pad))  # (last two are for (dim=-2,-1))

#             # reshape 成 [B, group_size, num_groups, T]
#             input_group = input_pad.reshape(B1, group_size, (N + pad) // group_size, L)
#             self.overfireLoss = torch.sqrt((input_group ** 2).sum(dim=1) + 1e-8).mean()
                
#         output = torch.cat([nn.functional.linear(input[:B*self.steps], self.linear.weight, self.linear.bias),\
#                             nn.functional.linear(input[B*self.steps:], self.linear.weight)])
#         return output


class LLLinear_MS(nn.Module):
    def __init__(self,linear:nn.Linear,**kwargs):
        super(LLLinear_MS,self).__init__()
        self.linear = linear
        self.level = kwargs["level"]
        self.T = kwargs["time_step"]
        self.steps = kwargs["step"]
        if self.linear.bias is not None:
            self.linear.bias.data = self.linear.bias * self.steps
        # 冻结原始参数
        # self.linear.weight.requires_grad_(False)
        # self.linear.bias.requires_grad_(False)
        self.group_size = 4
        # self.param_number = self.steps
        self.param_number = self.T
        init_list = []

        if self.param_number == 1:
            init_list.append(1 / self.steps)
        else:
            for i in range(self.param_number-1):
                if i < self.steps - 1:
                    init_list.append(1/(self.steps))
                else:
                    init_list.append(0.0)

        # self.biasAllocator = nn.Parameter(torch.tensor(init_list),requires_grad=True)
        global bias_type
        if bias_type == "channel":
            self.biasAllocator = nn.Parameter(
                torch.tensor(init_list).unsqueeze(1).repeat(1, self.linear.out_features).float(),
                requires_grad=True
            )
        elif bias_type == "layer":
            self.biasAllocator = nn.Parameter(
                torch.tensor(init_list).unsqueeze(1).repeat(1, 1).float(), 
                requires_grad=True
            )
        else:
            self.biasAllocator = nn.Parameter(
                torch.tensor(init_list).unsqueeze(1).repeat(1, 1).float(), 
                requires_grad=False
            )


        self.overfireLoss = torch.tensor(0.0)
    
    def forward(self, input):
        # 输入可能是 [B*T, C] 或 [B*T, N, C]
        if input.dim() == 3:
            BT, N, C = input.shape
            B = BT // self.T
            input = input.view(self.T, B, N, C)  # [T, B, N, C]
        elif input.dim() == 2:
            BT, C = input.shape
            B = BT // self.T
            N = 1
            input = input.view(self.T, B, N, C)  # [T, B, 1, C]
        else:
            raise ValueError("Input must be [B*T, C] or [B*T, N, C]")

        _record_overfire_group_lasso_input(input)

        # biasAllocator 计算
        effect_T = min(self.T, self.param_number)
        biasAllocator = _build_active_bias_allocator(
            self.biasAllocator,
            effect_T,
            1.0,
            self.param_number,
        )

        # 线性变换 (向量化)
        weight = self.linear.weight  # [out_features, in_features]
        output = torch.einsum('tbnc,oc->tbno', input, weight)  # [T, B, N, out_features]

        # 加偏置
        if apply_bias_allocation_forward and self.linear.bias is not None:
            bias_all = self.linear.bias.unsqueeze(0) * biasAllocator  # [T, out_features]
            # print(output[:self.param_number].shape, bias_all.view(self.param_number, 1, 1, -1).shape)
            output[:effect_T] = output[:effect_T] + bias_all.view(effect_T, 1, 1, -1)

        # reshape 回原始形状
        if N == 1:
            output = output.view(self.T * B, -1)  # [B*T, out_features]
        else:
            output = output.view(self.T * B, N, -1)  # [B*T, N, out_features]

        # print("LLIENAR: output.shape",output.shape)
        return output

class LLLinear_SS(nn.Module):
    def __init__(self, linear: nn.Linear, **kwargs):
        super(LLLinear_SS, self).__init__()
        self.linear = linear
        self.level = kwargs["level"]
        self.T = kwargs["time_step"]
        self.steps = kwargs["step"]
        
        # 保持与 MS 版本一致的 bias 处理逻辑
        # 注意：如果加载预训练权重，需确保权重已经被放大过，或者在这里初始化
        if self.linear.bias is not None:
            self.linear.bias.data = self.linear.bias * self.steps
        
        self.group_size = 4
        self.param_number = self.steps
        init_list = []

        if self.param_number == 1:
            init_list.append(1 / self.steps)
        else:
            for i in range(self.param_number - 1):
                if i < self.steps - 1:
                    init_list.append(1 / (self.steps))
                else:
                    init_list.append(0.0)

        self.biasAllocator = nn.Parameter(torch.tensor(init_list), requires_grad=True)
        self.overfireLoss = torch.tensor(0.0)
        
        # [新增] 内部时间步计数器
        self.current_step = 0

    def reset(self):
        """
        必须在每个 Batch 开始前调用此函数重置时间步
        """
        self.current_step = 0

    def forward(self, input):
        # input shape: [B, C] 或 [B, N, C] (当前时间步的输入)
        _record_overfire_group_lasso_input(input)
        
        # 1. 线性变换 (仅计算 Weight 部分，不加 Bias)
        # F.linear 默认会加 bias，但我们需要根据时间步加一部分 bias
        # 所以这里手动指定 bias=None
        output = F.linear(input, self.linear.weight, bias=None)

        # 2. 计算当前时间步的 Bias 分配系数
        effect_T = min(self.T, self.param_number)

        # 只有在有效时间步范围内才加 Bias
        if apply_bias_allocation_forward and self.current_step < effect_T:
            # 动态构建完整的 biasAllocator (为了保持梯度流，必须在 forward 中构建)
            full_allocator = _build_active_bias_allocator(
                self.biasAllocator,
                effect_T,
                1.0,
                self.param_number,
            )
            
            # 取出当前时间步对应的系数
            current_alpha = full_allocator[self.current_step]

            # 3. 将 Bias 加到输出上
            if self.linear.bias is not None:
                # self.linear.bias 已经是放大过的值 (bias * steps)
                # 当前步 bias = 总 bias * 当前步分配系数
                step_bias = self.linear.bias * current_alpha
                
                # 处理维度广播
                if output.dim() == 2: # [B, out_features]
                    output = output + step_bias.unsqueeze(0)
                elif output.dim() == 3: # [B, N, out_features]
                    output = output + step_bias.reshape(1, 1, -1)

        # 4. 更新时间步
        self.current_step += 1
        
        return output


class LLConv2d_MS(nn.Module):
    def __init__(self,conv:nn.Conv2d,**kwargs):
        super(LLConv2d_MS,self).__init__()
        self.conv = conv
        self.level = kwargs["level"]
        self.T = kwargs["time_step"]
        self.steps = kwargs["step"]
    
    def forward(self,input):
        B = input.shape[0]//self.T
        # print("LLConv2d_MS.input",input.reshape(torch.Size([self.T,B])+input.shape[1:]).sum(dim=0).abs().mean())
        input = input.reshape(torch.Size([self.T, B]) + input.shape[1:])
        output = []
        for t in range(self.T):
            bias = self.conv.bias if t < self.steps else None
            output.append(nn.functional.conv2d(
                input[t],
                self.conv.weight,
                bias=bias,
                stride=self.conv.stride,
                padding=self.conv.padding,
                dilation=self.conv.dilation,
                groups=self.conv.groups,
            ))
        output = torch.stack(output, dim=0).reshape(torch.Size([self.T * B]) + output[0].shape[1:])
        # print("LLConv2d_MS.output",output.reshape(torch.Size([self.T,B])+output.shape[1:]).sum(dim=0).abs().mean())
        return output

class LLConv2d_SS(nn.Module):
    def __init__(self, conv: nn.Conv2d, **kwargs):
        super(LLConv2d_SS, self).__init__()
        self.conv = conv
        self.level = kwargs["level"]
        self.T = kwargs["time_step"]
        self.steps = kwargs["step"]
        
        # 内部计数器
        self.current_step = 0

    def reset(self):
        """每个 Batch 开始前调用"""
        self.current_step = 0

    def forward(self, x):
        # x shape: [B, C, H, W] (当前时刻输入)
        
        # 判断当前步是否在需要加 bias 的范围内
        # 对应 MS 代码: input[:B*self.steps] 使用 bias
        if self.current_step < self.steps:
            # 使用完整参数 (包含 bias)
            output = self.conv(x)
        else:
            # 仅使用权重 (不包含 bias)
            # 对应 MS 代码: input[B*self.steps:] bias=None
            output = F.conv2d(
                x, 
                self.conv.weight, 
                bias=None, 
                stride=self.conv.stride, 
                padding=self.conv.padding, 
                dilation=self.conv.dilation, 
                groups=self.conv.groups
            )
            
        self.current_step += 1
        return output

class LLLinear(nn.Module):
    def __init__(self,linear,**kwargs):
        super(LLLinear,self).__init__()
        self.linear = linear
        self.is_work = False
        self.first = True
        self.zero_output = None
        self.neuron_type = kwargs["neuron_type"]
        self.level = kwargs["level"]
        self.steps = self.level//2 - 1
        self.realize_time = self.steps
        self.weight = self.linear.weight
        self.bias = self.linear.bias
        # self.quan_w_fn = self.linear.quan_w_fn
        
    def reset(self):
        # print("LLLinear reset")
        self.is_work = False
        self.first = True
        self.zero_output = None
        self.realize_time = self.steps

    def forward(self,input):
        # print("LLLinear", input.mean())
        # print("LLLinear.steps",self.steps)
        x = input
        if x.ndim == 2:
            B,N = x.shape
        elif x.ndim == 3:
            B,C,N = x.shape
        N = self.linear.out_features
        if x.dim() == 3:
            B, N, _ = x.shape
            D = self.linear.out_features
            shape_new = (B, N, D)
        elif x.dim() == 2:
            B, _ = x.shape
            D = self.linear.out_features
            shape_new = (B, D)
        if self.zero_output is None:
            self.zero_output = torch.zeros(size=shape_new,device=x.device,dtype=x.dtype)

        if (not torch.is_tensor(x) and (x == 0.0)) or ((x==0.0).all()):
            self.is_work = False
            return self.zero_output

        if self.realize_time > 0:
            output = torch.nn.functional.linear(x,self.linear.weight,self.linear.bias/self.steps)
            self.realize_time = self.realize_time - 1
        else:
            output = torch.nn.functional.linear(x,self.linear.weight,None)

        # if self.neuron_type == 'IF':
        #     pass
        # else:
        #     if self.linear.bias is None:
        #         pass
        #     else:
        #         if self.realize_time > 0:
        #             output = output - (self.linear.bias.data.unsqueeze(0) if self.linear.bias is not None else 0.0) * (1 - 1/(self.steps)) 
        #             self.realize_time = self.realize_time - 1
        #         else:
        #             output = output - (self.linear.bias.data.unsqueeze(0) if self.linear.bias is not None else 0.0)

        self.is_work = True
        self.first = False

        return output


class save_module_inout(nn.Module):
    def __init__(self, m, T):
        super().__init__()
        self.m = m
        self.T = T
        self.name = ""
        self.t = 0
        self.accu = []
        self.accu2 = []
        self.accu1 = []
        self.first = False
    
    def forward(self,x):
        if isinstance(self.m[0],Addition):
            dimNum = len(x[0].shape) + 1
        else:
            dimNum = len(x.shape) + 1
        self.t = self.t + 1
        if self.first:
            if isinstance(self.m[0],Addition):
                self.accu.append(x[0][0].unsqueeze(0)+0)
            else:
                self.accu.append(x[0].unsqueeze(0)+0)
            if self.t == self.T:
                if dimNum == 3:
                    save_fc_input_for_bin_snn(torch.stack(self.accu), glo.get_value("output_bin_snn_dir"),self.name+".in")
                if dimNum == 4:
                    save_input_for_bin_snn_4dim(torch.stack(self.accu), glo.get_value("output_bin_snn_dir"),self.name+".in")
                if dimNum == 5:
                    save_input_for_bin_snn_5dim(torch.stack(self.accu), glo.get_value("output_bin_snn_dir"),self.name+".in")
            if isinstance(self.m[0],Addition):
                self.accu2.append(x[1][0].unsqueeze(0)+0)
                if self.t == self.T:
                    if dimNum == 3:
                        save_fc_input_for_bin_snn(torch.stack(self.accu2), glo.get_value("output_bin_snn_dir"),self.name+"input2.in")
                    if dimNum == 4:
                        save_input_for_bin_snn_4dim(torch.stack(self.accu2), glo.get_value("output_bin_snn_dir"),self.name+"input2.in")
                    if dimNum == 5:
                        save_input_for_bin_snn_5dim(torch.stack(self.accu2), glo.get_value("output_bin_snn_dir"),self.name+"input2.in")
                    del self.accu2
                
        x = self.m(x)
        if self.first:
            self.accu1.append(x[0].unsqueeze(0)+0)
            if self.t == self.T:
                if dimNum == 3:
                    save_fc_input_for_bin_snn(torch.stack(self.accu1), glo.get_value("output_bin_snn_dir"),self.name+".out")
                if dimNum == 4:
                    save_input_for_bin_snn_4dim(torch.stack(self.accu1), glo.get_value("output_bin_snn_dir"),self.name+".out")
                if dimNum == 5:
                    save_input_for_bin_snn_5dim(torch.stack(self.accu1), glo.get_value("output_bin_snn_dir"),self.name+".out")
                self.first = False

                # saving weight and bias
                local_rank = torch.distributed.get_rank()
                if local_rank == 0 and not isinstance(self.m[0],Addition):
                    if hasattr(self.m[0], "quan_w_fn"):
                        torch.save(self.m[0].quan_w_fn(self.m[0].weight),f'{glo.get_value("output_bin_snn_dir")}/{self.name}_weight.pth')
                    else:
                        torch.save(self.m[0].weight,f'{glo.get_value("output_bin_snn_dir")}/{self.name}_weight.pth')
                        
                    if self.m[0].bias is not None:
                        torch.save(self.m[0].bias,f'{glo.get_value("output_bin_snn_dir")}/{self.name}_bias.pth')
                        
                del self.accu
                del self.accu1
        return x



class Block_perinorm(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.addition1 = None
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.addition2 = None
        self.norm3 = norm_layer(dim)
        self.norm4 = nn.Identity()

    def forward(self, x):
        if self.addition1 is not None:
            x = self.addition1((x,self.drop_path(self.norm3(self.attn(self.norm1(x))))))
            x = self.addition2((x,self.drop_path(self.norm4(self.mlp(self.norm2(x))))))
            return x
        else:
            x = x + self.drop_path(self.norm3(self.attn(self.norm1(x))))
            x = x + self.drop_path(self.norm4(self.mlp(self.norm2(x))))
            return x


class Attention_no_softmax(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., use_dyht_softmax=True):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.use_dyht_softmax = use_dyht_softmax

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        if self.use_dyht_softmax:
            self.DyHT_Softmax = DyHT_Softmax(H=num_heads)


    def forward(self, x):   
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn)
        if self.use_dyht_softmax:
            attn = self.DyHT_Softmax(attn)
        else:
            attn = torch.clamp(attn / N, max=0.99, min=-0.01)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Attention_no_softmax_chunked(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., chunk_size=512, use_checkpoint=False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5
        self.chunk_size = chunk_size
        self.use_checkpoint = use_checkpoint

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.DyHT_Softmax = DyHT_Softmax(H=num_heads)

    def _attention_chunk(self, q_chunk, k, v):
        attn = (q_chunk @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn)
        attn = self.DyHT_Softmax.forward_eager(attn) if self.use_checkpoint else self.DyHT_Softmax(attn)
        return attn @ v

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.chunk_size <= 0 or self.chunk_size >= N:
            x = self._attention_chunk(q, k, v)
        else:
            chunks = []
            for start in range(0, N, self.chunk_size):
                q_chunk = q[:, :, start:start + self.chunk_size, :]
                if self.use_checkpoint and self.training and torch.is_grad_enabled():
                    chunk = checkpoint(self._attention_chunk, q_chunk, k, v, use_reentrant=False)
                else:
                    chunk = self._attention_chunk(q_chunk, k, v)
                chunks.append(chunk)
            x = torch.cat(chunks, dim=2)

        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


def _iter_attention_blocks(length: int, block_size: int):
    if block_size <= 0 or block_size >= length:
        yield 0, length
        return

    for start in range(0, length, block_size):
        yield start, min(length, start + block_size)


def _streaming_accum_dtype(dtype: torch.dtype):
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    return dtype


def _should_use_dyht_full_key_fastpath(length: int, query_block_size: int, key_block_size: int):
    if key_block_size <= 0 or key_block_size >= length:
        return True
    # Large streaming tiles are dominated by launch/cast overhead in the per-key-block loop.
    # Switching to a query-chunked full-key path preserves exact DyHT math while removing
    # the inner key-tile loop that makes G512 substantially slower than A.
    return query_block_size >= 512 and key_block_size >= 512


def _dyht_query_chunk_full_key_attention(q, k, v, alpha, gamma, lammba, scale, query_block_size):
    _, _, N, _ = q.shape

    if query_block_size <= 0 or query_block_size >= N:
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        attn = _dyht_softmax_core(scores, alpha, gamma, lammba, kernel_size=3)
        return torch.matmul(attn.to(v.dtype), v)

    k_t = k.transpose(-2, -1)
    chunks = []
    for q_start, q_end in _iter_attention_blocks(N, query_block_size):
        q_block = q[:, :, q_start:q_end, :]
        scores = torch.matmul(q_block, k_t) * scale
        attn = _dyht_softmax_core(scores, alpha, gamma, lammba, kernel_size=3)
        chunks.append(torch.matmul(attn.to(v.dtype), v))
    return torch.cat(chunks, dim=2)


def _dyht_streaming_attention_forward_eager(q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size):
    B, H, N, D = q.shape
    accum_dtype = _streaming_accum_dtype(q.dtype)
    out = torch.zeros((B, H, N, D), device=q.device, dtype=accum_dtype)

    for q_start, q_end in _iter_attention_blocks(N, query_block_size):
        q_block = q[:, :, q_start:q_end, :]
        out_block = torch.zeros((B, H, q_end - q_start, D), device=q.device, dtype=accum_dtype)

        for k_start, k_end in _iter_attention_blocks(N, key_block_size):
            halo_start = max(0, k_start - 1)
            halo_end = min(N, k_end + 1)
            center_start = k_start - halo_start
            center_end = center_start + (k_end - k_start)

            k_halo = k[:, :, halo_start:halo_end, :]
            v_block = v[:, :, k_start:k_end, :]

            scores_halo = torch.matmul(q_block, k_halo.transpose(-2, -1)) * scale
            attn_halo = _dyht_softmax_core_eager(scores_halo, alpha, gamma, lammba, kernel_size=3)
            attn_block = attn_halo[:, :, :, center_start:center_end]
            out_block = out_block + torch.matmul(attn_block, v_block).to(accum_dtype)

        out[:, :, q_start:q_end, :] = out_block

    return out.to(q.dtype)


def _dyht_streaming_attention_forward_cuda(q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size):
    B, H, N, D = q.shape
    accum_dtype = _streaming_accum_dtype(q.dtype)
    out = torch.zeros((B, H, N, D), device=q.device, dtype=accum_dtype)

    for q_start, q_end in _iter_attention_blocks(N, query_block_size):
        q_block = q[:, :, q_start:q_end, :]
        out_block = torch.zeros((B, H, q_end - q_start, D), device=q.device, dtype=accum_dtype)

        for k_start, k_end in _iter_attention_blocks(N, key_block_size):
            halo_start = max(0, k_start - 1)
            halo_end = min(N, k_end + 1)
            center_start = k_start - halo_start
            center_end = center_start + (k_end - k_start)

            k_halo = k[:, :, halo_start:halo_end, :]
            v_block = v[:, :, k_start:k_end, :]

            scores_halo = torch.matmul(q_block, k_halo.transpose(-2, -1)) * scale
            attn_halo = _dyht_softmax_forward_triton_cast(scores_halo, alpha, gamma, lammba, kernel_size=3)
            attn_block = attn_halo[:, :, :, center_start:center_end].to(v_block.dtype)
            out_block = out_block + torch.matmul(attn_block, v_block).to(accum_dtype)

        out[:, :, q_start:q_end, :] = out_block

    return out.to(q.dtype)


def _dyht_streaming_attention_backward_autograd(
    q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
):
    B, H, N, D = q.shape
    accum_dtype = _streaming_accum_dtype(q.dtype)

    grad_q = torch.zeros_like(q, dtype=accum_dtype)
    grad_k = torch.zeros_like(k, dtype=accum_dtype)
    grad_v = torch.zeros_like(v, dtype=accum_dtype)
    grad_alpha = torch.zeros_like(alpha, dtype=torch.float32)
    grad_gamma = torch.zeros_like(gamma, dtype=torch.float32)
    grad_lammba = torch.zeros_like(lammba, dtype=torch.float32)

    for q_start, q_end in _iter_attention_blocks(N, query_block_size):
        grad_out_block = grad_output[:, :, q_start:q_end, :]

        for k_start, k_end in _iter_attention_blocks(N, key_block_size):
            halo_start = max(0, k_start - 1)
            halo_end = min(N, k_end + 1)
            center_start = k_start - halo_start
            center_end = center_start + (k_end - k_start)

            with torch.enable_grad():
                q_ref = q[:, :, q_start:q_end, :].detach().requires_grad_(True)
                k_ref = k[:, :, halo_start:halo_end, :].detach().requires_grad_(True)
                v_ref = v[:, :, k_start:k_end, :].detach().requires_grad_(True)
                alpha_ref = alpha.detach().requires_grad_(True)
                gamma_ref = gamma.detach().requires_grad_(True)
                lammba_ref = lammba.detach().requires_grad_(True)

                scores_halo = torch.matmul(q_ref, k_ref.transpose(-2, -1)) * scale
                attn_halo = _dyht_softmax_core_eager(
                    scores_halo, alpha_ref, gamma_ref, lammba_ref, kernel_size=3
                )
                attn_block = attn_halo[:, :, :, center_start:center_end]
                out_block = torch.matmul(attn_block, v_ref)

            grads = torch.autograd.grad(
                outputs=out_block,
                inputs=(q_ref, k_ref, v_ref, alpha_ref, gamma_ref, lammba_ref),
                grad_outputs=grad_out_block,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )

            grad_q[:, :, q_start:q_end, :] += grads[0].to(accum_dtype)
            grad_k[:, :, halo_start:halo_end, :] += grads[1].to(accum_dtype)
            grad_v[:, :, k_start:k_end, :] += grads[2].to(accum_dtype)
            grad_alpha += grads[3].float()
            grad_gamma += grads[4].float()
            grad_lammba += grads[5].float()

    return grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba


def _dyht_streaming_attention_backward_cuda(
    q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
):
    _, _, N, _ = q.shape
    grad_q = torch.zeros_like(q)
    grad_k = torch.zeros_like(k)
    grad_v = torch.zeros_like(v)
    grad_alpha = torch.zeros_like(alpha, dtype=torch.float32)
    grad_gamma = torch.zeros_like(gamma, dtype=torch.float32)
    grad_lammba = torch.zeros_like(lammba, dtype=torch.float32)

    scale_t = float(scale)
    for q_start, q_end in _iter_attention_blocks(N, query_block_size):
        q_block = q[:, :, q_start:q_end, :]
        grad_out_block = grad_output[:, :, q_start:q_end, :]

        for k_start, k_end in _iter_attention_blocks(N, key_block_size):
            halo_start = max(0, k_start - 1)
            halo_end = min(N, k_end + 1)
            center_start = k_start - halo_start
            center_end = center_start + (k_end - k_start)

            k_halo = k[:, :, halo_start:halo_end, :]
            v_block = v[:, :, k_start:k_end, :]

            scores_halo = torch.matmul(q_block, k_halo.transpose(-2, -1)) * scale_t
            attn_halo = _dyht_softmax_forward_triton_cast(scores_halo, alpha, gamma, lammba, kernel_size=3)
            attn_block = attn_halo[:, :, :, center_start:center_end]

            grad_attn_block = torch.matmul(grad_out_block, v_block.transpose(-2, -1))
            grad_attn_halo = torch.zeros_like(attn_halo)
            grad_attn_halo[:, :, :, center_start:center_end] = grad_attn_block.to(attn_halo.dtype)

            grad_scores_halo, grad_alpha_tile, grad_gamma_tile, grad_lammba_tile = _dyht_softmax_backward_triton_cast(
                scores_halo, grad_attn_halo, alpha, gamma, lammba, kernel_size=3
            )

            grad_scores_qkv = grad_scores_halo.to(q.dtype)
            grad_q[:, :, q_start:q_end, :] += torch.matmul(grad_scores_qkv, k_halo) * scale_t
            grad_k[:, :, halo_start:halo_end, :] += torch.matmul(
                grad_scores_qkv.transpose(-2, -1),
                q_block,
            ) * scale_t
            grad_v[:, :, k_start:k_end, :] += torch.matmul(
                attn_block.transpose(-2, -1).to(v.dtype),
                grad_out_block,
            )
            grad_alpha += grad_alpha_tile.float()
            grad_gamma += grad_gamma_tile.float()
            grad_lammba += grad_lammba_tile.float()

    return grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba


class DyHTStreamingAttentionFunction(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, alpha, gamma, lammba, scale, query_block_size: int, key_block_size: int):
        if q.is_cuda:
            out = _dyht_streaming_attention_forward_cuda(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size
            )
        else:
            out = _dyht_streaming_attention_forward_eager(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size
            )
        ctx.save_for_backward(q, k, v, alpha, gamma, lammba)
        ctx.scale = scale
        ctx.query_block_size = query_block_size
        ctx.key_block_size = key_block_size
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        q, k, v, alpha, gamma, lammba = ctx.saved_tensors
        scale = ctx.scale
        query_block_size = ctx.query_block_size
        key_block_size = ctx.key_block_size

        grad_output = grad_output.contiguous()
        if q.is_cuda:
            grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba = _dyht_streaming_attention_backward_cuda(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
            )
        else:
            grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba = _dyht_streaming_attention_backward_autograd(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
            )

        return (
            grad_q.to(q.dtype),
            grad_k.to(k.dtype),
            grad_v.to(v.dtype),
            grad_alpha.to(alpha.dtype),
            grad_gamma.to(gamma.dtype),
            grad_lammba.to(lammba.dtype),
            None,
            None,
            None,
        )


def _dyht_streaming_attention_core(q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size):
    return DyHTStreamingAttentionFunction.apply(
        q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size
    )


@triton.jit
def _dyht_flash_attention_forward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    out_ptr,
    alpha_ptr,
    gamma_ptr,
    lambda_ptr,
    H: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    scale: tl.constexpr,
    USE_FP32_SCORES: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_q = tl.program_id(1)
    h = pid_bh % H

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)

    base = pid_bh * N * D
    q = tl.load(
        q_ptr + base + offs_q[:, None] * D + offs_d[None, :],
        mask=(offs_q[:, None] < N) & (offs_d[None, :] < D),
        other=0.0,
    )
    acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

    alpha = tl.load(alpha_ptr + h).to(tl.float32)
    gamma = tl.load(gamma_ptr).to(tl.float32)
    lammba = tl.load(lambda_ptr).to(tl.float32)

    for k_start in tl.range(0, N, BLOCK_K):
        k_center_idx = k_start + offs_k
        k_left_idx = k_center_idx - 1
        k_right_idx = k_center_idx + 1

        k_center = tl.load(
            k_ptr + base + k_center_idx[:, None] * D + offs_d[None, :],
            mask=(k_center_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )
        k_left = tl.load(
            k_ptr + base + k_left_idx[:, None] * D + offs_d[None, :],
            mask=(k_left_idx[:, None] >= 0) & (k_left_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )
        k_right = tl.load(
            k_ptr + base + k_right_idx[:, None] * D + offs_d[None, :],
            mask=(k_right_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )

        score_center = tl.dot(q, tl.trans(k_center), input_precision="ieee") * scale
        score_left = tl.dot(q, tl.trans(k_left), input_precision="ieee") * scale
        score_right = tl.dot(q, tl.trans(k_right), input_precision="ieee") * scale
        if not USE_FP32_SCORES:
            score_center = score_center.to(tl.float16)
            score_left = score_left.to(tl.float16)
            score_right = score_right.to(tl.float16)

        zero = score_center * 0.0
        one = zero + 1.0
        pooled = (
            tl.maximum(score_left, zero)
            + tl.maximum(score_center, zero)
            + tl.maximum(score_right, zero)
        ) / 3.0
        p = tl.minimum(tl.maximum((score_center - lammba * pooled) * alpha, zero), one) * gamma
        p = tl.where((offs_q[:, None] < N) & (k_center_idx[None, :] < N), p, zero)

        v = tl.load(
            v_ptr + base + k_center_idx[:, None] * D + offs_d[None, :],
            mask=(k_center_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )
        if USE_FP32_SCORES:
            acc += tl.dot(p.to(tl.float32), v.to(tl.float32), input_precision="ieee")
        else:
            acc += tl.dot(p.to(tl.float16), v, input_precision="ieee")

    tl.store(
        out_ptr + base + offs_q[:, None] * D + offs_d[None, :],
        acc,
        mask=(offs_q[:, None] < N) & (offs_d[None, :] < D),
    )


def _dyht_flash_attention_forward_cuda(q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size):
    if q.dim() != 4:
        raise ValueError("flash DyHT attention expects q with shape [B, H, N, D]")
    if not q.is_cuda:
        raise ValueError("flash DyHT attention CUDA path requires CUDA input")

    B, H, N, D = q.shape
    if D > 128:
        raise NotImplementedError("flash DyHT attention currently supports head_dim <= 128")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    out = torch.empty_like(q)
    block_d = triton.next_power_of_2(D)
    grid = (B * H, triton.cdiv(N, query_block_size))
    _dyht_flash_attention_forward_kernel[grid](
        q,
        k,
        v,
        out,
        alpha,
        gamma,
        lammba,
        H,
        N,
        D,
        float(scale),
        q.dtype == torch.float32,
        BLOCK_Q=query_block_size,
        BLOCK_K=key_block_size,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    return out, q, k, v


@triton.jit
def _dyht_flash_attention_backward_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    grad_out_ptr,
    grad_q_ptr,
    grad_k_ptr,
    grad_v_ptr,
    alpha_ptr,
    gamma_ptr,
    lambda_ptr,
    grad_alpha_ptr,
    grad_gamma_ptr,
    grad_lambda_ptr,
    H: tl.constexpr,
    N: tl.constexpr,
    D: tl.constexpr,
    scale: tl.constexpr,
    USE_FP32_SCORES: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bh = tl.program_id(0)
    pid_q = tl.program_id(1)
    h = pid_bh % H

    offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
    offs_k = tl.arange(0, BLOCK_K)
    offs_d = tl.arange(0, BLOCK_D)

    base = pid_bh * N * D
    q = tl.load(
        q_ptr + base + offs_q[:, None] * D + offs_d[None, :],
        mask=(offs_q[:, None] < N) & (offs_d[None, :] < D),
        other=0.0,
    )
    grad_out = tl.load(
        grad_out_ptr + base + offs_q[:, None] * D + offs_d[None, :],
        mask=(offs_q[:, None] < N) & (offs_d[None, :] < D),
        other=0.0,
    )
    grad_q_acc = tl.zeros((BLOCK_Q, BLOCK_D), dtype=tl.float32)

    alpha = tl.load(alpha_ptr + h).to(tl.float32)
    gamma = tl.load(gamma_ptr).to(tl.float32)
    lammba = tl.load(lambda_ptr).to(tl.float32)
    inv_three = 1.0 / 3.0

    grad_alpha_acc = tl.zeros((), dtype=tl.float32)
    grad_gamma_acc = tl.zeros((), dtype=tl.float32)
    grad_lambda_acc = tl.zeros((), dtype=tl.float32)

    for k_start in tl.range(0, N, BLOCK_K):
        k_center_idx = k_start + offs_k
        k_left_idx = k_center_idx - 1
        k_right_idx = k_center_idx + 1

        k_center = tl.load(
            k_ptr + base + k_center_idx[:, None] * D + offs_d[None, :],
            mask=(k_center_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )
        k_left = tl.load(
            k_ptr + base + k_left_idx[:, None] * D + offs_d[None, :],
            mask=(k_left_idx[:, None] >= 0) & (k_left_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )
        k_right = tl.load(
            k_ptr + base + k_right_idx[:, None] * D + offs_d[None, :],
            mask=(k_right_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )
        v = tl.load(
            v_ptr + base + k_center_idx[:, None] * D + offs_d[None, :],
            mask=(k_center_idx[:, None] < N) & (offs_d[None, :] < D),
            other=0.0,
        )

        score_center = tl.dot(q, tl.trans(k_center), input_precision="ieee") * scale
        score_left = tl.dot(q, tl.trans(k_left), input_precision="ieee") * scale
        score_right = tl.dot(q, tl.trans(k_right), input_precision="ieee") * scale
        if not USE_FP32_SCORES:
            score_center = score_center.to(tl.float16)
            score_left = score_left.to(tl.float16)
            score_right = score_right.to(tl.float16)

        zero = score_center * 0.0
        one = zero + 1.0
        valid = (offs_q[:, None] < N) & (k_center_idx[None, :] < N)
        relu_left = tl.maximum(score_left, zero)
        relu_center = tl.maximum(score_center, zero)
        relu_right = tl.maximum(score_right, zero)
        pooled = (relu_left + relu_center + relu_right) * inv_three
        base_score = score_center.to(tl.float32) - lammba * pooled.to(tl.float32)
        u = base_score * alpha
        clipped = tl.minimum(tl.maximum(u, 0.0), 1.0)
        p = clipped * gamma
        p = tl.where(valid, p, 0.0)

        if USE_FP32_SCORES:
            grad_p = tl.dot(grad_out.to(tl.float32), tl.trans(v.to(tl.float32)), input_precision="ieee")
        else:
            grad_p = tl.dot(grad_out, tl.trans(v), input_precision="ieee").to(tl.float16)
        grad_p = tl.where(valid, grad_p.to(tl.float32), 0.0)

        clip_mask = (u >= 0.0) & (u <= 1.0) & valid
        du = grad_p * gamma * clip_mask
        grad_base = du * alpha

        grad_alpha_tile = du * base_score
        grad_gamma_tile = grad_p * clipped
        grad_lambda_tile = du * (-alpha * pooled.to(tl.float32))
        grad_alpha_acc += tl.sum(tl.sum(tl.where(valid, grad_alpha_tile, 0.0), axis=0), axis=0)
        grad_gamma_acc += tl.sum(tl.sum(tl.where(valid, grad_gamma_tile, 0.0), axis=0), axis=0)
        grad_lambda_acc += tl.sum(tl.sum(tl.where(valid, grad_lambda_tile, 0.0), axis=0), axis=0)

        grad_score_center = grad_base * (1.0 - lammba * (score_center > zero).to(tl.float32) * inv_three)
        grad_score_left = grad_base * (-lammba * (score_left > zero).to(tl.float32) * inv_three)
        grad_score_right = grad_base * (-lammba * (score_right > zero).to(tl.float32) * inv_three)
        grad_score_center = tl.where(valid, grad_score_center, 0.0)
        grad_score_left = tl.where(valid & (k_left_idx[None, :] >= 0), grad_score_left, 0.0)
        grad_score_right = tl.where(valid & (k_right_idx[None, :] < N), grad_score_right, 0.0)

        if USE_FP32_SCORES:
            grad_score_center_qkv = grad_score_center.to(tl.float32)
            grad_score_left_qkv = grad_score_left.to(tl.float32)
            grad_score_right_qkv = grad_score_right.to(tl.float32)
            p_v = p.to(tl.float32)
            grad_out_v = grad_out.to(tl.float32)
        else:
            grad_score_center_qkv = grad_score_center.to(tl.float16)
            grad_score_left_qkv = grad_score_left.to(tl.float16)
            grad_score_right_qkv = grad_score_right.to(tl.float16)
            p_v = p.to(tl.float16)
            grad_out_v = grad_out

        grad_q_acc += tl.dot(grad_score_center_qkv, k_center, input_precision="ieee") * scale
        grad_q_acc += tl.dot(grad_score_left_qkv, k_left, input_precision="ieee") * scale
        grad_q_acc += tl.dot(grad_score_right_qkv, k_right, input_precision="ieee") * scale

        grad_k_center = tl.dot(tl.trans(grad_score_center_qkv), q, input_precision="ieee") * scale
        grad_k_left = tl.dot(tl.trans(grad_score_left_qkv), q, input_precision="ieee") * scale
        grad_k_right = tl.dot(tl.trans(grad_score_right_qkv), q, input_precision="ieee") * scale
        grad_v = tl.dot(tl.trans(p_v), grad_out_v, input_precision="ieee")

        tl.atomic_add(
            grad_k_ptr + base + k_center_idx[:, None] * D + offs_d[None, :],
            grad_k_center,
            sem="relaxed",
            mask=(k_center_idx[:, None] < N) & (offs_d[None, :] < D),
        )
        tl.atomic_add(
            grad_k_ptr + base + k_left_idx[:, None] * D + offs_d[None, :],
            grad_k_left,
            sem="relaxed",
            mask=(k_left_idx[:, None] >= 0) & (k_left_idx[:, None] < N) & (offs_d[None, :] < D),
        )
        tl.atomic_add(
            grad_k_ptr + base + k_right_idx[:, None] * D + offs_d[None, :],
            grad_k_right,
            sem="relaxed",
            mask=(k_right_idx[:, None] < N) & (offs_d[None, :] < D),
        )
        tl.atomic_add(
            grad_v_ptr + base + k_center_idx[:, None] * D + offs_d[None, :],
            grad_v,
            sem="relaxed",
            mask=(k_center_idx[:, None] < N) & (offs_d[None, :] < D),
        )

    tl.store(
        grad_q_ptr + base + offs_q[:, None] * D + offs_d[None, :],
        grad_q_acc,
        mask=(offs_q[:, None] < N) & (offs_d[None, :] < D),
    )
    tl.atomic_add(grad_alpha_ptr + h, grad_alpha_acc, sem="relaxed")
    tl.atomic_add(grad_gamma_ptr, grad_gamma_acc, sem="relaxed")
    tl.atomic_add(grad_lambda_ptr, grad_lambda_acc, sem="relaxed")


def _dyht_flash_attention_backward_cuda(
    q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
):
    if q.dim() != 4:
        raise ValueError("flash DyHT attention expects q with shape [B, H, N, D]")
    if not q.is_cuda:
        raise ValueError("flash DyHT attention CUDA backward path requires CUDA input")

    B, H, N, D = q.shape
    if D > 128:
        raise NotImplementedError("flash DyHT attention currently supports head_dim <= 128")

    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    grad_output = grad_output.contiguous()
    grad_q = torch.empty_like(q)
    grad_k = torch.zeros_like(k)
    grad_v = torch.zeros_like(v)
    grad_alpha = torch.zeros_like(alpha, dtype=torch.float32)
    grad_gamma = torch.zeros_like(gamma, dtype=torch.float32)
    grad_lammba = torch.zeros_like(lammba, dtype=torch.float32)

    block_q = min(query_block_size, 32)
    block_d = triton.next_power_of_2(D)
    grid = (B * H, triton.cdiv(N, block_q))
    _dyht_flash_attention_backward_kernel[grid](
        q,
        k,
        v,
        grad_output,
        grad_q,
        grad_k,
        grad_v,
        alpha,
        gamma,
        lammba,
        grad_alpha,
        grad_gamma,
        grad_lammba,
        H,
        N,
        D,
        float(scale),
        q.dtype == torch.float32,
        BLOCK_Q=block_q,
        BLOCK_K=key_block_size,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    return grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba


class DyHTFlashAttentionFunction(torch.autograd.Function):
    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx, q, k, v, alpha, gamma, lammba, scale, query_block_size: int, key_block_size: int):
        if q.is_cuda:
            out, q_save, k_save, v_save = _dyht_flash_attention_forward_cuda(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size
            )
        else:
            q_save, k_save, v_save = q.contiguous(), k.contiguous(), v.contiguous()
            out = _dyht_streaming_attention_forward_eager(
                q_save, k_save, v_save, alpha, gamma, lammba, scale, query_block_size, key_block_size
            )

        ctx.save_for_backward(q_save, k_save, v_save, alpha, gamma, lammba)
        ctx.scale = scale
        ctx.query_block_size = query_block_size
        ctx.key_block_size = key_block_size
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output):
        q, k, v, alpha, gamma, lammba = ctx.saved_tensors
        scale = ctx.scale
        query_block_size = ctx.query_block_size
        key_block_size = ctx.key_block_size

        grad_output = grad_output.contiguous()
        if q.is_cuda:
            grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba = _dyht_flash_attention_backward_cuda(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
            )
        else:
            grad_q, grad_k, grad_v, grad_alpha, grad_gamma, grad_lammba = _dyht_streaming_attention_backward_autograd(
                q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size, grad_output
            )

        return (
            grad_q.to(q.dtype),
            grad_k.to(k.dtype),
            grad_v.to(v.dtype),
            grad_alpha.to(alpha.dtype),
            grad_gamma.to(gamma.dtype),
            grad_lammba.to(lammba.dtype),
            None,
            None,
            None,
        )


def _dyht_flash_attention_core(q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size):
    return DyHTFlashAttentionFunction.apply(
        q, k, v, alpha, gamma, lammba, scale, query_block_size, key_block_size
    )


class Attention_no_softmax_streaming(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.,
        proj_drop=0.,
        query_block_size=128,
        key_block_size=64,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5
        self.query_block_size = query_block_size
        self.key_block_size = key_block_size

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.DyHT_Softmax = DyHT_Softmax(H=num_heads)

    def forward(self, x):
        if self.attn_drop.p != 0.0:
            raise NotImplementedError("Attention_no_softmax_streaming currently supports attn_drop=0 only")

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if _should_use_dyht_full_key_fastpath(N, self.query_block_size, self.key_block_size):
            x = _dyht_query_chunk_full_key_attention(
                q,
                k,
                v,
                self.DyHT_Softmax.alpha,
                self.DyHT_Softmax.gamma,
                self.DyHT_Softmax.lammba,
                self.scale,
                self.query_block_size,
            )
        else:
            x = _dyht_streaming_attention_core(
                q,
                k,
                v,
                self.DyHT_Softmax.alpha,
                self.DyHT_Softmax.gamma,
                self.DyHT_Softmax.lammba,
                self.scale,
                self.query_block_size,
                self.key_block_size,
            )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Attention_no_softmax_flash(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.,
        proj_drop=0.,
        query_block_size=128,
        key_block_size=32,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5
        self.query_block_size = query_block_size
        self.key_block_size = key_block_size

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.DyHT_Softmax = DyHT_Softmax(H=num_heads)

    def forward(self, x):
        if self.attn_drop.p != 0.0:
            raise NotImplementedError("Attention_no_softmax_flash currently supports attn_drop=0 only")

        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        x = _dyht_flash_attention_core(
            q,
            k,
            v,
            self.DyHT_Softmax.alpha,
            self.DyHT_Softmax.gamma,
            self.DyHT_Softmax.lammba,
            self.scale,
            self.query_block_size,
            self.key_block_size,
        )
        x = x.transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Attention_no_softmax_reference(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.DyHT_Softmax = DyHT_Softmax(H=num_heads)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn)
        attn = self.DyHT_Softmax.forward_reference(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Attention_no_softmax_triton_reference(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.DyHT_Softmax = DyHT_Softmax(H=num_heads)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn)
        attn = self.DyHT_Softmax.forward_triton(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

class Attention_no_softmax_qkavgpool(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.head_dim = head_dim
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        # self.attn_Relu = nn.ReLU(inplace=True)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        # self.DyHT_Softmax = DyHT_Softmax(H=num_heads)
        self.avgpool_k = nn.AvgPool1d(kernel_size=3, stride=1, padding=1)
        self.k_scale = nn.Parameter(torch.tensor(1.0))


    def forward(self, x):   
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)

        k_low = self.avgpool_k(k.permute(0, 1, 3, 2).reshape(B*self.num_heads*self.head_dim, 1, N))
        k_low = k_low.reshape(B, self.num_heads, self.head_dim, N).permute(0, 1, 3, 2)
        k = k - self.k_scale * k_low

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = self.attn_drop(attn)

        attn = torch.clamp(attn, max=1.0, min=0.0)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x

# class Attention_no_softmax(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.head_dim = head_dim
#         # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
#         self.scale = qk_scale or head_dim ** -0.5

#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.attn_Relu = nn.ReLU(inplace=True)
#         self.proj = nn.Linear(dim, dim)
#         # self.attnBatchnorm = MyBatchNorm1d(dim=dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#         # self.scale_size_v = nn.Parameter(torch.tensor([(2*i+1)*1.0 for i in range(197)], requires_grad=False).unsqueeze(0).unsqueeze(0).unsqueeze(-1)) # 1,1,N,1
#         self.dwc = nn.Conv2d(in_channels=head_dim, out_channels=head_dim, kernel_size=5,
#                         groups=head_dim, padding=5 // 2)
#         # self.positional_encoding = nn.Parameter(torch.zeros(size=(1, self.num_heads, 14 * 14 + 1, head_dim)))

#     def forward(self, x):   
#         B, N, C = x.shape
#         input_detype = x.dtype
#         if input_detype == torch.float16:
#             x = x.to(torch.bfloat16)
#         if self.training and input_detype == torch.float16:
#             with torch.amp.autocast(dtype=torch.bfloat16, device_type='cuda', enabled=True):
#                 qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
#                 q, k, v = qkv[0], qkv[1], qkv[2]    # make torchscript happy (cannot use tensor as tuple)
#                 q = F.relu6(q)
#                 k = F.relu6(k)
#                 # v = torch.clamp(v,min=-6.0,max=6.0)

#                 attn = (q @ k.transpose(-2, -1)).contiguous() * self.scale / ((float(q.shape[-1]))*36)
#                 attn = self.attn_drop(attn)

#                 x = (attn @ v).transpose(1, 2).reshape(B, N, C).contiguous()
#                 classtoken = v[:,:,0,:].unsqueeze(2).contiguous()
#                 feature_map = v[:,:,1:,:].reshape(B*self.num_heads,int(math.sqrt(N-1)),int(math.sqrt(N-1)),self.head_dim).permute(0,3,1,2).contiguous() # B*H,C,N,N
#                 feature_map = torch.cat([classtoken, self.dwc(feature_map).permute(0,2,3,1).reshape(B,self.num_heads,N-1,self.head_dim)],dim=2).transpose(1, 2).reshape(B, N, C).contiguous()
#                 x = x.to(input_detype)
#                 feature_map = feature_map.to(input_detype)
#         else:
#             qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4).contiguous()
#             q, k, v = qkv[0], qkv[1], qkv[2]    # make torchscript happy (cannot use tensor as tuple)
#             q = F.relu6(q)
#             k = F.relu6(k)
#             # v = torch.clamp(v,min=-6.0,max=6.0)

#             attn = (q @ k.transpose(-2, -1)).contiguous() * self.scale / ((float(q.shape[-1]))*36)
#             attn = self.attn_drop(attn)

#             x = (attn @ v).transpose(1, 2).reshape(B, N, C).contiguous()
#             classtoken = v[:,:,0,:].unsqueeze(2).contiguous()
#             feature_map = v[:,:,1:,:].reshape(B*self.num_heads,int(math.sqrt(N-1)),int(math.sqrt(N-1)),self.head_dim).permute(0,3,1,2).contiguous() # B*H,C,N,N
#             feature_map = torch.cat([classtoken, self.dwc(feature_map).permute(0,2,3,1).reshape(B,self.num_heads,N-1,self.head_dim)],dim=2).transpose(1, 2).reshape(B, N, C).contiguous()

#         x = self.proj(x + feature_map)
#         # x = self.proj(x+self.v_proj(F.relu(v.transpose(1, 2).reshape(B, N, C).transpose(1, 2))).transpose(1, 2))
#         x = self.proj_drop(x)
#         return x


# class Attention_no_softmax(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.head_dim = head_dim
#         # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
#         self.scale = qk_scale or head_dim ** -0.5

#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.attn_Relu = nn.ReLU(inplace=True)
#         self.proj = nn.Linear(dim, dim)
#         self.attnBatchnorm = MyBatchNorm1d(dim=197)
#         self.proj_drop = nn.Dropout(proj_drop)
#         self.scale_size_v = nn.Parameter(torch.tensor([(i+1)*1.0 for i in range(197)], requires_grad=False).unsqueeze(0).unsqueeze(0).unsqueeze(-1)) # 1,1,N,1
#         # self.v_proj = nn.Linear(197, 197)

#         # self.dwc = nn.Conv2d(in_channels=head_dim, out_channels=head_dim, kernel_size=5,
#         #                 groups=head_dim, padding=5 // 2)
#         # self.positional_encoding = nn.Parameter(torch.zeros(size=(1, 14 * 14, dim)))

#     def forward(self, x):   
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]   # make torchscript happy (cannot use tensor as tuple)
#         q = F.relu6(q)
#         k = F.relu6(k)
#         # v = F.relu6(v)
#         # print("q,k,v",q.abs().mean(),k.abs().mean(),v.abs().mean())

#         attn = q @ k.transpose(-2, -1) * self.scale / (q.shape[-1]*36)
#         attn = self.attn_drop(attn)
#         attn = (torch.tril(attn) + torch.tril(attn.transpose(-2, -1)))/2

#         x = (attn @ torch.cumsum(v, dim=-2)/self.scale_size_v).transpose(1, 2).reshape(B, N, C)
#         # classtoken = v[:,:,0,:].unsqueeze(2)
#         # feature_map = v[:,:,1:,:].reshape(B*self.num_heads,int(math.sqrt(N-1)),int(math.sqrt(N-1)),self.head_dim).permute(0,3,1,2) # B*H,C,N,N
#         # feature_map = torch.cat([classtoken, self.dwc(feature_map).permute(0,2,3,1).reshape(B,self.num_heads,N-1,self.head_dim)],dim=2).transpose(1, 2).reshape(B, N, C)
#         # x = self.proj(x+feature_map)
#         # x = self.proj(x+self.v_proj(F.relu(v.transpose(1, 2).reshape(B, N, C).transpose(1, 2))).transpose(1, 2))
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x

class MyBatchNorm1d_SS(nn.BatchNorm1d):
    def __init__(self, dim, **kwargs):
        super(MyBatchNorm1d_SS, self).__init__(dim, **kwargs)
        self.spike = False
        self.T = 0
        self.step = 0
        self.momentum = 0.1
        self.eps = 1e-5
        self.t = 0
        
    def reset(self):
        self.t = 0
    
    def forward(self,x):
        # self.training = False
        input_shape = len(x.shape)
        if input_shape == 4:
            B,H,N,C = x.shape
            x = x.reshape(B*H,N,C)
        if input_shape == 2:
            x = x.unsqueeze(1)
        x = x.transpose(1,2)
        # if self.spike:
        #     print("before mybatchnorm1d:",x.reshape(torch.Size([self.T,x.shape[0]//self.T]) + x.shape[1:]).sum(dim=0).abs().mean())
        # else:
        #     print("before mybatchnorm1d:",x.abs().mean())
        self.t = self.t + 1
        if self.t <= self.step:
            x = F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,self.training,self.momentum,self.eps)
        else:
            x = F.batch_norm(x,torch.zeros_like(self.running_mean),self.running_var,self.weight,torch.zeros_like(self.bias),self.training,self.momentum,self.eps)
        # if self.spike:
        #     print("after mybatchnorm1d:",x.reshape(torch.Size([self.T,x.shape[0]//self.T]) + x.shape[1:]).sum(dim=0).abs().mean())
        # else:
        #     print("after mybatchnorm1d:",x.abs().mean())
        x = x.transpose(1,2)
        if input_shape == 2:
            x = x.squeeze(1)
        if input_shape == 4:
            x = x.reshape(B,H,N,C)
        # print("self.running_mean",self.running_mean.abs().mean())
        return x




class MyBatchNorm1d(nn.BatchNorm1d):
    def __init__(self, dim, **kwargs):
        super(MyBatchNorm1d, self).__init__(dim, **kwargs)
        self.spike = False
        self.T = 0
        self.step = 0
        self.momentum = 0.1
        self.eps = 1e-5
    
    def forward(self,x):
        # self.training = False
        input_shape = len(x.shape)
        if input_shape == 4:
            B,H,N,C = x.shape
            x = x.reshape(B*H,N,C)
        if input_shape == 2:
            x = x.unsqueeze(1)
        x = x.transpose(1,2)
        # if self.spike:
        #     print("before mybatchnorm1d:",x.reshape(torch.Size([self.T,x.shape[0]//self.T]) + x.shape[1:]).sum(dim=0).abs().mean())
        # else:
        #     print("before mybatchnorm1d:",x.abs().mean())
        if not self.spike:
            x = F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,self.training,self.momentum,self.eps)
        else:
            Fd = x.shape[0]
            if self.step >= self.T:
                x = F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,False,self.momentum,self.eps)
            else:
                x = torch.cat([F.batch_norm(x[:int(Fd*(self.step/self.T))],self.running_mean,self.running_var,self.weight,self.bias,False,self.momentum,self.eps), \
                            F.batch_norm(x[int(Fd*(self.step/self.T)):],torch.zeros_like(self.running_mean),self.running_var,self.weight,torch.zeros_like(self.bias),False,self.momentum,self.eps)])
        # if self.spike:
        #     print("after mybatchnorm1d:",x.reshape(torch.Size([self.T,x.shape[0]//self.T]) + x.shape[1:]).sum(dim=0).abs().mean())
        # else:
        #     print("after mybatchnorm1d:",x.abs().mean())
        x = x.transpose(1,2)
        if input_shape == 2:
            x = x.squeeze(1)
        if input_shape == 4:
            x = x.reshape(B,H,N,C)
        # print("self.running_mean",self.running_mean.abs().mean())
        return x


class LN2BNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super(LN2BNorm,self).__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.ones(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))
        self.Eta = nn.Parameter(torch.tensor(0.5))
        self.register_buffer("running_mean",torch.zeros(self.dim))
        self.register_buffer("running_var",torch.ones(self.dim))
        self.Lambda = 1.0
        self.momentum = 0.1
        self.eps = eps
        
    def forward(self,x):
        out_LN = F.layer_norm(x, (self.dim,), self.weight, self.bias)
        out_Identity = x + 0.0
        input_shape = len(x.shape)
        if input_shape == 4:
            B,H,N,C = x.shape
            x = x.reshape(B*H,N,C)
        if input_shape == 2:
            x = x.unsqueeze(1)
        x = x.transpose(1,2)
        out_BN = F.batch_norm(x,self.running_mean,self.running_var,self.weight,self.bias,self.training,self.momentum,self.eps)
        out_BN = out_BN.transpose(1,2)
        if input_shape == 2:
            out_BN = out_BN.squeeze(1)
        if input_shape == 4:
            out_BN = out_BN.reshape(B,H,N,C)
        return out_LN*self.Lambda + out_BN*(1 - self.Lambda)
        
@_optional_torch_compile(backend="inductor")
def _dyht_softmax_core_mlp(x, alpha, gamma, lammba, kernel_size: int = 3):
    # 将一维参数 view 成 (1, H, 1, 1) 的形状，利用广播机制直接与 (B, H, N, N) 对齐
    lammba_view = lammba.view(1, 1, -1)
    alpha_view = alpha.view(1, 1, -1)
    
    # 计算局部均值
    B, L, C = x.shape
    x_low = F.avg_pool1d(F.relu(x.view(B, L, C)), kernel_size=kernel_size, padding=1, stride=1).view(B, L, C) * lammba_view

    # 核心高通滤波与激活计算 (全程保持显存连续)
    out = x - x_low
    out = torch.clip(out * alpha_view, 0.0, 1.0) * gamma
    
    return out


class DyHT_Softmax_MLP(nn.Module):
    def __init__(self, H, init_alpha=1.0):
        super().__init__()
        self.dim = H
        self.alpha_init_value = float(init_alpha)
        self.kernel_size = 3
        
        # 优化 2：避免 torch.tensor(torch.ones()) 这种冗余且容易报警告的初始化写法
        self.alpha = nn.Parameter(torch.full((H,), self.alpha_init_value))
        self.gamma = nn.Parameter(torch.ones(1))
        self.lammba = nn.Parameter(torch.ones(1), requires_grad=True)

    def reset_parameters(self):
        # 优化 3：使用原生的 inplace 填充方法
        nn.init.constant_(self.alpha, self.alpha_init_value)
        nn.init.constant_(self.gamma, 1.0)
        nn.init.constant_(self.lammba, 1.0)

    def extra_repr(self):
        # 打印标量或形状，避免打印完整 tensor 导致 log 极其冗长
        return f"DyHT_Softmax_MLP(dim={self.dim}, alpha_init={self.alpha_init_value}, gamma={self.gamma.item():.4f}, lammba={self.lammba.mean().item():.4f})"

    def forward(self, x):
        # x 的期望形状为 (B, H, N, N)
        # 直接调用编译好的纯函数
        return _dyht_softmax_core_mlp(x, self.alpha, self.gamma, self.lammba, self.kernel_size)

        
        
class MLP_BN(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, norm_layer=MyBatchNorm1d, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        drop_probs = to_2tuple(drop)

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop_probs[1])
        self.name = "MLP"

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class MLP_Avgpool(nn.Module):
    """ MLP as used in Vision Transformer, MLP-Mixer and related networks
    """
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, norm_layer=MyBatchNorm1d, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        drop_probs = to_2tuple(drop)

        self.fc1 = nn.Linear(in_features, hidden_features)
        # self.act = act_layer()
        self.act = DyHT_Softmax_MLP(H=hidden_features)
        self.drop1 = nn.Dropout(drop_probs[0])
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop_probs[1])
        self.name = "MLP"

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class MyBachNorm(nn.Module):
    def __init__(self,bn,T):
        super(MyBachNorm,self).__init__()
        # bn.bias.data = bn.bias/T
        # bn.running_mean = bn.running_mean/T
        self.bn = bn
        self.T = T
        self.t = 0
    
    def forward(self,x):
        self.bn.eval()
        if self.t == 0:
            self.bn.train()
        self.t = self.t + 1
        if self.t == self.T:
            self.t = 0
        x = self.bn(x)
        return x
    

class PatchEmbedConv(nn.Module):
    """ 2D Image to Patch Embedding
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768, norm_layer=None, flatten=True):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten
        self.embed_dim = embed_dim

        # self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        self.proj_conv = nn.Conv2d(in_chans, embed_dim // 2, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj_bn = norm_layer(embed_dim // 2)
        self.proj_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj_ReLU = nn.ReLU(inplace=True)

        self.proj1_conv = nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj1_bn = norm_layer(embed_dim)
        self.proj1_maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj1_ReLU = nn.ReLU(inplace=True)

        self.proj2_conv = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj2_bn = norm_layer(embed_dim)

        self.proj_res_conv = nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=1, stride=2, padding=0, bias=False)
        self.proj_res_bn = norm_layer(embed_dim)
        self.proj_res_ReLU = nn.ReLU(inplace=True)

        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

    def forward(self, x):
        B, C, H, W = x.shape
        _assert(H == self.img_size[0], f"Input image height ({H}) doesn't match model ({self.img_size[0]}).")
        _assert(W == self.img_size[1], f"Input image width ({W}) doesn't match model ({self.img_size[1]}).")

        x = self.proj_conv(x).reshape(B, self.embed_dim//2, H * W).transpose(1,2).contiguous()
        x = self.proj_bn(x).transpose(1,2).reshape(B, self.embed_dim//2, H, W).contiguous()
        x = self.proj_maxpool(x)
        x = self.proj_ReLU(x)
        
        x_feat = x + 0.0
        x = self.proj1_conv(x).reshape(B, self.embed_dim, (H//2) * (W//2)).transpose(1,2).contiguous()
        x = self.proj1_bn(x).transpose(1,2).reshape(B, self.embed_dim, H//2, W//2).contiguous()
        x = self.proj1_maxpool(x)
        x = self.proj1_ReLU(x)

        x = self.proj2_conv(x).reshape(B, self.embed_dim, (H//4) * (W//4)).transpose(1,2).contiguous()
        x = self.proj2_bn(x).transpose(1,2).reshape(B, self.embed_dim, H//4, W//4).contiguous()

        x_feat = self.proj_res_conv(x_feat).reshape(B, self.embed_dim, (H//4) * (W//4)).transpose(1,2).contiguous()
        x_feat = self.proj_res_bn(x_feat).transpose(1,2).reshape(B, self.embed_dim, H//4, W//4).contiguous()

        x = self.proj_res_ReLU(x + x_feat)    
    
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC

        x = self.norm(x)
        return x

class PatchMergingConv(nn.Module):
    r""" Patch Merging Layer.

    Args:
        input_resolution (tuple[int]): Resolution of input feature.
        dim (int): Number of input channels.
        norm_layer (nn.Module, optional): Normalization layer.  Default: nn.LayerNorm
    """

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm): 
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.proj1_conv = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj1_bn = norm_layer(dim)
        self.proj1_maxpool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1, dilation=1, ceil_mode=False)
        self.proj1_ReLU = nn.ReLU(inplace=True)

        self.proj2_conv = nn.Conv2d(dim, 2*dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.proj2_bn = norm_layer(2*dim)

        self.proj_res_conv = nn.Conv2d(dim, 2*dim, kernel_size=1, stride=2, padding=0, bias=False)
        self.proj_res_bn = norm_layer(2*dim)
        self.proj_res_ReLU = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        _assert(L == H * W, "input feature has wrong size")
        _assert(H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even.")

        x = x.view(B, H, W, C).permute(0, 3, 1, 2).contiguous()  # B C H W
        x_feat = x + 0.0

        x = self.proj1_conv(x).reshape(B, C, H * W).transpose(1,2).contiguous()
        x = self.proj1_bn(x).transpose(1,2).reshape(B, C, H, W).contiguous()
        x = self.proj1_maxpool(x)
        x = self.proj1_ReLU(x)

        x = self.proj2_conv(x).reshape(B, 2*C, (H//2) * (W//2)).transpose(1,2).contiguous()
        x = self.proj2_bn(x).transpose(1,2).reshape(B, 2*C, H//2, W//2).contiguous()

        x_feat = self.proj_res_conv(x_feat).reshape(B, 2*C, (H//2) * (W//2)).transpose(1,2).contiguous()
        x_feat = self.proj_res_bn(x_feat).transpose(1,2).reshape(B, 2*C, H//2, W//2).contiguous()

        x = self.proj_res_ReLU(x_feat + x)
        return x.reshape(B, 2*C, (H//2) * (W//2)).transpose(1,2).contiguous()

class MyLayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.dim = dim
        self.weight = nn.Parameter(torch.zeros(self.dim))
        self.bias = nn.Parameter(torch.zeros(self.dim))
        nn.init.constant_(self.weight, 1.)
        nn.init.constant_(self.bias, 0.)
        self.running_mean = None
        self.running_var = None
        self.momentum = 0.9
        self.eps = 1e-6
    
    def forward(self,x):        
        if self.training:
            if self.running_mean is None:
                self.running_mean = nn.Parameter((1-self.momentum) * x.mean([-1], keepdim=True),requires_grad=False)
                self.running_var = nn.Parameter((1-self.momentum) * x.var([-1], keepdim=True),requires_grad=False)
            else:
                self.running_mean.data = (1-self.momentum) * x.mean([-1], keepdim=True) + self.momentum * self.running_mean # mean: [1, max_len, 1]
                self.running_var.data = (1-self.momentum) * x.var([-1], keepdim=True) + self.momentum * self.running_var # std: [1, max_len, 1]
            return self.weight * (x - self.running_mean) / (self.running_var + self.eps) + self.bias
        else:
            # if self.running_mean is None:
            self.running_mean = nn.Parameter(x.mean([-1], keepdim=True),requires_grad=False)
            self.running_var = nn.Parameter(x.var([-1], keepdim=True),requires_grad=False)
            running_mean = self.running_mean
            running_var = self.running_var
            return self.weight * (x) / (running_var + self.eps).sqrt() + self.bias    
        # 注意这里也在最后一个维度发生了广播

def save_input_for_bin_snn_5dim(input,dir,name):
    T,B,L1,L2,N = input.shape
    has_spike = torch.abs(input).sum()
    assert has_spike != 0, "some errors in input, all the element are 0!!!"
    local_rank = torch.distributed.get_rank()
    if local_rank == 0:
        torch.save(input,f'{dir}/act_{name}_T={T}_B={B}_L1={L1}_L2={L2}_N={N}.pth')

    
def save_input_for_bin_snn_4dim(input,dir,name):
    T,B,L,N = input.shape
    has_spike = torch.abs(input).sum()
    assert has_spike != 0, "some errors in input, all the element are 0!!!"
    local_rank = torch.distributed.get_rank()
    if local_rank == 0:
        torch.save(input,f'{dir}/act_{name}_T={T}_B={B}_L={L}_N={N}.pth')
    
def save_fc_input_for_bin_snn(input,dir,name):
    T,B,N = input.shape
    has_spike = torch.abs(input).sum()
    assert has_spike != 0, "some errors in input, all the element are 0!!!"
    local_rank = torch.distributed.get_rank()
    if local_rank == 0:
        torch.save(input,f'{dir}/act_{name}_T={T}_B={B}_N={N}.pth')
