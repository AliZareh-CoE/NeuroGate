"""Production training script for NeuroGate neural signal translation.

Clean version containing only the validated components from LOSO:
- Single-direction (forward only) L1 loss
- AdamW optimizer with cosine warmup schedule
- SpectroTemporal auto-conditioning
- Noise augmentation
- FSDP/DDP distributed training support
- Early stopping with checkpoint save/load

Usage:
    # Single GPU
    python -m production.train --dataset olfactory --epochs 80

    # Distributed training with FSDP
    torchrun --nproc_per_node=4 -m production.train --dataset olfactory --fsdp
"""
from __future__ import annotations

import argparse
import faulthandler
import functools
import math
import multiprocessing
import os
import sys
import warnings
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm

# FSDP imports
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    FullStateDictConfig,
    StateDictType,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy

# Suppress FSDP warnings
warnings.filterwarnings("ignore", message=".*Both mixed precision and an auto_wrap_policy.*")
warnings.filterwarnings("ignore", message=".*FSDP.state_dict_type.*deprecated.*")
warnings.filterwarnings("ignore", message=".*barrier.*using the device under current context.*")
warnings.filterwarnings("ignore", message=".*will be wrapped as separate FSDP.*")
warnings.filterwarnings("ignore", category=UserWarning, module="torch.distributed")

faulthandler.enable()

from .model import NeuroGate, SpectroTemporalEncoder, NoiseAugmentor, SAMPLING_RATE_HZ

# =============================================================================
# Constants
# =============================================================================
GRAD_CLIP = 5.0


# =============================================================================
# Distributed Utilities
# =============================================================================

def dist_init_if_needed() -> None:
    """Initialize distributed training if running with torchrun."""
    if dist.is_available() and not dist.is_initialized() and "RANK" in os.environ:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, timeout=timedelta(seconds=1800))


def get_rank() -> int:
    return dist.get_rank() if dist.is_available() and dist.is_initialized() else 0


def get_world_size() -> int:
    return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1


def is_primary() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        if torch.cuda.is_available():
            dist.barrier(device_ids=[torch.cuda.current_device()])
        else:
            dist.barrier()


def sync_gradients_manual(model: nn.Module) -> None:
    """Manually synchronize gradients across all ranks using all_reduce."""
    if not (dist.is_available() and dist.is_initialized()):
        return
    world_size = dist.get_world_size()
    if world_size == 1:
        return
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad.div_(world_size)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    rank = get_rank()
    effective = seed + rank
    np.random.seed(effective)
    torch.manual_seed(effective)
    torch.cuda.manual_seed_all(effective)
    torch.backends.cudnn.benchmark = True


# =============================================================================
# Normalization
# =============================================================================

def per_channel_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply per-channel z-score normalization.

    Args:
        x: Input tensor [batch, channels, time]
        eps: Numerical stability constant

    Returns:
        Normalized tensor with ~zero mean and ~unit variance per channel.
    """
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True).clamp(min=eps)
    return (x - mean) / std


# =============================================================================
# FSDP Configuration
# =============================================================================

def check_bf16_support() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return torch.cuda.is_bf16_supported()
    except Exception:
        return False


def get_fsdp_config(cpu_offload: bool = False, sharding_strategy: str = "full", num_gpus: int = 1) -> Dict[str, Any]:
    """Get FSDP configuration."""
    if check_bf16_support():
        mixed_precision = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    elif torch.cuda.is_available():
        mixed_precision = MixedPrecision(
            param_dtype=torch.float16,
            reduce_dtype=torch.float16,
            buffer_dtype=torch.float16,
        )
    else:
        mixed_precision = None

    strategy_map = {
        "full": ShardingStrategy.FULL_SHARD,
        "grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    strategy = strategy_map.get(sharding_strategy, ShardingStrategy.FULL_SHARD)
    limit_all_gathers = num_gpus < 8

    config = {
        "sharding_strategy": strategy,
        "mixed_precision": mixed_precision,
        "backward_prefetch": BackwardPrefetch.BACKWARD_PRE,
        "forward_prefetch": True,
        "limit_all_gathers": limit_all_gathers,
        "use_orig_params": True,
    }
    if cpu_offload:
        config["cpu_offload"] = CPUOffload(offload_params=True)
    return config


def wrap_model_fsdp(
    model: nn.Module,
    device_id: int,
    use_fsdp: bool = True,
    cpu_offload: bool = False,
    sharding_strategy: str = "full",
) -> nn.Module:
    """Wrap model with FSDP for distributed training."""
    device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"

    if not use_fsdp or not dist.is_initialized():
        model = model.to(device)
        return model

    model = model.to(device)
    num_gpus = get_world_size()
    fsdp_config = get_fsdp_config(
        cpu_offload=cpu_offload,
        sharding_strategy=sharding_strategy,
        num_gpus=num_gpus,
    )

    auto_wrap_policy = functools.partial(size_based_auto_wrap_policy, min_num_params=1_000_000)

    fsdp_kwargs = {
        "auto_wrap_policy": auto_wrap_policy,
        "sharding_strategy": fsdp_config["sharding_strategy"],
        "mixed_precision": fsdp_config["mixed_precision"],
        "backward_prefetch": fsdp_config["backward_prefetch"],
        "forward_prefetch": fsdp_config.get("forward_prefetch", True),
        "limit_all_gathers": fsdp_config["limit_all_gathers"],
        "use_orig_params": fsdp_config["use_orig_params"],
        "device_id": device_id,
        "sync_module_states": True,
    }

    if "cpu_offload" in fsdp_config:
        fsdp_kwargs["cpu_offload"] = fsdp_config["cpu_offload"]

    return FSDP(model, **fsdp_kwargs)


# =============================================================================
# Checkpoint Save / Load
# =============================================================================

def _safe_torch_save(checkpoint: Dict[str, Any], path: Path) -> None:
    """Atomically save a checkpoint using a temp file + rename."""
    temp_path = path.with_suffix('.tmp')
    try:
        torch.save(checkpoint, temp_path)
        temp_path.rename(path)
    except (OSError, RuntimeError) as e:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        print(f"WARNING: Checkpoint save failed ({e}). "
              f"Training continues — previous best checkpoint (if any) is intact.",
              flush=True)


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    path: Path,
    is_fsdp: bool = False,
    config: Optional[Dict[str, Any]] = None,
    data: Optional[Dict[str, Any]] = None,
    cond_encoder: Optional[nn.Module] = None,
) -> None:
    """Save checkpoint with FSDP support."""
    if is_fsdp and isinstance(model, FSDP):
        model.train()
        checkpoint = {
            "epoch": epoch,
            "optimizer": optimizer.state_dict(),
            "cond_mode": config.get("cond_mode", "unknown") if config else "unknown",
        }

        if config is not None:
            checkpoint["config"] = config

        if cond_encoder is not None:
            checkpoint["cond_encoder"] = cond_encoder.state_dict()

        if data is not None:
            split_info = {}
            if "split_info" in data:
                split_info = data["split_info"].copy()
            for key in ("val_idx", "test_idx", "train_idx"):
                if key in data:
                    split_info[key] = data[key].tolist() if hasattr(data[key], 'tolist') else list(data[key])
            checkpoint["split_info"] = split_info

        with torch.inference_mode(False):
            with FSDP.state_dict_type(
                model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
            ):
                checkpoint["model"] = model.state_dict()

        if is_primary():
            _safe_torch_save(checkpoint, path)
    else:
        if is_primary():
            state_dict = model.module.state_dict() if hasattr(model, 'module') else model.state_dict()
            checkpoint = {
                "epoch": epoch,
                "model": state_dict,
                "optimizer": optimizer.state_dict(),
                "cond_mode": config.get("cond_mode", "unknown") if config else "unknown",
            }

            if config is not None:
                checkpoint["config"] = config

            if cond_encoder is not None:
                checkpoint["cond_encoder"] = cond_encoder.state_dict()

            if data is not None:
                split_info = {}
                if "split_info" in data:
                    split_info = data["split_info"].copy()
                for key in ("val_idx", "test_idx", "train_idx"):
                    if key in data:
                        split_info[key] = data[key].tolist() if hasattr(data[key], 'tolist') else list(data[key])
                checkpoint["split_info"] = split_info

            _safe_torch_save(checkpoint, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    expected_cond_mode: Optional[str] = None,
    cond_encoder: Optional[nn.Module] = None,
) -> str:
    """Load checkpoint.

    Args:
        path: Path to checkpoint file
        model: Model to load weights into
        expected_cond_mode: If provided, validate checkpoint cond_mode matches.
        cond_encoder: If provided, load cond_encoder weights from checkpoint.

    Returns:
        cond_mode from checkpoint
    """
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    checkpoint_cond_mode = checkpoint.get("cond_mode", "unknown")
    if is_primary():
        print(f"  Checkpoint cond_mode: {checkpoint_cond_mode}")

    if expected_cond_mode is not None and checkpoint_cond_mode != "unknown":
        if checkpoint_cond_mode != expected_cond_mode:
            raise ValueError(
                f"Checkpoint cond_mode mismatch! "
                f"Checkpoint: {checkpoint_cond_mode}, Expected: {expected_cond_mode}"
            )

    if isinstance(model, FSDP):
        with torch.inference_mode(False):
            with FSDP.state_dict_type(
                model,
                StateDictType.FULL_STATE_DICT,
                FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
            ):
                model.load_state_dict(checkpoint["model"])
    else:
        if hasattr(model, 'module'):
            model.module.load_state_dict(checkpoint["model"])
        else:
            model.load_state_dict(checkpoint["model"])

    if cond_encoder is not None and "cond_encoder" in checkpoint:
        cond_encoder.load_state_dict(checkpoint["cond_encoder"])
        if is_primary():
            print(f"  Loaded cond_encoder weights from checkpoint")
    elif cond_encoder is not None:
        if is_primary():
            print(f"  WARNING: No cond_encoder weights in checkpoint (using random init)")

    return checkpoint_cond_mode


# =============================================================================
# Evaluation
# =============================================================================

def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    config: Optional[Dict[str, Any]] = None,
    cond_encoder: Optional[nn.Module] = None,
    sampling_rate: int = SAMPLING_RATE_HZ,
) -> Dict[str, float]:
    """Evaluate model on a dataloader.

    Computes core metrics: MSE, MAE, pooled Pearson R, pooled R-squared.

    Args:
        model: Trained model
        loader: Validation/test dataloader
        device: Compute device
        config: Training config dict
        cond_encoder: Optional conditioning encoder
        sampling_rate: Sampling rate for the dataset

    Returns:
        Dictionary of evaluation metrics
    """
    from .data import crop_to_target_torch

    model.eval()
    if cond_encoder is not None:
        cond_encoder.eval()

    # Accumulators for pooled metrics
    pooled_n = 0
    pooled_sum_target = 0.0
    pooled_sum_target_sq = 0.0
    pooled_sum_pred = 0.0
    pooled_sum_pred_sq = 0.0
    pooled_sum_pred_target = 0.0
    pooled_sum_squared_error = 0.0
    pooled_sum_abs_error = 0.0

    mse_list, mae_list, corr_list, r2_list = [], [], [], []

    use_bf16 = config.get("fsdp_bf16", False) if config else False
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                ob, pcx, odor, session_ids_batch = batch
            else:
                ob, pcx, odor = batch
                session_ids_batch = odor

            ob = ob.to(device, dtype=compute_dtype, non_blocking=True)
            pcx = pcx.to(device, dtype=compute_dtype, non_blocking=True)
            odor = odor.to(device, non_blocking=True)

            pcx = per_channel_normalize(pcx)

            # Compute conditioning embedding
            cond_emb = None
            if cond_encoder is not None:
                cond_emb = cond_encoder(ob)

            # Forward pass
            if cond_emb is not None:
                pred = model(ob, cond_emb=cond_emb)
            else:
                pred = model(ob, odor)

            pred_c = crop_to_target_torch(pred)
            pcx_c = crop_to_target_torch(pcx)

            with torch.amp.autocast(device_type='cuda', enabled=False):
                pred_f32 = pred_c.float()
                pcx_f32 = pcx_c.float()

                # Per-batch metrics
                batch_mse = F.mse_loss(pred_f32, pcx_f32).item()
                batch_mae = F.l1_loss(pred_f32, pcx_f32).item()
                mse_list.append(batch_mse)
                mae_list.append(batch_mae)

                # Pearson correlation (batch-level)
                pred_flat_b = pred_f32.flatten()
                target_flat_b = pcx_f32.flatten()
                pred_centered = pred_flat_b - pred_flat_b.mean()
                target_centered = target_flat_b - target_flat_b.mean()
                corr_num = (pred_centered * target_centered).sum()
                corr_den = pred_centered.norm() * target_centered.norm()
                batch_corr = (corr_num / corr_den.clamp(min=1e-8)).item()
                corr_list.append(batch_corr)

                # R² (batch-level)
                ss_res = ((pred_f32 - pcx_f32) ** 2).sum().item()
                ss_tot_b = ((pcx_f32 - pcx_f32.mean()) ** 2).sum().item()
                batch_r2 = 1.0 - ss_res / max(ss_tot_b, 1e-12)
                r2_list.append(batch_r2)

                # Accumulate statistics for TRUE POOLED metrics
                pred_flat = pred_f32.flatten()
                target_flat = pcx_f32.flatten()
                n = pred_flat.numel()

                pooled_n += n
                pooled_sum_target += target_flat.sum().item()
                pooled_sum_target_sq += (target_flat ** 2).sum().item()
                pooled_sum_pred += pred_flat.sum().item()
                pooled_sum_pred_sq += (pred_flat ** 2).sum().item()
                pooled_sum_pred_target += (pred_flat * target_flat).sum().item()
                pooled_sum_squared_error += ((pred_flat - target_flat) ** 2).sum().item()
                pooled_sum_abs_error += (pred_flat - target_flat).abs().sum().item()

    if not mse_list:
        return {"mse": 0.0, "mae": 0.0, "corr": 0.0, "r2": 0.0}

    # Aggregate across GPUs for distributed training
    if dist.is_initialized():
        stats_tensor = torch.tensor([
            pooled_n, pooled_sum_target, pooled_sum_target_sq,
            pooled_sum_pred, pooled_sum_pred_sq, pooled_sum_pred_target,
            pooled_sum_squared_error, pooled_sum_abs_error,
        ], dtype=torch.float64, device=device)
        dist.all_reduce(stats_tensor, op=dist.ReduceOp.SUM)
        (pooled_n, pooled_sum_target, pooled_sum_target_sq,
         pooled_sum_pred, pooled_sum_pred_sq, pooled_sum_pred_target,
         pooled_sum_squared_error, pooled_sum_abs_error) = [s.item() for s in stats_tensor]

    # Compute true pooled metrics
    if pooled_n > 0:
        pooled_mse = pooled_sum_squared_error / pooled_n
        pooled_mae = pooled_sum_abs_error / pooled_n

        target_mean = pooled_sum_target / pooled_n
        ss_tot = pooled_sum_target_sq - (pooled_sum_target ** 2) / pooled_n
        ss_res = pooled_sum_squared_error
        pooled_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0

        pred_mean = pooled_sum_pred / pooled_n
        cov_xy = pooled_sum_pred_target / pooled_n - pred_mean * target_mean
        var_pred = pooled_sum_pred_sq / pooled_n - pred_mean ** 2
        var_target = pooled_sum_target_sq / pooled_n - target_mean ** 2
        if var_pred > 1e-12 and var_target > 1e-12:
            pooled_corr = cov_xy / (np.sqrt(var_pred) * np.sqrt(var_target))
            pooled_corr = max(-1.0, min(1.0, pooled_corr))
        else:
            pooled_corr = 0.0
    else:
        pooled_mse, pooled_mae, pooled_r2, pooled_corr = 0.0, 0.0, 0.0, 0.0

    results = {
        "mse": float(pooled_mse),
        "mae": float(pooled_mae),
        "corr": float(pooled_corr),
        "r2": float(pooled_r2),
        "corr_batch_avg": float(np.mean(corr_list)),
        "r2_batch_avg": float(np.mean(r2_list)),
    }

    # Composite validation loss (for early stopping)
    if config is not None:
        w_l1 = config.get("weight_l1", 1.0)
        results["loss"] = w_l1 * results["mae"]

    return results


# =============================================================================
# Training Epoch
# =============================================================================

def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    config: Dict[str, Any],
    epoch: int = 0,
    num_epochs: int = 0,
    cond_encoder: Optional[nn.Module] = None,
    noise_augmentor: Optional[NoiseAugmentor] = None,
) -> Dict[str, float]:
    """Train one epoch.

    Forward-direction only with L1 loss, noise augmentation, and gradient clipping.
    """
    from .data import crop_to_target_torch

    model.train()
    if cond_encoder is not None:
        cond_encoder.train()

    total_loss = torch.tensor(0.0, device=device)
    loss_components = defaultdict(lambda: torch.tensor(0.0, device=device))
    optimizer.zero_grad(set_to_none=True)

    # Pre-fetch first batch
    import itertools
    _warmup_iter = iter(loader)
    try:
        _first_batch = next(_warmup_iter)
        loader_iter = itertools.chain([_first_batch], _warmup_iter)
    except StopIteration:
        if is_primary():
            print(f"Warning: Empty dataloader on this rank")
        loader_iter = iter([])

    use_bf16 = config.get("fsdp_bf16", False)
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float32

    quiet_mode = config.get("quiet", False)
    pbar = tqdm(
        loader_iter,
        desc=f"Epoch {epoch}/{num_epochs}",
        leave=True,
        position=0,
        ncols=100,
        disable=quiet_mode or not is_primary(),
        file=sys.stdout,
        total=len(loader),
    )

    for batch_idx, batch in enumerate(pbar):
        if len(batch) == 4:
            ob, pcx, odor, session_ids_batch = batch
        else:
            ob, pcx, odor = batch
            session_ids_batch = odor

        ob = ob.to(device, dtype=compute_dtype, non_blocking=True)
        pcx = pcx.to(device, dtype=compute_dtype, non_blocking=True)
        odor = odor.to(device, non_blocking=True)

        # Noise augmentation
        if noise_augmentor is not None:
            ob = noise_augmentor(ob)

        # Normalize target
        pcx = per_channel_normalize(pcx)

        # Compute conditioning embedding
        cond_emb = None
        if cond_encoder is not None:
            cond_encoder_training = cond_encoder.training
            cond_encoder.eval()  # Prevent BatchNorm running stats updates
            cond_emb = cond_encoder(ob)
            if cond_encoder_training:
                cond_encoder.train()

        # Forward pass
        if cond_emb is not None:
            pred_raw = model(ob, cond_emb=cond_emb)
        else:
            pred_raw = model(ob, odor)

        pred_raw_c = crop_to_target_torch(pred_raw)
        pcx_c = crop_to_target_torch(pcx)

        # L1 loss
        recon_loss = config["weight_l1"] * F.l1_loss(pred_raw_c, pcx_c)
        loss = recon_loss
        loss_components["l1_fwd"] = loss_components["l1_fwd"] + recon_loss.detach()

        # NaN detection
        if torch.isnan(loss) or torch.isinf(loss):
            raise ValueError(f"NaN/Inf loss at epoch {epoch}, batch {batch_idx}. Training aborted.")

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        if cond_encoder is not None:
            torch.nn.utils.clip_grad_norm_(cond_encoder.parameters(), GRAD_CLIP)
            sync_gradients_manual(cond_encoder)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss = total_loss + loss.detach()

    pbar.close()
    sys.stdout.flush()

    n_batches = len(loader)
    if n_batches == 0:
        return {"loss": 0.0, **{k: 0.0 for k in loss_components.keys()}}
    total_loss_val = total_loss.item() / n_batches
    return {
        "loss": total_loss_val,
        **{k: v.item() / n_batches for k, v in loss_components.items()},
    }


# =============================================================================
# Model Creation Helper
# =============================================================================

def create_model(config: Dict[str, Any]) -> Tuple[NeuroGate, Optional[SpectroTemporalEncoder]]:
    """Create model and conditioning encoder from config.

    Args:
        config: Training configuration dict

    Returns:
        Tuple of (model, cond_encoder) where cond_encoder may be None
    """
    in_channels = config.get("in_channels", 32)
    out_channels = config.get("out_channels", 32)
    n_odors = config.get("n_odors", 7)

    model = NeuroGate(
        in_channels=in_channels,
        out_channels=out_channels,
        base=config.get("base_channels", 256),
        n_odors=n_odors,
        emb_dim=config.get("emb_dim", 128),
        dropout=config.get("dropout", 0.0),
        attention_type="none",
        cond_mode=config.get("cond_mode", "cross_attn_gated"),
        n_downsample=config.get("n_downsample", 2),
        conv_type="modern",
        use_se=True,
        conv_kernel_size=config.get("conv_kernel_size", 7),
        dilations=config.get("conv_dilations", (1, 4, 16, 32)),
        use_adaptive_scaling=config.get("use_adaptive_scaling", True),
        activation=config.get("activation", "gelu"),
        n_heads=config.get("n_heads", 4),
        skip_type=config.get("skip_type", "add"),
        sampling_rate=config.get("sampling_rate", SAMPLING_RATE_HZ),
    )

    # Create conditioning encoder
    cond_encoder = None
    cond_source = config.get("conditioning_source", "spectro_temporal")
    cond_mode = config.get("cond_mode", "cross_attn_gated")

    if cond_source == "spectro_temporal" and cond_mode != "none":
        cond_encoder = SpectroTemporalEncoder(
            in_channels=in_channels,
            emb_dim=config.get("emb_dim", 128),
        )

    return model, cond_encoder


# =============================================================================
# Main Training Function
# =============================================================================

def train(
    config: Dict[str, Any],
    data: Dict[str, Any],
    use_fsdp: bool = False,
    fsdp_strategy: str = "full",
    cpu_offload: bool = False,
) -> Dict[str, Any]:
    """Main training function.

    Args:
        config: Training configuration dict
        data: Data dict with loaders or arrays
        use_fsdp: Whether to use FSDP for distributed training
        fsdp_strategy: FSDP sharding strategy
        cpu_offload: Whether to offload params to CPU

    Returns:
        Dict with training results and final metrics
    """
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    set_seed(config.get("seed", 42))
    is_distributed = get_world_size() > 1

    # Create dataloaders
    num_cpus = multiprocessing.cpu_count()
    num_workers = min(8, num_cpus // max(1, get_world_size()))

    # Dataset-specific dataloader creation
    dataset_type = config.get("dataset_type", "olfactory")

    if dataset_type == "pcx1":
        loaders = {
            "train": data["train_loader"],
            "val": data["val_loader"],
        }
        if data.get("test_loader") is not None:
            loaders["test"] = data["test_loader"]
        if data.get("val_sessions_loaders"):
            loaders["val_sessions"] = data["val_sessions_loaders"]
        if data.get("test_sessions_loaders"):
            loaders["test_sessions"] = data["test_sessions_loaders"]
    elif dataset_type == "pfc":
        from .data import create_pfc_dataloaders, create_pfc_sliding_window_dataloaders
        if config.get("pfc_sliding_window", False):
            loaders = create_pfc_sliding_window_dataloaders(
                data,
                window_size=config.get("pfc_window_size", 2500),
                stride=config.get("pfc_stride"),
                val_stride=config.get("pfc_val_stride"),
                batch_size=config.get("batch_size", 64),
                num_workers=num_workers,
                use_sessions=config.get("split_by_session", False),
                distributed=is_distributed,
                reverse_direction=config.get("pfc_reverse", False),
            )
        else:
            loaders = create_pfc_dataloaders(
                data,
                batch_size=config.get("batch_size", 64),
                num_workers=num_workers,
                distributed=is_distributed,
                reverse_direction=config.get("pfc_reverse", False),
            )
    elif dataset_type == "dandi":
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler

        dandi_datasets = config.get("_dandi_datasets", {})
        train_dataset = dandi_datasets["train_dataset"]
        val_dataset = dandi_datasets["val_dataset"]
        test_dataset = dandi_datasets.get("test_dataset")
        batch_size = config.get("batch_size", 64)

        def dandi_collate_fn(batch):
            sources = torch.stack([item["source"] for item in batch])
            targets = torch.stack([item["target"] for item in batch])
            labels = torch.zeros(len(batch), dtype=torch.long)
            session_ids = torch.zeros(len(batch), dtype=torch.long)
            return sources, targets, labels, session_ids

        train_sampler = DistributedSampler(train_dataset, seed=42) if is_distributed else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=42) if is_distributed else None
        nw = max(2, num_workers)

        loader_kwargs = {
            "num_workers": nw,
            "pin_memory": True,
            "collate_fn": dandi_collate_fn,
            "persistent_workers": nw > 0,
            "prefetch_factor": 2 if nw > 0 else None,
        }

        loaders = {
            "train": DataLoader(train_dataset, batch_size=batch_size,
                                shuffle=(train_sampler is None), sampler=train_sampler,
                                drop_last=True, **loader_kwargs),
            "val": DataLoader(val_dataset, batch_size=batch_size,
                              shuffle=False, sampler=val_sampler,
                              drop_last=False, **loader_kwargs),
        }

        if test_dataset is not None and len(test_dataset) > 0:
            test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=42) if is_distributed else None
            loaders["test"] = DataLoader(test_dataset, batch_size=batch_size,
                                         shuffle=False, sampler=test_sampler,
                                         drop_last=False, **loader_kwargs)

        sample_batch = next(iter(loaders["train"]))
        source_batch, target_batch, *_ = sample_batch
        config["in_channels"] = source_batch.shape[1]
        config["out_channels"] = target_batch.shape[1]
    elif dataset_type in ("ecog", "boran"):
        from torch.utils.data import DataLoader
        from torch.utils.data.distributed import DistributedSampler

        ecog_datasets = config.get("_ecog_datasets", {})
        train_dataset = ecog_datasets["train_dataset"]
        val_dataset = ecog_datasets["val_dataset"]
        test_dataset = ecog_datasets.get("test_dataset")
        batch_size = config.get("batch_size", 64)

        def ecog_collate_fn(batch):
            sources = torch.stack([item["source"] for item in batch])
            targets = torch.stack([item["target"] for item in batch])
            labels = torch.zeros(len(batch), dtype=torch.long)
            session_ids = torch.zeros(len(batch), dtype=torch.long)
            return sources, targets, labels, session_ids

        train_sampler = DistributedSampler(train_dataset, seed=42) if is_distributed else None
        val_sampler = DistributedSampler(val_dataset, shuffle=False, seed=42) if is_distributed else None
        nw = max(2, num_workers)

        loader_kwargs = {
            "num_workers": nw,
            "pin_memory": True,
            "collate_fn": ecog_collate_fn,
            "persistent_workers": nw > 0,
            "prefetch_factor": 2 if nw > 0 else None,
        }

        loaders = {
            "train": DataLoader(train_dataset, batch_size=batch_size,
                                shuffle=(train_sampler is None), sampler=train_sampler,
                                drop_last=True, **loader_kwargs),
            "val": DataLoader(val_dataset, batch_size=batch_size,
                              shuffle=False, sampler=val_sampler,
                              drop_last=False, **loader_kwargs),
        }

        if test_dataset is not None and len(test_dataset) > 0:
            test_sampler = DistributedSampler(test_dataset, shuffle=False, seed=42) if is_distributed else None
            loaders["test"] = DataLoader(test_dataset, batch_size=batch_size,
                                         shuffle=False, sampler=test_sampler,
                                         drop_last=False, **loader_kwargs)

        sample_batch = next(iter(loaders["train"]))
        source_batch, target_batch, *_ = sample_batch
        config["in_channels"] = source_batch.shape[1]
        config["out_channels"] = target_batch.shape[1]
    else:
        # Default: olfactory or generic dataset with pre-created dataloaders
        from .data import create_dataloaders
        loaders = create_dataloaders(
            data,
            batch_size=config.get("batch_size", 64),
            num_workers=num_workers,
            seed=config.get("seed", 42),
            distributed=is_distributed,
        )

    if is_primary():
        print(f"Dataset: {dataset_type}")
        print(f"Train: {len(loaders['train'].dataset)} samples, Val: {len(loaders['val'].dataset)} samples")
        if "test" in loaders:
            print(f"Test: {len(loaders['test'].dataset)} samples")

    # Create model and conditioning encoder
    model, cond_encoder = create_model(config)

    in_channels = config.get("in_channels", 32)
    out_channels = config.get("out_channels", 32)

    if is_primary():
        model_params = sum(p.numel() for p in model.parameters())
        print(f"Model: {in_channels} -> {out_channels} channels, {model_params:,} parameters")
        if cond_encoder is not None:
            cond_params = sum(p.numel() for p in cond_encoder.parameters())
            print(f"Conditioning encoder: {cond_params:,} parameters")

    # Enable gradient checkpointing if requested
    if config.get("gradient_checkpointing", False):
        model.set_gradient_checkpointing(True)
        if is_primary():
            print("Gradient checkpointing ENABLED")

    # Wrap for distributed training
    is_fsdp_wrapped = False
    if is_distributed:
        if use_fsdp:
            model = wrap_model_fsdp(model, local_rank, use_fsdp=True,
                                     cpu_offload=cpu_offload, sharding_strategy=fsdp_strategy)
            if cond_encoder is not None:
                if check_bf16_support():
                    cond_encoder = cond_encoder.to(device, dtype=torch.bfloat16)
                else:
                    cond_encoder = cond_encoder.to(device)
            is_fsdp_wrapped = True
            config["fsdp_bf16"] = check_bf16_support()
            if is_primary():
                print(f"Using FSDP with {get_world_size()} GPUs")
            dist.barrier()
        else:
            ddp_kwargs = {"device_ids": [local_rank], "broadcast_buffers": False,
                          "find_unused_parameters": True}
            model = model.to(device)
            model = DDP(model, **ddp_kwargs)
            if cond_encoder is not None:
                cond_encoder = cond_encoder.to(device)
            if is_primary():
                print(f"Using DDP with {get_world_size()} GPUs")
            dist.barrier()
    else:
        model = wrap_model_fsdp(model, local_rank, use_fsdp=False)
        if cond_encoder is not None:
            cond_encoder = cond_encoder.to(device)

    # Optimizer
    lr = config.get("learning_rate", 1e-3)
    param_groups = [{"params": list(model.parameters()), "lr": lr}]
    if cond_encoder is not None:
        param_groups.append({"params": list(cond_encoder.parameters()), "lr": lr, "name": "cond_encoder"})

    weight_decay = config.get("weight_decay", 0.0)
    betas = (config.get("beta1", 0.9), config.get("beta2", 0.999))
    optimizer = AdamW(param_groups, lr=lr, betas=betas, weight_decay=weight_decay)

    # LR Scheduler (cosine warmup)
    num_epochs = config.get("num_epochs", 80)
    lr_scheduler_type = config.get("lr_scheduler", "cosine_warmup")
    lr_warmup_epochs = config.get("lr_warmup_epochs", 5)
    lr_min_ratio = config.get("lr_min_ratio", 0.01)

    def make_lr_lambda():
        def lr_lambda(epoch):
            if lr_scheduler_type == "none":
                return 1.0
            elif lr_scheduler_type == "cosine":
                progress = epoch / max(num_epochs - 1, 1)
                return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
            elif lr_scheduler_type == "cosine_warmup":
                if epoch < lr_warmup_epochs:
                    return (epoch + 1) / lr_warmup_epochs
                else:
                    progress = (epoch - lr_warmup_epochs) / max(num_epochs - lr_warmup_epochs - 1, 1)
                    return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
            else:
                return 1.0
        return lr_lambda

    lr_lambdas = [make_lr_lambda() for _ in param_groups]
    scheduler = LambdaLR(optimizer, lr_lambda=lr_lambdas)

    if is_primary():
        print(f"Optimizer: AdamW | lr={lr}, weight_decay={weight_decay}")
        print(f"LR scheduler: {lr_scheduler_type}" +
              (f" (warmup={lr_warmup_epochs}, min_ratio={lr_min_ratio})" if lr_scheduler_type != "none" else ""))

    # Noise augmentor
    noise_augmentor = None
    if config.get("use_noise_augmentation", True):
        noise_augmentor = NoiseAugmentor(
            gaussian_std=config.get("noise_gaussian_std", 0.1),
            pink_noise=config.get("noise_pink", True),
            pink_noise_std=config.get("noise_pink_std", 0.05),
            channel_dropout=config.get("noise_channel_dropout", 0.05),
            temporal_dropout=config.get("noise_temporal_dropout", 0.02),
            sample_rate=config.get("sampling_rate", SAMPLING_RATE_HZ),
            prob=config.get("noise_prob", 0.5),
        ).to(device)
        noise_augmentor.train()
        if is_primary():
            print("Noise Augmentation ENABLED")

    # Training loop
    early_stop_patience = config.get("early_stop_patience", 15)
    best_val_loss = float("inf")
    best_epoch = 0
    patience_counter = 0
    history = []

    checkpoint_dir = config.get("checkpoint_dir", Path("/data/checkpoints"))
    if isinstance(checkpoint_dir, str):
        checkpoint_dir = Path(checkpoint_dir)

    for epoch in range(1, num_epochs + 1):
        if loaders.get("train_sampler") is not None:
            loaders["train_sampler"].set_epoch(epoch)

        train_metrics = train_epoch(
            model, loaders["train"], optimizer, device, config,
            epoch, num_epochs,
            cond_encoder=cond_encoder,
            noise_augmentor=noise_augmentor,
        )

        barrier()

        # Validation
        val_metrics = evaluate(
            model, loaders["val"], device, config=config,
            cond_encoder=cond_encoder,
            sampling_rate=config.get("sampling_rate", SAMPLING_RATE_HZ),
        )

        # Per-session validation
        per_session_metrics = {}
        if "val_sessions" in loaders and config.get("separate_val_sessions", False):
            for sess_name, sess_loader in loaders["val_sessions"].items():
                sess_metrics = evaluate(
                    model, sess_loader, device, config=config,
                    cond_encoder=cond_encoder,
                    sampling_rate=config.get("sampling_rate", SAMPLING_RATE_HZ),
                )
                per_session_metrics[sess_name] = sess_metrics

        # Sync val_loss across ranks
        val_loss = val_metrics.get("loss", val_metrics.get("mae", float("inf")))
        if dist.is_initialized():
            val_loss_tensor = torch.tensor(val_loss, device=device)
            dist.all_reduce(val_loss_tensor, op=dist.ReduceOp.AVG)
            val_loss = val_loss_tensor.item()
            val_metrics["loss"] = val_loss

        # Early stopping and checkpointing
        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_prefix = config.get("checkpoint_prefix")
            ckpt_name = f"{ckpt_prefix}_best_model.pt" if ckpt_prefix else "best_model.pt"
            save_checkpoint(
                model, optimizer, epoch,
                checkpoint_dir / ckpt_name,
                is_fsdp=is_fsdp_wrapped,
                config=config,
                data=data,
                cond_encoder=cond_encoder,
            )
        else:
            patience_counter += 1

        barrier()

        if is_primary():
            print(f"Epoch {epoch}/{num_epochs} | "
                  f"Train: {train_metrics['loss']:.3f} | Val: {val_metrics['loss']:.3f} | "
                  f"r={val_metrics['corr']:.3f}, r²={val_metrics.get('r2', 0):.3f} | "
                  f"Best: {best_val_loss:.3f}")

            if per_session_metrics:
                sess_strs = [f"  {s}: r={m['corr']:.3f}, r²={m.get('r2', 0):.3f}"
                             for s, m in per_session_metrics.items()]
                print("  Per-session: " + " | ".join(sess_strs))
            sys.stdout.flush()

            history.append({
                "epoch": epoch, **train_metrics,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            })

        # LR scheduler step
        scheduler.step()

        # Early stopping (all ranks must agree)
        should_stop = patience_counter >= early_stop_patience
        if dist.is_initialized():
            stop_tensor = torch.tensor([1 if should_stop else 0], dtype=torch.int32, device=device)
            dist.broadcast(stop_tensor, src=0)
            should_stop = stop_tensor.item() == 1

        if should_stop:
            if is_primary():
                print(f"Early stopping at epoch {epoch} (patience {early_stop_patience} exceeded)")
            barrier()
            break

    # Final test evaluation
    has_test_set = len(data.get("test_idx", [])) > 0 or data.get("test_loader") is not None or "test" in loaders
    test_metrics = {}
    if has_test_set and "test" in loaders:
        test_metrics = evaluate(
            model, loaders["test"], device, config=config,
            cond_encoder=cond_encoder,
            sampling_rate=config.get("sampling_rate", SAMPLING_RATE_HZ),
        )
        if is_primary():
            print(f"\nFinal Test Results: r={test_metrics['corr']:.4f}, "
                  f"r²={test_metrics['r2']:.4f}, mae={test_metrics['mae']:.4f}")

    # Per-session test metrics
    per_session_test_metrics = {}
    if "test_sessions" in loaders:
        for sess_name, sess_loader in loaders["test_sessions"].items():
            sess_metrics = evaluate(
                model, sess_loader, device, config=config,
                cond_encoder=cond_encoder,
                sampling_rate=config.get("sampling_rate", SAMPLING_RATE_HZ),
            )
            per_session_test_metrics[sess_name] = sess_metrics
            if is_primary():
                print(f"  Test session {sess_name}: r={sess_metrics['corr']:.4f}, "
                      f"r²={sess_metrics['r2']:.4f}")

    # Unwrap model for return
    ret_model = model.module if hasattr(model, 'module') else model
    if isinstance(ret_model, FSDP):
        ret_model = ret_model.module if hasattr(ret_model, 'module') else ret_model

    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "history": history,
        "test_metrics": test_metrics,
        "per_session_test_metrics": per_session_test_metrics,
        "val_metrics": val_metrics if 'val_metrics' in dir() else {},
        "model": ret_model,
        "cond_encoder": cond_encoder if 'cond_encoder' in dir() else None,
    }
