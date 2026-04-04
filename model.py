"""NeuroGate: Conditional U-Net for neural signal translation.

Production model containing only the validated components from cascading
ablation and LOSO cross-validation:
- Modern multi-scale dilated convolutions with SE attention
- FiLM cross-attention gated conditioning
- SpectroTemporal auto-conditioning encoder
- Session-adaptive output scaling
- Noise augmentation for training robustness

Weight-compatible with existing LOSO checkpoints.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Constants
# =============================================================================
BASE_CHANNELS = 128
NUM_ODORS = 7
SAMPLING_RATE_HZ = 1000
MAX_FREQ_HZ = 100  # LFP frequency limit (gamma band upper bound)


# =============================================================================
# Activation Helper
# =============================================================================

def get_activation(name: str) -> nn.Module:
    """Get activation function by name.

    Args:
        name: Activation name - one of: relu, leaky_relu, gelu, silu, mish

    Returns:
        PyTorch activation module
    """
    activations = {
        "relu": nn.ReLU(inplace=True),
        "leaky_relu": nn.LeakyReLU(0.2, inplace=True),
        "gelu": nn.GELU(),
        "silu": nn.SiLU(inplace=True),
        "mish": nn.Mish(inplace=True),
    }
    if name not in activations:
        raise ValueError(f"Unknown activation: {name}. Available: {list(activations.keys())}")
    return activations[name]


# =============================================================================
# FiLM Conditioning
# =============================================================================

class FiLM(nn.Module):
    """Feature-wise Linear Modulation for conditional generation.

    Supported modes:
        - 'none': Bypass mode (unconditional)
        - 'cross_attn_gated': Cross-attention with output gating (default)
    """
    def __init__(self, channels: int, emb_dim: int, cond_mode: str = "cross_attn_gated"):
        super().__init__()
        self.cond_mode = cond_mode
        self.channels = channels
        self.emb_dim = emb_dim

        if cond_mode == "cross_attn_gated":
            self.q_proj = nn.Conv1d(channels, channels, 1)
            self.k_proj = nn.Linear(emb_dim, channels)
            self.v_proj = nn.Linear(emb_dim, channels)
            self.out_proj = nn.Conv1d(channels, channels, 1)
            self.scale_factor = channels ** -0.5
            self.gate = nn.Sequential(
                nn.Linear(emb_dim, channels),
                nn.Sigmoid(),
            )
        elif cond_mode != "none":
            raise ValueError(f"Unknown cond_mode: {cond_mode}. Supported: 'none', 'cross_attn_gated'")

    def forward(self, x: torch.Tensor, emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.cond_mode == "none" or emb is None:
            return x

        q = self.q_proj(x)
        k = self.k_proj(emb).unsqueeze(-1)
        v = self.v_proj(emb).unsqueeze(-1)
        attn_weights = torch.softmax(q * k * self.scale_factor, dim=1)
        out = self.out_proj(attn_weights * v)
        return x + self.gate(emb).unsqueeze(-1) * out


# =============================================================================
# Squeeze-and-Excitation Channel Attention
# =============================================================================

class SqueezeExcitation1D(nn.Module):
    """Squeeze-and-Excitation channel attention for 1D signals.

    Models inter-electrode correlations by learning channel-wise attention weights.
    """
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool1d(1)
        reduced = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.GELU(),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.shape
        y = self.pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y


# =============================================================================
# Multi-Scale Dilated Convolutions
# =============================================================================

class DilatedConv1d(nn.Module):
    """Standard dilated convolution for multi-scale temporal patterns.

    Uses STANDARD convolution (not depthwise separable) to preserve cross-channel
    learning, critical for neural LFP signals where cross-electrode coherence
    carries essential information about brain state.
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class MultiScaleDilatedConv1d(nn.Module):
    """Multi-scale dilated convolution capturing all LFP frequency bands.

    Dilation rates for 1kHz sampling, kernel_size=7:
    - d=1:  receptive field = 7ms (gamma: 30-100Hz)
    - d=4:  receptive field = 25ms (beta: 12-30Hz)
    - d=16: receptive field = 97ms (alpha/theta: 4-12Hz)
    - d=32: receptive field = 193ms (delta: 1-4Hz)
    """
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        dilations: Tuple[int, ...] = (1, 4, 16, 32),
    ):
        super().__init__()
        self.n_scales = len(dilations)

        self.branches = nn.ModuleList([
            DilatedConv1d(
                in_channels, out_channels,
                kernel_size=kernel_size,
                stride=stride,
                dilation=d,
            )
            for d in dilations
        ])

        self.scale_weights = nn.Parameter(torch.ones(self.n_scales) / self.n_scales)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = F.softmax(self.scale_weights, dim=0)
        branch_outputs = torch.stack([b(x) for b in self.branches], dim=0)
        return torch.einsum('n,nbct->bct', weights, branch_outputs)


# =============================================================================
# Modern Convolution Blocks
# =============================================================================

class ModernConvBlock(nn.Module):
    """Modern convolution block with multi-scale dilated convolutions and SE attention.

    Features:
    1. Multi-scale dilated convolutions for capturing all LFP frequency bands
    2. SE channel attention for modeling inter-electrode correlations
    3. FiLM conditioning
    """
    def __init__(
        self,
        in_c: int,
        out_c: int,
        emb_dim: int,
        downsample: bool = False,
        dropout: float = 0.0,
        norm_type: str = "batch",
        cond_mode: str = "cross_attn_gated",
        use_se: bool = True,
        kernel_size: int = 7,
        dilations: Tuple[int, ...] = (1, 4, 16, 32),
    ):
        super().__init__()
        stride = 2 if downsample else 1
        self.use_se = use_se

        # Build normalization
        if norm_type == "instance":
            norm = nn.InstanceNorm1d(out_c, affine=True)
        elif norm_type == "batch":
            norm = nn.BatchNorm1d(out_c)
        elif norm_type == "group":
            num_groups = min(8, out_c)
            while out_c % num_groups != 0:
                num_groups -= 1
            norm = nn.GroupNorm(num_groups, out_c)
        elif norm_type == "layer":
            norm = nn.GroupNorm(1, out_c)
        elif norm_type == "rms":
            norm = nn.GroupNorm(1, out_c, affine=True)
        elif norm_type == "none":
            norm = nn.Identity()
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        conv = MultiScaleDilatedConv1d(
            in_c, out_c,
            kernel_size=kernel_size,
            stride=stride,
            dilations=dilations,
        )

        layers = [conv, norm, nn.GELU()]

        if self.use_se:
            layers.append(SqueezeExcitation1D(out_c))

        if dropout > 0:
            layers.append(nn.Dropout1d(p=dropout))

        self.conv = nn.Sequential(*layers)
        self.film = FiLM(out_c, emb_dim, cond_mode=cond_mode)

    def forward(self, x: torch.Tensor, emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.film(self.conv(x), emb)


class ModernUpBlock(nn.Module):
    """Upsampling block with modern convolutions.

    Supports configurable skip connection types:
    - "concat": Concatenate skip features with upsampled features
    - "add": Add skip features to upsampled features (fewer parameters)
    """
    def __init__(
        self,
        in_c: int,
        skip_c: int,
        out_c: int,
        emb_dim: int,
        dropout: float = 0.0,
        norm_type: str = "batch",
        cond_mode: str = "cross_attn_gated",
        use_se: bool = True,
        kernel_size: int = 7,
        dilations: Tuple[int, ...] = (1, 4, 16, 32),
        skip_type: str = "concat",
    ):
        super().__init__()
        self.skip_type = skip_type
        self.up = nn.ConvTranspose1d(in_c, out_c, kernel_size=4, stride=2, padding=1)

        if skip_type == "concat":
            self.block = ModernConvBlock(
                out_c + skip_c, out_c, emb_dim,
                downsample=False, dropout=dropout, norm_type=norm_type,
                cond_mode=cond_mode, use_se=use_se, kernel_size=kernel_size,
                dilations=dilations,
            )
            self.skip_proj = None
        elif skip_type == "add":
            self.block = ModernConvBlock(
                out_c, out_c, emb_dim,
                downsample=False, dropout=dropout, norm_type=norm_type,
                cond_mode=cond_mode, use_se=use_se, kernel_size=kernel_size,
                dilations=dilations,
            )
            if skip_c != out_c:
                self.skip_proj = nn.Conv1d(skip_c, out_c, kernel_size=1)
            else:
                self.skip_proj = None
        else:
            raise ValueError(f"Unknown skip_type: {skip_type}. Available: concat, add")

    def forward(self, x: torch.Tensor, skip: torch.Tensor, emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-1] != skip.shape[-1]:
            if x.shape[-1] < skip.shape[-1]:
                diff = skip.shape[-1] - x.shape[-1]
                start = diff // 2
                skip = skip[..., start : start + x.shape[-1]]
            else:
                diff = x.shape[-1] - skip.shape[-1]
                start = diff // 2
                x = x[..., start : start + skip.shape[-1]]

        if self.skip_type == "concat":
            x = torch.cat([x, skip], dim=1)
        else:  # add
            if self.skip_proj is not None:
                skip = self.skip_proj(skip)
            x = x + skip

        return self.block(x, emb)


# =============================================================================
# Session-Adaptive Output Scaling
# =============================================================================

class SessionAdaptiveScaling(nn.Module):
    """Session-aware output scaling using FiLM-style conditioning.

    Predicts scale (gamma) and bias (beta) from session statistics:
        output = input * gamma + beta
    """
    def __init__(
        self,
        n_channels: int,
        n_input_channels: int = 32,
        hidden_dim: int = 64,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_input_channels = n_input_channels

        input_dim = n_input_channels * 2

        self.predictor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, n_channels * 2),
        )

        # Initialize to identity transform
        nn.init.zeros_(self.predictor[-1].weight)
        with torch.no_grad():
            self.predictor[-1].bias[:n_channels] = 1.0  # scale = 1
            self.predictor[-1].bias[n_channels:] = 0.0  # bias = 0

    def forward(self, x: torch.Tensor, raw_input: torch.Tensor) -> torch.Tensor:
        """Apply session-adaptive scaling.

        Args:
            x: Output to scale [B, C, T]
            raw_input: Raw input signal [B, C_in, T] for computing statistics
        """
        mean = raw_input.mean(dim=-1)
        std = raw_input.std(dim=-1)
        stats = torch.cat([mean, std], dim=-1)

        params = self.predictor(stats)
        gamma = params[:, :self.n_channels].unsqueeze(-1)
        beta = params[:, self.n_channels:].unsqueeze(-1)

        return x * gamma + beta


# =============================================================================
# SpectroTemporal Auto-Conditioning Encoder
# =============================================================================

class SpectroTemporalEncoder(nn.Module):
    """Lightweight encoder for unsupervised signal-adaptive conditioning.

    Two parallel branches:
    1. Spectral Branch: FFT/PSD-based frequency content (shift-invariant)
    2. Temporal Branch: Multi-scale dilated convolutions for transient shapes

    The outputs are concatenated to produce a latent 'style' embedding
    that can be fused with the odor embedding for FiLM conditioning.
    """
    def __init__(
        self,
        in_channels: int = 32,
        emb_dim: int = 128,
        n_freq_bands: int = 10,
        temporal_hidden: int = 64,
        temporal_dilations: Tuple[int, ...] = (1, 4, 16),
        temporal_kernel: int = 7,
        sample_rate: float = SAMPLING_RATE_HZ,
        max_freq: float = MAX_FREQ_HZ,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.emb_dim = emb_dim
        self.n_freq_bands = n_freq_bands
        self.sample_rate = sample_rate
        self.max_freq = max_freq
        self.temporal_dilations = temporal_dilations

        # Spectral branch
        spectral_input_dim = in_channels * n_freq_bands
        self.spectral_encoder = nn.Sequential(
            nn.Linear(spectral_input_dim, emb_dim),
            nn.LayerNorm(emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim // 2),
            nn.LayerNorm(emb_dim // 2),
        )

        # Temporal branch
        n_scales = len(temporal_dilations)
        self.temporal_convs = nn.ModuleList([
            nn.Conv1d(
                in_channels, temporal_hidden,
                kernel_size=temporal_kernel,
                dilation=d,
                padding=(temporal_kernel - 1) * d // 2,
            )
            for d in temporal_dilations
        ])

        self.temporal_fusion = nn.Sequential(
            nn.Conv1d(temporal_hidden * n_scales, temporal_hidden, kernel_size=1),
            nn.BatchNorm1d(temporal_hidden),
            nn.GELU(),
        )

        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        self.temporal_proj = nn.Sequential(
            nn.Linear(temporal_hidden, emb_dim // 2),
            nn.LayerNorm(emb_dim // 2),
        )

        # Output projection with gating
        self.output_gate = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.Sigmoid(),
        )
        self.output_proj = nn.Linear(emb_dim, emb_dim)

        # Cache for frequency band masks
        self._freq_masks: Optional[torch.Tensor] = None
        self._cached_length: int = 0

    def _build_freq_masks(self, T: int, device: torch.device) -> torch.Tensor:
        """Build frequency band masks for spectral analysis."""
        n_fft = T // 2 + 1
        if self._freq_masks is not None and self._cached_length == n_fft:
            return self._freq_masks.to(device)

        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sample_rate)

        band_edges = torch.logspace(
            math.log10(1.0), math.log10(self.max_freq),
            self.n_freq_bands + 1,
        )

        masks = []
        for i in range(self.n_freq_bands):
            low = band_edges[i]
            high = band_edges[i + 1]
            mask = torch.sigmoid((freqs - low) * 2) * torch.sigmoid((high - freqs) * 2)
            mask = mask / (mask.sum() + 1e-8)
            masks.append(mask)

        self._freq_masks = torch.stack(masks, dim=0)
        self._cached_length = n_fft
        return self._freq_masks.to(device)

    def _spectral_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute spectral branch embedding. Input: [B, C, T] -> [B, emb_dim // 2]"""
        B, C, T = x.shape
        device = x.device

        masks = self._build_freq_masks(T, device)
        x_fft = torch.fft.rfft(x.float(), dim=-1)
        power = x_fft.abs().square()
        band_power = torch.einsum('bcf,kf->bck', power, masks)
        band_power_log = torch.log(band_power + 1e-10)
        band_flat = band_power_log.reshape(B, -1)
        return self.spectral_encoder(band_flat.to(self._param_dtype))

    def _temporal_forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute temporal branch embedding. Input: [B, C, T] -> [B, emb_dim // 2]"""
        temporal_features = []
        for conv in self.temporal_convs:
            feat = F.gelu(conv(x))
            temporal_features.append(feat)

        multi_scale = torch.cat(temporal_features, dim=1)
        fused = self.temporal_fusion(multi_scale)
        pooled = self.temporal_pool(fused).squeeze(-1)
        return self.temporal_proj(pooled)

    @property
    def _param_dtype(self) -> torch.dtype:
        return next(self.parameters()).dtype

    @torch.amp.autocast('cuda', enabled=False)
    def forward(
        self,
        x: torch.Tensor,
        odor_emb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute spectro-temporal style embedding.

        Args:
            x: Input signal [B, C, T]
            odor_emb: Optional odor embedding to fuse with [B, emb_dim]

        Returns:
            Style embedding [B, emb_dim]
        """
        original_dtype = x.dtype
        param_dtype = self._param_dtype

        # Clone to avoid autograd inplace errors
        x = x.clone()

        x_float = x.float()
        spectral_emb = self._spectral_forward(x_float)

        x_param = x.to(param_dtype)
        temporal_emb = self._temporal_forward(x_param)

        spectral_emb = spectral_emb.to(param_dtype)
        temporal_emb = temporal_emb.to(param_dtype)

        style_emb = torch.cat([spectral_emb, temporal_emb], dim=-1)

        gate = self.output_gate(style_emb)
        style_emb = self.output_proj(style_emb) * gate

        if odor_emb is not None:
            style_emb = style_emb + odor_emb.to(param_dtype)

        return style_emb.to(original_dtype)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, emb_dim={self.emb_dim}, "
            f"n_freq_bands={self.n_freq_bands}, dilations={self.temporal_dilations}"
        )


# =============================================================================
# Noise Augmentation
# =============================================================================

class NoiseAugmentor(nn.Module):
    """Noise augmentation for training robustness.

    Adds controlled noise during training to improve model robustness
    to recording artifacts and session-specific noise patterns.
    """
    def __init__(
        self,
        gaussian_std: float = 0.1,
        pink_noise: bool = False,
        pink_noise_std: float = 0.05,
        channel_dropout: float = 0.0,
        temporal_dropout: float = 0.0,
        sample_rate: float = 1000.0,
        prob: float = 0.5,
    ):
        super().__init__()
        self.gaussian_std = gaussian_std
        self.pink_noise = pink_noise
        self.pink_noise_std = pink_noise_std
        self.channel_dropout = channel_dropout
        self.temporal_dropout = temporal_dropout
        self.sample_rate = sample_rate
        self.prob = prob

    def _generate_pink_noise(self, shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Generate 1/f (pink) noise using FFT method."""
        B, C, T = shape
        white = torch.randn(B, C, T // 2 + 1, device=device, dtype=torch.complex64)
        freqs = torch.fft.rfftfreq(T, d=1.0 / self.sample_rate, device=device)
        freqs[0] = 1e-6
        pink_filter = 1.0 / torch.sqrt(freqs)
        pink_filter = pink_filter / pink_filter.max()
        pink_freq = white * pink_filter
        pink = torch.fft.irfft(pink_freq, n=T)
        pink = pink / (pink.std() + 1e-6)
        return pink

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or torch.rand(1).item() > self.prob:
            return x

        B, C, T = x.shape
        device = x.device
        dtype = x.dtype
        data_std = x.std().clamp(min=1e-6)

        if self.gaussian_std > 0:
            noise = torch.randn_like(x) * self.gaussian_std * data_std
            x = x + noise

        if self.pink_noise and self.pink_noise_std > 0:
            pink = self._generate_pink_noise((B, C, T), device).to(dtype)
            x = x + pink * self.pink_noise_std * data_std

        if self.channel_dropout > 0:
            mask = torch.rand(B, C, 1, device=device) > self.channel_dropout
            x = x * mask.to(dtype)

        if self.temporal_dropout > 0:
            mask = torch.rand(B, 1, T, device=device) > self.temporal_dropout
            x = x * mask.to(dtype)

        return x


# =============================================================================
# NeuroGate: Main Model
# =============================================================================

class NeuroGate(nn.Module):
    """Conditional U-Net for neural signal translation with FiLM modulation.

    Production version using modern convolutions (multi-scale dilated + SE),
    cross-attention gated FiLM conditioning, and session-adaptive output scaling.

    Architecture:
        Input [B, C, T]
          -> Per-channel z-score normalization
          -> Encoder (ModernConvBlock x n_downsample, with skip connections)
          -> Bottleneck (Conv1d + GELU + Conv1d + GELU)
          -> Decoder (ModernUpBlock x n_downsample, with additive skips)
          -> Output Conv1d
          -> Residual connection (output = normalized_input + delta)
          -> Session-adaptive scaling
        Output [B, C_out, T]
    """
    def __init__(
        self,
        in_channels: int = 32,
        out_channels: int = 32,
        base: int = BASE_CHANNELS,
        n_odors: int = NUM_ODORS,
        emb_dim: int = 128,
        dropout: float = 0.0,
        use_attention: bool = True,
        attention_type: str = "none",
        norm_type: str = "batch",
        cond_mode: str = "cross_attn_gated",
        n_downsample: int = 2,
        conv_type: str = "modern",
        use_se: bool = True,
        conv_kernel_size: int = 7,
        dilations: Tuple[int, ...] = (1, 4, 16, 32),
        use_adaptive_scaling: bool = False,
        adaptive_scaling_mode: str = "scalar",
        adaptive_scaling_cross_channel: bool = False,
        use_session_stats: bool = False,
        session_emb_dim: int = 32,
        session_use_spectral: bool = False,
        use_session_embedding: bool = False,
        n_sessions: int = 0,
        activation: str = "relu",
        n_heads: int = 4,
        skip_type: str = "add",
        sampling_rate: float = 1000.0,
    ):
        super().__init__()
        self.cond_mode = cond_mode
        self.emb_dim = emb_dim
        self.attention_type = attention_type
        self.conv_type = conv_type
        self.n_downsample = n_downsample
        self.use_session_stats = use_session_stats
        self.use_session_embedding = use_session_embedding
        self.session_emb_dim = session_emb_dim
        self.n_sessions = n_sessions
        self.activation_name = activation
        self.n_heads = n_heads
        self.skip_type = skip_type

        # Conditioning embedding
        if cond_mode != "none":
            self.embed = nn.Embedding(n_odors, emb_dim)
        else:
            self.embed = None

        # Session conditioning (not used in production config, kept for compat)
        self.session_stats_encoder = None
        self.session_proj = None
        self.session_embed = None
        self.session_embed_proj = None

        # Channel progression: base -> base*2 -> base*4 -> ... up to base*8 max
        channels = [base]
        for i in range(n_downsample):
            channels.append(min(base * (2 ** (i + 1)), base * 8))

        # Build encoder and decoder with modern conv blocks
        conv_kwargs = dict(
            use_se=use_se,
            kernel_size=conv_kernel_size,
            dilations=dilations,
        )
        self.inc = ModernConvBlock(
            in_channels, channels[0], emb_dim,
            dropout=dropout, norm_type=norm_type, cond_mode=cond_mode,
            **conv_kwargs,
        )

        self.encoders = nn.ModuleList()
        for i in range(n_downsample):
            self.encoders.append(
                ModernConvBlock(
                    channels[i], channels[i + 1], emb_dim,
                    downsample=True, dropout=dropout, norm_type=norm_type,
                    cond_mode=cond_mode, **conv_kwargs,
                )
            )

        self.decoders = nn.ModuleList()
        for i in range(n_downsample):
            dec_in = channels[n_downsample - i]
            skip_in = channels[n_downsample - i - 1]
            dec_out = channels[n_downsample - i - 1]
            self.decoders.append(
                ModernUpBlock(
                    dec_in, skip_in, dec_out, emb_dim,
                    dropout=dropout, norm_type=norm_type, cond_mode=cond_mode,
                    skip_type=skip_type, **conv_kwargs,
                )
            )

        # Bottleneck (no attention in production config)
        bottleneck_ch = channels[n_downsample]
        self.mid = nn.Sequential(
            nn.Conv1d(bottleneck_ch, bottleneck_ch, kernel_size=3, padding=1),
            get_activation(activation),
            nn.Conv1d(bottleneck_ch, bottleneck_ch, kernel_size=3, padding=1),
            get_activation(activation),
        )

        self.outc = nn.Conv1d(channels[0], out_channels, kernel_size=3, padding=1)

        # Residual path
        self.use_residual = (in_channels == out_channels)
        if not self.use_residual:
            self.residual_conv = nn.Conv1d(in_channels, out_channels, kernel_size=1)

        # Initialize output layer to produce small values (residual dominates at start)
        nn.init.zeros_(self.outc.weight)
        nn.init.zeros_(self.outc.bias)

        # Session-adaptive output scaling
        self.use_adaptive_scaling = use_adaptive_scaling
        self.adaptive_scaling_mode = adaptive_scaling_mode
        if use_adaptive_scaling:
            self.adaptive_scaler = SessionAdaptiveScaling(
                n_channels=out_channels,
                n_input_channels=in_channels,
            )

        # Store for inspection
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base = base
        self.use_attention = use_attention

        # Gradient checkpointing
        self.gradient_checkpointing = False

    def set_gradient_checkpointing(self, enable: bool = True):
        """Enable/disable gradient checkpointing for memory efficiency."""
        self.gradient_checkpointing = enable

    def enable_adabn(self):
        """Enable Adaptive Batch Normalization for domain adaptation.

        Sets all BatchNorm layers to compute statistics from the current batch
        instead of using running statistics, allowing adaptation to new sessions.
        """
        for module in self.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.training = True
                module.reset_running_stats()

    def disable_adabn(self):
        """Disable Adaptive Batch Normalization, restore normal inference behavior."""
        for module in self.modules():
            if isinstance(module, nn.BatchNorm1d):
                module.training = False

    def calibrate_bn_stats(self, dataloader, device: torch.device, max_batches: int = 50):
        """Calibrate BatchNorm running statistics on a new session/domain.

        Args:
            dataloader: DataLoader for the new session/domain
            device: Device to run on
            max_batches: Maximum batches for calibration
        """
        self.train()
        with torch.no_grad():
            for i, batch in enumerate(dataloader):
                if i >= max_batches:
                    break
                if isinstance(batch, (list, tuple)):
                    x = batch[0]
                else:
                    x = batch
                x = x.to(device)
                _ = self(x)
        self.eval()

    def forward(
        self,
        ob: torch.Tensor,
        odor_ids: Optional[torch.Tensor] = None,
        cond_emb: Optional[torch.Tensor] = None,
        session_ids: Optional[torch.Tensor] = None,
        return_bottleneck: bool = False,
        return_bottleneck_temporal: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Forward pass.

        Args:
            ob: Input signal [B, C, T]
            odor_ids: Odor class indices [B] for conditioning
            cond_emb: External conditioning embedding [B, emb_dim] (overrides odor_ids)
            session_ids: Session indices [B] (unused in production config)
            return_bottleneck: If True, also return pooled bottleneck features [B, C_bottleneck]
            return_bottleneck_temporal: If True, return unpooled bottleneck [B, C_bottleneck, T']

        Returns:
            Predicted signal [B, C_out, T], optionally with bottleneck features
        """
        # Save raw input for adaptive scaling
        raw_input = ob

        # Per-channel z-score normalization
        ob = (ob - ob.mean(dim=-1, keepdim=True)) / (ob.std(dim=-1, keepdim=True) + 1e-8)

        # Get conditioning embedding
        if cond_emb is not None:
            emb = cond_emb
        elif self.embed is not None and odor_ids is not None:
            emb = self.embed(odor_ids)
        else:
            emb = None

        # Encoder path with skip connections
        if self.gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint
            skips = [checkpoint(self.inc, ob, emb, use_reentrant=False)]
            for encoder in self.encoders:
                skips.append(checkpoint(encoder, skips[-1], emb, use_reentrant=False))
        else:
            skips = [self.inc(ob, emb)]
            for encoder in self.encoders:
                skips.append(encoder(skips[-1], emb))

        # Bottleneck
        bottleneck = self.mid(skips[-1])

        # Optionally extract bottleneck features
        if return_bottleneck_temporal:
            bottleneck_features = bottleneck
        elif return_bottleneck:
            bottleneck_features = bottleneck.mean(dim=-1)
        else:
            bottleneck_features = None

        # Decoder path with skip connections (reverse order)
        x = bottleneck
        if self.gradient_checkpointing and self.training:
            from torch.utils.checkpoint import checkpoint
            for i, decoder in enumerate(self.decoders):
                skip_idx = self.n_downsample - i - 1
                x = checkpoint(decoder, x, skips[skip_idx], emb, use_reentrant=False)
        else:
            for i, decoder in enumerate(self.decoders):
                skip_idx = self.n_downsample - i - 1
                x = decoder(x, skips[skip_idx], emb)

        delta = self.outc(x)

        # Residual connection
        if self.use_residual:
            out = ob + delta
        else:
            out = self.residual_conv(ob) + delta

        # Session-adaptive output scaling
        if self.use_adaptive_scaling:
            out = self.adaptive_scaler(out, raw_input)

        if return_bottleneck or return_bottleneck_temporal:
            return out, bottleneck_features
        return out
