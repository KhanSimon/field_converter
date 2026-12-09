"""Isolated temporal ablations; the matched_v1 model implementations stay intact.

Every campaign model maps ``(batch, time, features)`` to normalized root outputs.
For delta training these outputs are added to ``root_init_norm`` by the caller,
exactly once. Camera normalization and observations-only masks belong to the data
pipeline, not to these models.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
from torch import nn

from field_converter.models.mlp import MLP
from field_converter.models.root_refiner import RootRefiner
from field_converter.models.root_tcn_refiner import RootTCNRefiner
from field_converter.models.root_transformer_refiner import RootTransformerRefiner
from field_converter.models.transformer import TemporalPositionalEncoding


def _valid_mask(x: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError(f"Expected (B,T,D), got {tuple(x.shape)}")
    if x.shape[1] < 1:
        raise ValueError("Temporal inputs must contain at least one frame")
    if valid_mask is None:
        return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
    if tuple(valid_mask.shape) != tuple(x.shape[:2]):
        raise ValueError(f"valid_mask must have shape {tuple(x.shape[:2])}, got {tuple(valid_mask.shape)}")
    return valid_mask.to(device=x.device, dtype=torch.bool)


def _mask_frames(x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    # Multiplication would retain NaNs in padded inputs.
    return x.masked_fill(~valid.unsqueeze(-1), 0.0)


class WindowFrameRefiner(nn.Module):
    """The existing RootRefiner evaluated independently on every window frame."""

    supports_valid_mask = True

    def __init__(self, *, input_dim: int, hidden_dims: Iterable[int] = (256, 256, 128),
                 activation: str = "gelu", dropout: float = 0.1) -> None:
        super().__init__()
        self.frame_model = RootRefiner(input_dim=input_dim, hidden_dims=hidden_dims,
                                       activation=activation, dropout=dropout)
        self.input_dim = int(input_dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = _valid_mask(x, valid_mask)
        B, T, D = x.shape
        y = self.frame_model(_mask_frames(x, valid).reshape(B * T, D)).reshape(B, T, 3)
        return _mask_frames(y, valid)


class StructuredFrameEncoder(nn.Module):
    """Encode pose, player geometry, and camera/terrain fields before fusion.

    ``feature_schema`` is the output of ``describe_feature_schema``. The schema
    must partition the entire feature vector: partial or stale schemas fail
    instead of silently routing fields into the wrong branch.
    """

    _POSE_KEYS = {"valid_joints"}
    _PLAYER_KEYS = {"ground_intersection", "root_init_norm", "bbox_feat", "bbox_feat_clean"}

    def __init__(self, *, input_dim: int, output_dim: int,
                 feature_schema: Mapping[str, Any], hidden_dims: Iterable[int] = (256,),
                 branch_dim: int | None = None, activation: str = "gelu",
                 dropout: float = 0.1) -> None:
        super().__init__()
        if int(feature_schema.get("dimension", -1)) != int(input_dim):
            raise ValueError("Structured encoder schema dimension differs from model input_dim")
        branch_dim = int(branch_dim or max(16, output_dim // 2))
        if branch_dim <= 0:
            raise ValueError("structured_branch_dim must be positive")
        groups: dict[str, list[int]] = {"pose": [], "player": [], "camera_terrain": []}
        occupied: list[int] = []
        for field in feature_schema["fields"]:
            key = str(field["key"])
            start, stop = int(field["start"]), int(field["stop"])
            if start < 0 or stop <= start or stop > input_dim:
                raise ValueError(f"Invalid feature slice for {key}: [{start}:{stop}]")
            indices = list(range(start, stop))
            occupied.extend(indices)
            if key.startswith("skel_") or key in self._POSE_KEYS:
                group = "pose"
            elif key in self._PLAYER_KEYS:
                group = "player"
            elif key.startswith("cam_feat_") or key in {"pitch_points_2d", "valid_pitch_points"}:
                group = "camera_terrain"
            else:
                raise ValueError(f"Unknown feature field for structured encoder: {key}")
            groups[group].extend(indices)
        if sorted(occupied) != list(range(input_dim)):
            raise ValueError("Feature schema must cover each input coordinate exactly once")
        self.branches = nn.ModuleDict()
        for name, indices in groups.items():
            if not indices:
                continue
            self.register_buffer(f"indices_{name}", torch.tensor(indices, dtype=torch.long))
            self.branches[name] = MLP(input_dim=len(indices), hidden_dims=(branch_dim,),
                                     output_dim=branch_dim, activation=activation, dropout=dropout)
        self.fusion = MLP(input_dim=branch_dim * len(self.branches), hidden_dims=hidden_dims,
                          output_dim=int(output_dim), activation=activation, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = [branch(x.index_select(-1, getattr(self, f"indices_{name}")))
                 for name, branch in self.branches.items()]
        return self.fusion(torch.cat(parts, dim=-1))


class SignedRelativePositionBias(nn.Module):
    """Learn one bias per signed frame offset and attention head.

    The index is ``key_position - query_position`` clipped to max_distance.
    There is no absolute-window index. Translating all positions by the same
    amount therefore leaves the bias exactly unchanged. This simple clipped
    table uses the relative-bias idea from T5, without logarithmic bucketing.
    """

    def __init__(self, *, num_heads: int, max_distance: int = 80) -> None:
        super().__init__()
        if num_heads <= 0 or max_distance < 1:
            raise ValueError("num_heads and relative_max_distance must be positive")
        self.num_heads = int(num_heads)
        self.max_distance = int(max_distance)
        self.embedding = nn.Embedding(2 * self.max_distance + 1, self.num_heads)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        if positions.ndim != 1:
            raise ValueError("positions must be a one-dimensional tensor")
        delta = positions[None, :] - positions[:, None]
        indices = delta.clamp(-self.max_distance, self.max_distance).long() + self.max_distance
        return self.embedding(indices).permute(2, 0, 1)


def attention_bias_mask(*, valid_mask: torch.Tensor, num_heads: int,
                        dtype: torch.dtype, positions: torch.Tensor,
                        relative_bias: torch.Tensor | None = None,
                        local_attention_radius: int | None = None) -> torch.Tensor:
    """Combine signed bias, local support, and invalid keys as an additive mask.

    Invalid query rows allow their own diagonal solely to keep softmax finite;
    their outputs are zeroed by the model. Valid query rows always retain their
    own valid key. In particular an entirely padded sequence cannot create NaNs.
    """
    if valid_mask.ndim != 2 or positions.ndim != 1 or positions.numel() != valid_mask.shape[1]:
        raise ValueError("Expected valid_mask (B,T) and positions (T,)")
    if num_heads <= 0:
        raise ValueError("num_heads must be positive")
    if local_attention_radius is not None and int(local_attention_radius) < 0:
        raise ValueError("local_attention_radius must be non-negative")
    B, T = valid_mask.shape
    valid = valid_mask.bool()
    blocked = (~valid[:, None, :]).expand(B, T, T).clone()
    if local_attention_radius is not None:
        offsets = (positions[None, :] - positions[:, None]).abs()
        blocked |= offsets.unsqueeze(0) > int(local_attention_radius)
    diagonal = torch.arange(T, device=valid.device)
    blocked[:, diagonal, diagonal] = False
    if relative_bias is None:
        bias = torch.zeros((B, num_heads, T, T), device=valid.device, dtype=dtype)
    else:
        if tuple(relative_bias.shape) != (num_heads, T, T):
            raise ValueError("relative_bias must have shape (heads,T,T)")
        bias = relative_bias.to(device=valid.device, dtype=dtype).unsqueeze(0).expand(B, -1, -1, -1)
    return bias.masked_fill(blocked.unsqueeze(1), float("-inf")).reshape(B * num_heads, T, T)


class _CampaignTransformerLayer(nn.Module):
    """Standard encoder layer using an explicit additive per-head mask."""

    def __init__(self, *, d_model: int, num_heads: int, dim_feedforward: int,
                 dropout: float, activation: str, norm_first: bool) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        if activation not in {"gelu", "relu"}:
            raise ValueError(f"Unsupported activation: {activation}")
        self.activation = nn.GELU() if activation == "gelu" else nn.ReLU()
        self.norm_first = bool(norm_first)

    def _attention(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.dropout1(self.attention(x, x, x, attn_mask=mask, need_weights=False)[0])

    def _feedforward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout2(self.linear2(self.dropout(self.activation(self.linear1(x)))))

    def forward(self, x: torch.Tensor, *, mask: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.norm_first:
            x = x + self._attention(self.norm1(x), mask)
            x = x + self._feedforward(self.norm2(x))
        else:
            x = self.norm1(x + self._attention(x, mask))
            x = self.norm2(x + self._feedforward(x))
        return _mask_frames(x, valid)


class CampaignTransformerRefiner(nn.Module):
    """Transformer with relative positions, local attention, or structured input."""

    supports_valid_mask = True

    def __init__(self, *, input_dim: int, encoder_hidden_dims: Iterable[int] = (256,),
                 d_model: int = 256, num_layers: int = 2, num_heads: int = 4,
                 dim_feedforward: int = 512, dropout: float = 0.1,
                 activation: str = "gelu", positional_encoding: str = "learned",
                 max_window_size: int = 81, norm_first: bool = True,
                 head_hidden_dims: Iterable[int] = (128,), relative_max_distance: int | None = None,
                 local_attention_radius: int | None = None, latent_layer_norm: bool = False,
                 structured_encoder: bool = False, feature_schema: Mapping[str, Any] | None = None,
                 structured_branch_dim: int | None = None) -> None:
        super().__init__()
        if d_model <= 0 or num_heads <= 0 or d_model % num_heads:
            raise ValueError("d_model must be positive and divisible by positive num_heads")
        if num_layers < 1 or dim_feedforward < 1 or max_window_size < 1:
            raise ValueError("num_layers, dim_feedforward, and max_window_size must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0,1)")
        if local_attention_radius is not None and int(local_attention_radius) < 0:
            raise ValueError("local_attention_radius must be non-negative")
        if positional_encoding not in {"learned", "sinusoidal", "relative", "none"}:
            raise ValueError("positional_encoding must be learned, sinusoidal, relative, or none")
        self.input_dim, self.latent_dim = int(input_dim), int(d_model)
        self.num_heads, self.max_window_size = int(num_heads), int(max_window_size)
        self.local_attention_radius = local_attention_radius
        if structured_encoder:
            if feature_schema is None:
                raise ValueError("structured_encoder requires feature_schema")
            self.encoder = StructuredFrameEncoder(input_dim=input_dim, output_dim=d_model,
                feature_schema=feature_schema, hidden_dims=encoder_hidden_dims,
                branch_dim=structured_branch_dim, activation=activation, dropout=dropout)
        else:
            self.encoder = MLP(input_dim=input_dim, hidden_dims=encoder_hidden_dims,
                               output_dim=d_model, activation=activation, dropout=dropout)
        self.latent_norm = nn.LayerNorm(d_model) if latent_layer_norm else nn.Identity()
        self.position = (TemporalPositionalEncoding(d_model=d_model, max_window_size=max_window_size,
                                                    encoding=positional_encoding)
                         if positional_encoding in {"learned", "sinusoidal"} else nn.Identity())
        self.relative_position = (SignedRelativePositionBias(num_heads=num_heads,
            max_distance=int(relative_max_distance if relative_max_distance is not None else max(1, max_window_size - 1)))
            if positional_encoding == "relative" else None)
        # Match TransformerEncoder's same-initial-weights convention across layers.
        layer = _CampaignTransformerLayer(d_model=d_model, num_heads=num_heads,
            dim_feedforward=dim_feedforward, dropout=dropout, activation=activation, norm_first=norm_first)
        self.layers = nn.ModuleList([copy.deepcopy(layer) for _ in range(num_layers)])
        self.head = MLP(input_dim=d_model, hidden_dims=head_hidden_dims,
                        output_dim=3, activation=activation, dropout=dropout)

    def forward_encoded(self, y: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = _valid_mask(y, valid_mask)
        if y.shape[-1] != self.latent_dim:
            raise ValueError("Encoded features have incorrect latent dimension")
        B, T, _ = y.shape
        if T > self.max_window_size:
            raise ValueError(f"Sequence length {T} exceeds max_window_size={self.max_window_size}")
        y = _mask_frames(self.position(self.latent_norm(_mask_frames(y, valid))), valid)
        positions = torch.arange(T, device=y.device)
        relative = self.relative_position(positions) if self.relative_position is not None else None
        mask = attention_bias_mask(valid_mask=valid, num_heads=self.num_heads,
            dtype=y.dtype, positions=positions, relative_bias=relative,
            local_attention_radius=self.local_attention_radius)
        for layer in self.layers:
            y = layer(y, mask=mask, valid=valid)
        return _mask_frames(self.head(y.reshape(B * T, -1)).reshape(B, T, 3), valid)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = _valid_mask(x, valid_mask)
        B, T, D = x.shape
        if D != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} features, got {D}")
        encoded = self.encoder(_mask_frames(x, valid).reshape(B * T, D)).reshape(B, T, -1)
        return self.forward_encoded(encoded, valid)


class CampaignTCNRefiner(RootTCNRefiner):
    """Optional latent LayerNorm and masking after each convolution."""

    supports_valid_mask = True

    def __init__(self, *, latent_layer_norm: bool = False, mask_invalid: bool = False,
                 structured_encoder: bool = False, feature_schema: Mapping[str, Any] | None = None,
                 structured_branch_dim: int | None = None, **parameters: Any) -> None:
        super().__init__(**parameters)
        self.input_dim = int(parameters["input_dim"])
        self.latent_dim = int(parameters.get("temporal_hidden_dim", 256))
        self.mask_invalid = bool(mask_invalid)
        self.latent_norm = nn.LayerNorm(self.latent_dim) if latent_layer_norm else nn.Identity()
        if structured_encoder:
            if feature_schema is None:
                raise ValueError("structured_encoder requires feature_schema")
            self.encoder = StructuredFrameEncoder(input_dim=self.input_dim, output_dim=self.latent_dim,
                feature_schema=feature_schema, hidden_dims=parameters.get("encoder_hidden_dims", (256, 256)),
                branch_dim=structured_branch_dim, activation=parameters.get("activation", "gelu"),
                dropout=float(parameters.get("dropout", 0.1)))

    def forward_encoded(self, y: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = _valid_mask(y, valid_mask)
        if y.shape[-1] != self.latent_dim:
            raise ValueError("Encoded features have incorrect latent dimension")
        B, T, _ = y.shape
        y = self.latent_norm(y)
        if self.mask_invalid:
            y = _mask_frames(y, valid).transpose(1, 2)
            padding = ~valid.unsqueeze(1)
            for block in self.tcn.blocks:
                z = block.drop(block.act(block.conv1(y))).masked_fill(padding, 0.0)
                z = block.drop(block.act(block.conv2(z))).masked_fill(padding, 0.0)
                y = (y + z).masked_fill(padding, 0.0)
            y = y.transpose(1, 2)
        else:
            y = self.tcn(y)
        result = self.head(y.reshape(B * T, -1)).reshape(B, T, 3)
        return _mask_frames(result, valid) if self.mask_invalid else result

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = _valid_mask(x, valid_mask)
        B, T, D = x.shape
        if D != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} features, got {D}")
        if self.mask_invalid:
            x = _mask_frames(x, valid)
        y = self.encoder(x.reshape(B * T, D)).reshape(B, T, -1)
        return self.forward_encoded(y, valid)


class PretrainedFrameTemporalResidual(nn.Module):
    """Add a zero-initialized temporal correction to a pretrained MLP delta.

    Only the existing per-frame MLP trunk supplies latents to the temporal branch.
    The temporal branch's unused input encoder is removed. The returned tensor
    is ``frame_delta + temporal_delta``; the geometric root is added by the
    training/inference pipeline. Parameter names beginning with ``frame_model.``
    are suitable for a lower-learning-rate optimizer group.
    """

    supports_valid_mask = True

    def __init__(self, *, frame_model: RootRefiner,
                 temporal_model: CampaignTCNRefiner | CampaignTransformerRefiner,
                 freeze_frame_encoder: bool = False) -> None:
        super().__init__()
        self.frame_model = frame_model
        self.temporal_model = temporal_model
        last = frame_model.mlp.net[-1]
        if not isinstance(last, nn.Linear) or last.out_features != 3:
            raise ValueError("Pretrained frame model must terminate in a three-coordinate Linear")
        self.latent_projection = nn.Linear(last.in_features, temporal_model.latent_dim)
        self.temporal_model.encoder = nn.Identity()
        correction_head = temporal_model.head.net[-1]
        nn.init.zeros_(correction_head.weight)
        if correction_head.bias is not None:
            nn.init.zeros_(correction_head.bias)
        self.freeze_frame_encoder = bool(freeze_frame_encoder)
        if self.freeze_frame_encoder:
            for parameter in self.frame_model.parameters():
                parameter.requires_grad_(False)
            self.frame_model.eval()

    def train(self, mode: bool = True) -> "PretrainedFrameTemporalResidual":
        super().train(mode)
        if self.freeze_frame_encoder:
            # Keep a frozen pretrained estimate deterministic when it has dropout.
            self.frame_model.eval()
        return self

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        valid = _valid_mask(x, valid_mask)
        B, T, D = x.shape
        flat = _mask_frames(x, valid).reshape(B * T, D)
        hidden = self.frame_model.mlp.net[:-1](flat)
        base_delta = self.frame_model.mlp.net[-1](hidden).reshape(B, T, 3)
        temporal_latent = self.latent_projection(hidden).reshape(B, T, -1)
        correction = self.temporal_model.forward_encoded(temporal_latent, valid)
        return _mask_frames(base_delta + correction, valid)


def _load_frame_checkpoint(checkpoint: str | Path | Mapping[str, Any], *, input_dim: int) -> RootRefiner:
    payload = (torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
               if isinstance(checkpoint, (str, Path)) else dict(checkpoint))
    if payload.get("prediction_mode") != "delta":
        raise ValueError("Frame pretraining checkpoint must declare prediction_mode='delta'")
    if int(payload.get("input_dim", -1)) != int(input_dim):
        raise ValueError("Frame pretraining checkpoint input_dim does not match current features")
    if "model_parameters" not in payload or "model_state_dict" not in payload:
        raise ValueError("Frame checkpoint requires model_parameters and model_state_dict")
    parameters = dict(payload["model_parameters"])
    parameters.pop("input_dim", None)
    state = dict(payload["model_state_dict"])
    if state and all(key.startswith("frame_model.") for key in state):
        state = {key.removeprefix("frame_model."): value for key, value in state.items()}
    frame = RootRefiner(input_dim=input_dim, **parameters)
    frame.load_state_dict(state, strict=True)
    return frame


def build_campaign_model(architecture: str, input_dim: int,
                         model_parameters: Mapping[str, Any],
                         variant: Mapping[str, Any] | None = None,
                         feature_schema: Mapping[str, Any] | None = None,
                         frame_checkpoint: str | Path | Mapping[str, Any] | None = None) -> nn.Module:
    """Build a control or isolated ablation from ordinary model parameters.

    Empty model variants return the unmodified baseline temporal classes. Input
    features and loss settings are configured externally and need not appear in
    ``variant``. Supported variant keys are explicitly checked to catch typos.
    The caller must verify fold, train-only provenance, schema, and normalization
    identity before providing a pretrained frame checkpoint.
    """
    parameters = dict(model_parameters)
    parameters["input_dim"] = int(input_dim)
    options = dict(variant or {})
    supported = {"positional_encoding", "local_attention_radius", "relative_max_distance",
                 "norm_first", "latent_layer_norm", "mask_invalid", "structured_encoder",
                 "structured_branch_dim", "frame_pretrained", "freeze_frame_encoder"}
    unknown = set(options) - supported
    if unknown:
        raise ValueError(f"Unknown model variant options: {sorted(unknown)}")
    pretrained = bool(options.pop("frame_pretrained", False))
    freeze = bool(options.pop("freeze_frame_encoder", False))
    if freeze and not pretrained:
        raise ValueError("freeze_frame_encoder requires frame_pretrained")
    if architecture == "mlp":
        if options or pretrained:
            raise ValueError("MLP control does not accept temporal model variants")
        return WindowFrameRefiner(**parameters)
    if architecture not in {"tcn", "transformer"}:
        raise ValueError(f"Unsupported architecture: {architecture}")
    if pretrained and bool(options.get("structured_encoder")):
        raise ValueError("Pretrained MLP latents and structured input encoding are separate ablations")
    if architecture == "tcn":
        transformer_only = {"positional_encoding", "local_attention_radius", "relative_max_distance", "norm_first"}
        if transformer_only & set(options):
            raise ValueError("Transformer position/attention options cannot be applied to TCN")
        if not options and not pretrained:
            return RootTCNRefiner(**parameters)
        if pretrained:
            options.setdefault("mask_invalid", True)
        model = CampaignTCNRefiner(**parameters, **options, feature_schema=feature_schema)
    else:
        # A baseline sinusoidal or norm_first ablation can reuse its exact class.
        for name in ("positional_encoding", "norm_first"):
            if name in options:
                parameters[name] = options.pop(name)
        needs_custom = (pretrained or bool(options)
                        or parameters.get("positional_encoding", "learned") in {"relative", "none"})
        if not needs_custom:
            return RootTransformerRefiner(**parameters)
        if options.pop("mask_invalid", True) is False:
            raise ValueError("Custom Transformer requires invalid-frame masking")
        model = CampaignTransformerRefiner(**parameters, **options, feature_schema=feature_schema)
    if not pretrained:
        return model
    if frame_checkpoint is None:
        raise ValueError("frame_pretrained requires a selected training-fold frame_checkpoint")
    return PretrainedFrameTemporalResidual(
        frame_model=_load_frame_checkpoint(frame_checkpoint, input_dim=input_dim),
        temporal_model=model, freeze_frame_encoder=freeze)
