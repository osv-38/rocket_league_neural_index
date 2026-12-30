import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from shared import BALL_FEATURES, BLUE_GOAL, CONTEXT_FEATURES, GOAL_FEATURES, ORANGE_GOAL, PLAYER_FEATURES, normalize_model_entities
from .config import LGPSModelConfig
from .dataset import LGPSEntityTokenizer, LGPSScaler
from .aux_tasks import (
    LGPSBallStateAux, LGPSNextTouchAux, configured_aux_tasks,
)

torch.set_float32_matmul_precision("high")

def _stack_entities(values):
    if isinstance(values, torch.Tensor):
        return values

    return torch.stack(values, dim=1)

class LGPSAgent(nn.Module):
    def __init__(self, input_dim, d_model, *, missing_aware=False):
        super().__init__()
        self.missing_aware = bool(missing_aware)
        projected_dim = input_dim * 2 if self.missing_aware else input_dim

        # Every physical agent is independently projected into the common
        # latent agent space used by the interaction transformer.
        self.network = nn.Sequential(
            nn.Linear(projected_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(self, x):
        if self.missing_aware:
            missing = ~torch.isfinite(x)
            x = torch.cat(
                (
                    torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0),
                    missing.to(x.dtype),
                ),
                dim=-1,
            )

        return self.network(x)


class PairwiseGeometry(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('geometry_scale', LGPSScaler.GEOMETRY_SCALE.clone(), persistent=False)

    def geometry_states(self, ball, players, goals):
        # Geometry only needs position and velocity.
        # Player orientation and other state still remain available in each
        # player's learned stream representation.
        ball = ball[..., :6]
        players = _stack_entities(players)[..., :6]
        goals = _stack_entities(goals)

        # Goals are stationary entities, so their velocity is always zero.
        goal_states = torch.cat(
            (goals[..., :3], torch.zeros_like(goals[..., :3])),
            dim=-1,
        )

        # Shape: [batch, 9 agents, 6 physical geometry features]
        return torch.cat(
            (ball.unsqueeze(1), players, goal_states),
            dim=1,
        )

    def forward(self, ball, players, goals):
        x = self.geometry_states(ball, players, goals)
        valid = torch.isfinite(x).all(dim=-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        position = x[..., :3]
        velocity = x[..., 3:6]

        # Broadcasting creates every ordered source -> target pair.
        source_position = position.unsqueeze(2)
        target_position = position.unsqueeze(1)
        source_velocity = velocity.unsqueeze(2)
        target_velocity = velocity.unsqueeze(1)

        relative_position = target_position - source_position
        relative_velocity = target_velocity - source_velocity

        # Scalar pairwise geometry.
        distance = torch.linalg.vector_norm(
            relative_position,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

        relative_speed = torch.linalg.vector_norm(
            relative_velocity,
            dim=-1,
            keepdim=True,
        )

        direction = relative_position / distance

        closing_speed = -(
            relative_velocity * direction
        ).sum(
            dim=-1,
            keepdim=True,
        )

        source_speed_toward_target = (
            source_velocity * direction
        ).sum(
            dim=-1,
            keepdim=True,
        )

        target_speed_toward_source = -(
            target_velocity * direction
        ).sum(
            dim=-1,
            keepdim=True,
        )

        velocity_alignment = F.cosine_similarity(
            source_velocity.expand_as(relative_position),
            target_velocity.expand_as(relative_position),
            dim=-1,
            eps=1e-6,
        ).unsqueeze(-1)

        angle_xy = torch.atan2(
            relative_position[..., 1],
            relative_position[..., 0],
        ).unsqueeze(-1)
        angle_xz = torch.atan2(
            relative_position[..., 2],
            relative_position[..., 0],
        ).unsqueeze(-1)
        angle_yz = torch.atan2(
            relative_position[..., 2],
            relative_position[..., 1],
        ).unsqueeze(-1)

        # A demolished player has no physical location. Suppress geometry for
        # every edge incident to that entity; its player stream still carries
        # demoed, on_field, respawn_timer, and per-feature missingness.
        valid_pair = valid.unsqueeze(2) & valid.unsqueeze(1)

        # Shape: [batch, 9, 9, 15]
        geometry = torch.cat(
            (
                relative_position,
                relative_velocity,
                distance,
                relative_speed,
                closing_speed,
                source_speed_toward_target,
                target_speed_toward_source,
                velocity_alignment,
                angle_xy,
                angle_xz,
                angle_yz,
            ),
            dim=-1,
        )
        geometry = torch.where(
            valid_pair.unsqueeze(-1), geometry, torch.zeros_like(geometry)
        )

        # Keep physical magnitudes in a numerically stable range for AMP.
        return geometry / self.geometry_scale


# Extra features are edge-local. Each block has its own input weights in
# geometry_bias; no engineered feature is appended to an entity stream.
RELATION_NAMES = (
    "player_ball", "player_own_goal", "player_opposing_goal",
    "player_teammate", "player_opponent",
    "player_nearest_teammate", "player_nearest_opponent",
)
RELATION_FEATURES = (
    "distance", "center_xy", "center_xz", "center_yz",
    "nose_xy", "nose_xz", "nose_yz",
    "center_xy_sin", "center_xz_sin", "center_yz_sin",
    "center_xy_cos", "center_xz_cos", "center_yz_cos",
    "nose_xy_sin", "nose_xz_sin", "nose_yz_sin",
    "nose_xy_cos", "nose_xz_cos", "nose_yz_cos",
)
# The width follows the relation groups. It is never selected independently.
BASE_GEOMETRY_WIDTH = 15
EXPANDED_GEOMETRY_WIDTH = BASE_GEOMETRY_WIDTH + len(RELATION_NAMES) * len(RELATION_FEATURES) + 2 * 4


def geometry_width(expanded_geometry):
    return EXPANDED_GEOMETRY_WIDTH if expanded_geometry else BASE_GEOMETRY_WIDTH

def shuffle_player_slots(players, teams, mask, start):
    # Permute all six slots, including padding, independently for every frame.
    order = torch.rand_like(players[..., 0], dtype=torch.float32).topk(6, dim=1).indices
    players = players.gather(1, order.unsqueeze(-1).expand_as(players))

    def reorder(values, offset):
        slots = values[:, offset:offset + 6].gather(1, order)
        return torch.cat((values[:, :offset], slots, values[:, offset + 6:]), dim=1)

    # Teams are packed by configured entity group, masks always use the full layout.
    return players, reorder(teams, start), None if mask is None else reorder(mask, 1), order


def canonicalize_orientation(state):
    # Use a unit xyzw quaternion with positive w, breaking half-turn ties by x, y, z.
    q = state[..., 9:13]
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    unit = q / norm.clamp_min(1e-8)
    x, y, z, w = unit.unbind(-1)
    pivot = torch.where(w != 0, w, torch.where(x != 0, x, torch.where(y != 0, y, z)))
    canonical = torch.where(pivot[..., None] < 0, -unit, unit)
    # Keep padding and missing-feature indicators intact.
    valid = torch.isfinite(norm) & (norm > 1e-8)
    return torch.cat((state[..., :9], torch.where(valid, canonical, q), state[..., 13:]), dim=-1)


class RelationalGeometry(PairwiseGeometry):
    def __init__(self, expanded_geometry=False, pad_count=34):
        super().__init__()
        self.expanded_geometry = bool(expanded_geometry)
        self.pad_count = pad_count
        self.include_boosts = pad_count > 0

    def forward(self, ball, players, goals, boosts, entity_teams, core_mask=None, pad_mask=None):
        core = super().forward(ball, players, goals)
        batch = ball.shape[0]
        # Only ball, players and goals use the wide core features. Boosts
        # retain their own directed geometry and the full attention mask.
        entity_count = 9 + self.pad_count
        geometry = core.new_zeros(batch, 9, 9, geometry_width(self.expanded_geometry))
        geometry[:, :9, :9, :BASE_GEOMETRY_WIDTH] = core
        states = self.geometry_states(ball, players, goals)
        pos = torch.nan_to_num(states[..., :3])
        live = (players[..., PLAYER_FEATURES.index("on_field")] > 0.5)
        live = live & ~(players[..., PLAYER_FEATURES.index("demoed")] > 0.5)
        live = live & torch.isfinite(players[..., :3]).all(-1)
        valid = torch.cat((torch.ones(batch, 1, device=ball.device, dtype=torch.bool),
                           live, torch.ones(batch, 2, device=ball.device, dtype=torch.bool)), 1)
        # Keep masked players in attention without assigning physical positions.
        pad_active = live
        if core_mask is not None:
            valid = valid & ~core_mask
            pad_active = live | core_mask[:, 1:7]

        geometry[:, :9, :9, :BASE_GEOMETRY_WIDTH] *= (valid[:, :, None] & valid[:, None, :])[..., None]

        pad_geometry = None
        allowed = torch.zeros(batch, entity_count, entity_count, device=ball.device, dtype=torch.bool)
        allowed[:, :9, :9] = True

        if self.include_boosts:
            pad_delta = boosts[:, None, :, :2] - pos[:, 1:7, None, :2]
            if core_mask is not None:
                hidden = core_mask[:, 1:7, None] | pad_mask[:, None, :]
                pad_delta = pad_delta.masked_fill(hidden[..., None], 0.0)

            pad_position = torch.cat((pad_delta / 5000.0,
                                      pad_delta.norm(dim=-1, keepdim=True)/5000.0), -1)
            # Both directions use player-major layout until after projection.
            reverse = pad_position * core.new_tensor([-1., -1., 1.])
            pad_geometry = torch.stack((pad_position, reverse))
            allowed[:, 1:7, 9:] = pad_active[:, :, None]
            allowed[:, 9:, 1:7] = pad_active[:, None, :]

        if not self.expanded_geometry:
            return geometry, pad_geometry, allowed

        q = torch.nan_to_num(players[..., 9:13])
        q = F.normalize(q, dim=-1)
        x, y, z, w = q.unbind(-1)
        forward = torch.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)), -1)
        nose = pos[:, 1:7] + 59.0 * forward
        delta = pos[:, None, :, :] - pos[:, 1:7, None, :]
        nose_delta = pos[:, None, :, :] - nose[:, :, None, :]

        def angles(v):
            # Avoid undefined atan2 gradients at coincident points.
            safe = torch.where(v.abs().sum(-1, keepdim=True) > 0, v,
                               v.new_tensor([1.0, 0.0, 0.0]))
            return torch.stack((torch.atan2(safe[..., 1], safe[..., 0]),
                                torch.atan2(safe[..., 2], safe[..., 0]),
                                torch.atan2(safe[..., 2], safe[..., 1] + 1e-8)), -1)

        center_a, nose_a = angles(delta), angles(nose_delta)
        relation = torch.cat((delta.norm(dim=-1, keepdim=True)/6000.0,
                              center_a, nose_a, center_a.sin(), center_a.cos(),
                              nose_a.sin(), nose_a.cos()), -1)
        teams = entity_teams[:, 1:7]
        same = teams[:, :, None] == teams[:, None, :]
        identity = torch.eye(6, device=ball.device, dtype=torch.bool)
        masks = torch.zeros(batch, len(RELATION_NAMES), 6, 9, device=ball.device, dtype=torch.bool)
        masks[:, 0, :, 0] = True
        masks[:, 1, :, 7] = teams == 0
        masks[:, 1, :, 8] = teams == 1
        masks[:, 2, :, 7] = teams == 1
        masks[:, 2, :, 8] = teams == 0
        masks[:, 3, :, 1:7] = same & ~identity
        masks[:, 4, :, 1:7] = ~same & (teams[:, :, None] < 2) & (teams[:, None, :] < 2)
        masks = masks & live[:, None, :, None] & valid[:, None, None, :]
        distance = delta[..., 1:7, :].norm(dim=-1)

        for group, base in ((5, 3), (6, 4)):
            candidates = masks[:, base, :, 1:7]
            distances = distance.masked_fill(~candidates, float("inf"))
            minimum = distances.amin(-1, keepdim=True)
            # Include tied nearest players to preserve permutation equivariance.
            masks[:, group, :, 1:7] = candidates & (distances == minimum)

        for group in range(len(RELATION_NAMES)):
            start = BASE_GEOMETRY_WIDTH + group * len(RELATION_FEATURES)
            geometry[:, 1:7, :9, start:start+len(RELATION_FEATURES)] = torch.where(
                masks[:, group, :, :, None], relation, 0.0)

        ball_delta = pos[:, 1:7] - pos[:, :1]
        ball_rel = torch.cat((ball_delta.norm(dim=-1, keepdim=True)/6000.0,
                              angles(ball_delta)), -1)

        for team in (0, 1):
            candidates = live & (teams == team) & valid[:, :1]
            distances = ball_delta.norm(dim=-1).masked_fill(~candidates, float("inf"))
            nearest = candidates & (distances == distances.amin(-1, keepdim=True))
            start = BASE_GEOMETRY_WIDTH + len(RELATION_NAMES) * len(RELATION_FEATURES) + team * 4
            geometry[:, 0, 1:7, start:start+4] = torch.where(nearest[..., None], ball_rel, 0.0)

        return geometry, pad_geometry, allowed

class LGPSAttention(nn.Module):
    def __init__(self, d_model, num_heads, expanded_geometry, pairwise_rank, dropout,
                 include_boosts=True, attention_mode="standard", *, pairwise_fp32=False, player_start=1):
        super().__init__()

        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        if pairwise_rank <= 0:
            raise ValueError("pairwise_rank must be positive")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.pairwise_rank = pairwise_rank
        self.attention_mode = attention_mode
        self.pairwise_fp32 = pairwise_fp32
        self.player_start = player_start
        self.onnx_export = False
        self.capture_attention = False
        self.last_attention = None
        self.capture_bias = False
        self.last_bias = None
        self.last_geometry_bias = None
        self.last_pairwise_bias = None

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)

        if attention_mode == "relational":
            # Optional relation and state biases define relational attention.
            self.geometry_bias = nn.Sequential(
                nn.Linear(geometry_width(expanded_geometry), d_model),
                nn.GELU(),
                nn.Linear(d_model, num_heads),
            )
            self.pairwise_source = nn.Linear(d_model, num_heads * pairwise_rank)
            self.pairwise_target = nn.Linear(d_model, num_heads * pairwise_rank)
            self.pairwise_source_role = nn.Linear(13, num_heads)
            self.pairwise_target_role = nn.Linear(13, num_heads)
            self.pairwise_scale = nn.Parameter(torch.full((num_heads,), 0.1))

            # Geometry begins as a zero residual in relational mode.
            geometry_output = self.geometry_bias[-1]
            nn.init.zeros_(geometry_output.weight)
            nn.init.zeros_(geometry_output.bias)
            self.pad_geometry_bias = (
                nn.Sequential(nn.Linear(3, d_model), nn.GELU(), nn.Linear(d_model, num_heads))
                if include_boosts else None
            )

            if self.pad_geometry_bias is not None:
                nn.init.zeros_(self.pad_geometry_bias[-1].weight)
                nn.init.zeros_(self.pad_geometry_bias[-1].bias)
        else:
            self.geometry_bias = None
            self.pairwise_source = None
            self.pairwise_target = None
            self.pairwise_source_role = None
            self.pairwise_target_role = None
            self.register_parameter("pairwise_scale", None)
            self.pad_geometry_bias = None

        self.dropout = nn.Dropout(dropout)

    def pairwise_state_features(
        self,
        streams,
        entity_type_features,
        entity_team_features,
        entity_role_features,
    ):
        features = entity_type_features, entity_team_features, entity_role_features
        device_type = streams.device.type
        if (self.pairwise_fp32 and torch.is_autocast_enabled(device_type)
                and torch.get_autocast_dtype(device_type) == torch.float16):
            # The unscaled dot product can overflow in FP16 even when the
            # final bias fits. Its infinity poisons the scale's backward pass.
            with torch.autocast(device_type=device_type, enabled=False):
                return self._pairwise_state_features(streams.float(), *features)
        return self._pairwise_state_features(streams, *features)

    def _pairwise_state_features(
        self,
        streams,
        entity_type_features,
        entity_team_features,
        entity_role_features,
    ):
        # The previous FP32 casts
        # duplicated large pairwise tensors and defeated mixed precision.
        # Pairwise logits must remain defined even when a partially observed
        # entity carries NaN/Inf fields. Entity encoders expose missingness in
        # their stream features; this path treats non-finite learned values as
        # a neutral zero contribution instead of contaminating an attention row.
        batch_size, entity_count, _ = streams.shape
        source = self.pairwise_source(streams).view(
            batch_size,
            entity_count,
            self.num_heads,
            self.pairwise_rank,
        )
        target = self.pairwise_target(streams).view(
            batch_size,
            entity_count,
            self.num_heads,
            self.pairwise_rank,
        )
        bilinear = torch.einsum(
            "bnhr,bmhr->bhnm",
            source,
            target,
        ) * (self.pairwise_rank ** -0.5)

        semantic = torch.cat(
            (
                entity_type_features,
                entity_team_features,
                entity_role_features,
            ),
            dim=-1,
        ).reshape(batch_size, entity_count, -1)
        source_role = self.pairwise_source_role(semantic).permute(0, 2, 1)
        target_role = self.pairwise_target_role(semantic).permute(0, 2, 1)
        pairwise = (
            bilinear
            + source_role.unsqueeze(-1)
            + target_role.unsqueeze(-2)
        )
        return torch.nan_to_num(
            pairwise
            * self.pairwise_scale.view(1, self.num_heads, 1, 1)
        , nan=0.0, posinf=0.0, neginf=0.0).permute(0, 2, 3, 1)

    def static_geometry_bias(self, geometry, pad_geometry, core_count):
        # Inputs are sanitized once per frame and shared across blocks.
        core_bias = self.geometry_bias(geometry)
        if pad_geometry is None:
            return core_bias

        assert self.pad_geometry_bias is not None
        batch, pads = geometry.size(0), pad_geometry.size(3)
        count = core_count + pads
        bias = core_bias.new_zeros(batch, count, count, self.num_heads)
        bias[:, :core_count, :core_count] = core_bias

        # Ball/goal-to-pad edges are always masked. Preserve their projected
        # zero-feature values for diagnostics and the no-player layout.
        if self.capture_bias or self.player_start is None:
            empty = self.pad_geometry_bias(pad_geometry.new_zeros(1, 3))
            bias[:, :core_count, core_count:] = empty
            bias[:, core_count:, :core_count] = empty
        if self.player_start is not None:
            players = slice(self.player_start, self.player_start + 6)
            forward, reverse = self.pad_geometry_bias(pad_geometry).unbind(0)
            bias[:, players, core_count:] = forward
            bias[:, core_count:, players] = reverse.transpose(1, 2)
        return bias

    def forward(
        self,
        streams,
        geometry,
        entity_type_features,
        entity_team_features,
        entity_role_features,
        pad_geometry, allowed, core_count, static_geometry_bias=None,
        *, mask_standard=False,
    ):
        streams = torch.nan_to_num(streams, nan=0.0, posinf=0.0, neginf=0.0)
        batch_size, entity_count = streams.shape[:2]
        queries = self.q(streams).view(
            batch_size,
            entity_count,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        keys = self.k(streams).view(
            batch_size,
            entity_count,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)
        values = self.v(streams).view(
            batch_size,
            entity_count,
            self.num_heads,
            self.head_dim,
        ).transpose(1, 2)

        if self.attention_mode == "relational":
            pairwise_features = self.pairwise_state_features(
                streams[:, :core_count],
                entity_type_features[:, :core_count],
                entity_team_features[:, :core_count],
                entity_role_features[:, :core_count],
            )
            geometry_bias = static_geometry_bias

            if geometry_bias is None:
                geometry_bias = self.static_geometry_bias(geometry, pad_geometry, core_count)

            if entity_count == core_count:
                edge_bias = geometry_bias + pairwise_features
                state_bias = pairwise_features
            else:
                state_bias = geometry_bias.new_zeros(batch_size, entity_count, entity_count, self.num_heads)
                state_bias[:, :core_count, :core_count] = pairwise_features
                edge_bias = geometry_bias + state_bias

            self.last_bias = edge_bias.detach() if self.capture_bias else None
            self.last_geometry_bias = geometry_bias.detach() if self.capture_bias else None
            self.last_pairwise_bias = state_bias.detach() if self.capture_bias else None
            bias = edge_bias.permute(0, 3, 1, 2).to(queries.dtype)
            bias = bias.masked_fill(~allowed[:, None], float("-inf"))
        else:
            # Standard all-token self-attention: no physical or learned
            # pairwise additive bias and no relation-derived edge mask.
            bias = allowed[:, None] if mask_standard else None
            self.last_bias = None
            self.last_geometry_bias = None
            self.last_pairwise_bias = None

        allowed_rows = allowed.any(-1, keepdim=True)
        if self.capture_attention:
            # Diagnostic path used by lgps.visualize. Keep the normal
            # fused attention path unchanged unless explicitly enabled.
            scores = torch.matmul(queries, keys.transpose(-2, -1)) * (self.head_dim ** -0.5)

            if bias is not None:
                if bias.dtype == torch.bool:
                    scores = scores.masked_fill(~bias, float("-inf"))
                else:
                    scores = scores + bias

            scores = scores.masked_fill(~allowed_rows[:, None], 0)
            self.last_attention = (scores.softmax(dim=-1) * allowed_rows[:, None]).detach()
        else:
            self.last_attention = None

        attended = F.scaled_dot_product_attention(
            queries,
            keys,
            values,
            attn_mask=bias,
            dropout_p=(
                self.dropout.p
                if self.training
                else 0.0
            ),
        )

        if self.onnx_export:
            # Explicit head concatenation avoids an invalid view generated by
            # the ONNX exporter for transposed attention output.
            flattened = torch.cat(tuple(attended[:, head] for head in range(self.num_heads)), dim=-1)
        else:
            flattened = attended.transpose(1, 2).reshape(batch_size, entity_count, self.d_model)

        output = self.out(flattened)
        return output * allowed_rows


class LGPSTransformerBlock(nn.Module):
    def __init__(self, config, *, pairwise_fp32=False):
        super().__init__()

        entities = normalize_model_entities(config.model_entities)
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attention = LGPSAttention(
            config.d_model,
            config.num_heads,
            config.expanded_geometry,
            config.pairwise_rank,
            config.dropout,
            include_boosts=("big_boosts" in entities or "small_boosts" in entities),
            attention_mode=config.attention_mode,
            player_start=int("ball" in entities) if "players" in entities else None,
            pairwise_fp32=pairwise_fp32,
        )
        self.norm2 = nn.LayerNorm(config.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(config.d_model, config.ff_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.ff_dim, config.d_model),
            nn.Dropout(config.dropout),
        )

    def forward(
        self,
        streams,
        geometry,
        entity_type_features,
        entity_team_features,
        entity_role_features,
        pad_geometry, allowed, core_count, static_geometry_bias=None,
        *, mask_standard=False,
    ):
        normalized = self.norm1(streams)
        updates = self.attention(
            normalized,
            geometry,
            entity_type_features,
            entity_team_features,
            entity_role_features,
            pad_geometry, allowed, core_count, static_geometry_bias, mask_standard=mask_standard,
        )
        streams = streams + updates
        return streams + self.ffn(self.norm2(streams))

class LearnedQueryPooling(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()

        # This trainable query learns what information must be extracted
        # from the final set of nine contextualized agents.
        self.query = nn.Parameter(
            torch.randn(
                1,
                1,
                d_model,
            ) * 0.02
        )

        self.norm = nn.LayerNorm(d_model)

        self.attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, streams):
        # Pooling is intentionally delayed until after every multi-agent
        # interaction block has completed.
        agents = self.norm(streams)
        query = self.query.expand(
            agents.shape[0],
            -1,
            -1,
        )

        pooled, _ = self.attention(
            query,
            agents,
            agents,
            need_weights=False,
        )

        return pooled[:, 0]


def _present_players(players):
    return ((players[..., PLAYER_FEATURES.index("on_field")] > 0.5)
            | (players[..., PLAYER_FEATURES.index("demoed")] > 0.5))


ENTITY_MASK_SLICES = {
    "ball": slice(0, 1), "players": slice(1, 7), "goals": slice(7, 9),
    "big_boosts": slice(9, 15), "small_boosts": slice(15, 43), "context": slice(43, 44),
}


def masking_entities(entity_masking, model_entities="all"):
    if entity_masking is None or (isinstance(entity_masking, (list, tuple)) and not entity_masking):
        return ()
    if isinstance(entity_masking, str) and entity_masking != "all":
        entity_masking = [entity_masking]
    selected = normalize_model_entities(entity_masking)
    available = normalize_model_entities(model_entities)
    return tuple(name for name in selected if name in available)


def sample_entity_mask(players, entity_masking="all", model_entities="all", *, generator=None):
    # Use the full entity order even when the model selects a subset.
    # Ball, six players, two goals, six big pads, 28 small pads, context.
    selected = masking_entities(entity_masking, model_entities)
    if not selected:
        return torch.zeros(players.shape[0], 44, dtype=torch.bool, device=players.device)
    # Each frame draws independent probabilities for each entity type.
    # Sharing a probability only within a type makes its hidden count uniform.
    probs = torch.rand(players.shape[0], len(ENTITY_MASK_SLICES),
                       device=players.device, generator=generator)
    draws = torch.rand(players.shape[0], 44, device=players.device, generator=generator)
    mask = torch.zeros_like(draws, dtype=torch.bool)
    for i, (name, columns) in enumerate(ENTITY_MASK_SLICES.items()):
        if name in selected:
            mask[:, columns] = draws[:, columns] < probs[:, i:i + 1]
    mask[:, 1:7] &= _present_players(players)
    return mask


class LGPSTransformer(nn.Module):
    def __init__(self, config: LGPSModelConfig = LGPSModelConfig(), aux_tasks=None):
        super().__init__()
        self.config = config
        self.model_entities = normalize_model_entities(config.model_entities)

        entity_indices = torch.tensor(
            ([0] if "ball" in self.model_entities else [])
            + (list(range(1, 7)) if "players" in self.model_entities else [])
            + ([7, 8] if "goals" in self.model_entities else [])
            + (list(range(9, 15)) if "big_boosts" in self.model_entities else [])
            + (list(range(15, 43)) if "small_boosts" in self.model_entities else []),
            dtype=torch.long,
        )
        self.core_count = sum(index < 9 for index in entity_indices.tolist())
        self.register_buffer('entity_indices', entity_indices, persistent=False)
        self.register_buffer('geometry_indices', torch.tensor(
            [index for index in entity_indices.tolist() if index < 9]
            + list(range(9, 9 + len(entity_indices) - self.core_count)),
            dtype=torch.long,
        ), persistent=False)
        self.register_buffer('ball_scale', LGPSScaler.BALL_SCALE.clone(), persistent=False)
        self.register_buffer('player_scale', LGPSScaler.PLAYER_SCALE.clone(), persistent=False)
        self.register_buffer('goal_scale', LGPSScaler.GOAL_SCALE.clone(), persistent=False)
        self.register_buffer('context_scale', LGPSScaler.CONTEXT_SCALE.clone(), persistent=False)

        # Ball, player, and goal entities have different raw feature spaces.
        # All six players share one player encoder so player slots do not
        # receive separate learned physics.
        self.ball_stream = (
            LGPSAgent(len(BALL_FEATURES), config.d_model)
            if "ball" in self.model_entities else None
        )
        self.player_stream = (
            LGPSAgent(len(PLAYER_FEATURES), config.d_model, missing_aware=True)
            if "players" in self.model_entities else None
        )
        self.goal_stream = (
            LGPSAgent(len(GOAL_FEATURES), config.d_model)
            if "goals" in self.model_entities else None
        )
        self.big_boost_stream = (
            LGPSAgent(7, config.d_model)
            if "big_boosts" in self.model_entities else None
        )
        self.small_boost_stream = (
            LGPSAgent(7, config.d_model)
            if "small_boosts" in self.model_entities else None
        )
        # Context uses a dedicated encoder and needs no spatial type or team embedding.
        self.context_token = (
            LGPSAgent(len(CONTEXT_FEATURES), config.d_model)
            if "context" in self.model_entities else None
        )

        # Type embeddings identify ball/player/goal.
        self.type_embedding = nn.Embedding(
            4,
            config.d_model,
        )

        # Team embeddings identify blue/orange/neutral.
        self.team_embedding = nn.Embedding(
            3,
            config.d_model,
        )

        # Relation geometry is only constructed for the optional relational mode.
        self.geometry = (
            RelationalGeometry(
                expanded_geometry=config.expanded_geometry,
                pad_count=len(self.entity_indices) - self.core_count,
            )
            if config.attention_mode == "relational" else None
        )

        self.blocks = nn.ModuleList(
            [
                LGPSTransformerBlock(config)
                for _ in range(config.num_blocks)
            ]
        )
        self.loops_per_block = config.loops_per_block
        self.loop_embeddings = nn.Parameter(
            torch.zeros(
                config.num_blocks * config.loops_per_block,
                config.d_model,
            )
        )

        # A learned query summarizes the final configured entity state only after
        # all inter-agent communication has taken place.
        self.pool = LearnedQueryPooling(
            config.d_model,
            config.num_heads,
            config.dropout,
        )

        self.head = nn.Sequential(
            nn.LayerNorm(config.d_model),
            nn.Linear(
                config.d_model,
                config.d_model,
            ),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(
                config.d_model,
                config.num_outputs,
            ),
        )
        aux_settings = configured_aux_tasks(aux_tasks)
        self.aux_task_settings = aux_settings
        self.aux_tasks = frozenset(aux_settings)

        if self.aux_tasks and "players" not in self.model_entities:
            raise ValueError('LGPS auxiliary tasks require players in model_entities')

        self.ball_state_aux = (
            aux_settings[LGPSBallStateAux].build(config.d_model)
            if LGPSBallStateAux in aux_settings else LGPSBallStateAux(config.d_model, ())
        )
        self.next_touch_aux = (
            aux_settings[LGPSNextTouchAux].build(config.d_model)
            if LGPSNextTouchAux in aux_settings else LGPSNextTouchAux(config.d_model)
        )

        for task, head in ((LGPSBallStateAux, self.ball_state_aux),
                           (LGPSNextTouchAux, self.next_touch_aux)):
            if task not in self.aux_tasks:
                head.requires_grad_(False)

        self.player_entity_positions = torch.tensor(
            [index for index, entity in enumerate(self.entity_indices.tolist()) if 1 <= entity <= 6],
            dtype=torch.long,
        )

        # One learned vector per encoder. Players share a vector across both teams.
        mask_types = torch.tensor([0] + [1] * 6 + [2] * 2 + [3] * 6 + [4] * 28)
        self.register_buffer('mask_types', mask_types[entity_indices], persistent=False)
        self.mask_embedding = nn.Embedding(5, config.d_model)
        self.mask_norm = nn.LayerNorm(config.d_model, elementwise_affine=False)
        # Initialize shared parameters identically for paired seeded runs.
        if config.readout == "ball":
            if "ball" not in self.model_entities:
                raise ValueError("Ball readout requires the ball token")
            self.pool = None
        elif config.readout != "pool":
            raise ValueError("readout must be 'pool' or 'ball'")

    def encode_streams(self, ball, players, goals, big_boosts, small_boosts, entity_types, entity_teams,
                       hidden=None):
        streams = []

        if "ball" in self.model_entities:
            streams.append(self.ball_stream(ball.float() / self.ball_scale).unsqueeze(1))

        if "players" in self.model_entities:
            player_embedding = self.player_stream(players.float() / self.player_scale)
            streams.append(player_embedding)

        if "goals" in self.model_entities:
            streams.append(self.goal_stream(goals.float() / self.goal_scale))

        if "big_boosts" in self.model_entities:
            if big_boosts is None:
                raise ValueError("big_boosts must be supplied when selected")

            streams.append(self.big_boost_stream(
                big_boosts / big_boosts.new_tensor([5000., 5000., 5000., 1., 1., 1., 10.])))

        if "small_boosts" in self.model_entities:
            if small_boosts is None:
                raise ValueError("small_boosts must be supplied when selected")

            streams.append(self.small_boost_stream(
                small_boosts / small_boosts.new_tensor([5000., 5000., 5000., 1., 1., 1., 4.])))

        streams = torch.cat(streams, dim=1)

        if hidden is not None:
            masked = self.mask_norm(self.mask_embedding(self.mask_types)).to(streams.dtype)
            streams = torch.where(hidden[..., None], masked, streams)

        return streams + self.type_embedding(entity_types)[None] + self.team_embedding(entity_teams)

    def forward(self, ball, players, goals, entity_types, entity_teams, game_context,
                big_boosts=None, small_boosts=None, return_aux=False, entity_mask=None,
                player_history=None, return_players=False):
        if entity_types.ndim == 2:
            entity_types = entity_types[0]

        if entity_types.numel() != len(self.entity_indices):
            raise ValueError("entity_types must match model_entities")

        if "big_boosts" in self.model_entities and (big_boosts is None or big_boosts.shape[-2:] != (6, 7)):
            raise ValueError("big_boosts must have shape (..., 6, 7) when selected")

        if "small_boosts" in self.model_entities and (small_boosts is None or small_boosts.shape[-2:] != (28, 7)):
            raise ValueError("small_boosts must have shape (..., 28, 7) when selected")

        if ball.ndim != 2:
            raise ValueError("LGPS accepts one current frame per example; temporal input sequences are not supported")

        batch = ball.shape[0]
        entity_count = len(self.entity_indices)

        if entity_teams.ndim == 1:
            entity_teams = entity_teams.view(1, entity_count).expand(batch, -1)
        elif entity_teams.ndim == 2:
            if entity_teams.shape != (batch, entity_count):
                raise ValueError("entity_teams must describe every configured entity in each frame")
        else:
            raise ValueError("entity_teams must have shape (entities,) or (batch, entities)")

        # Shared boundary for cached training batches, inference and exported models.
        ball = canonicalize_orientation(ball)
        players = canonicalize_orientation(players)
        if entity_mask is not None and (entity_mask.dtype != torch.bool or entity_mask.shape != (batch, 44)):
            raise ValueError("entity_mask must be a boolean tensor of shape (batch, 44)")
        order = None
        if self.training and not return_players and "players" in self.model_entities:
            players, entity_teams, entity_mask, order = shuffle_player_slots(
                players, entity_teams, entity_mask, int("ball" in self.model_entities)
            )
        if self.blocks[0].attention.capture_attention and "players" in self.model_entities:
            indices = torch.arange(entity_count, device=players.device).expand(batch, -1)
            if order is not None:
                start = int("ball" in self.model_entities)
                indices = indices.clone()
                indices[:, start:start + 6] = order.argsort(dim=1) + start
            self.diagnostic_indices = indices

        # Remove raw state before encoding and nearest-player selection.
        hidden = None
        if entity_mask is not None:
            # Explicit masks may cover padded roster slots in smaller playlists.
            entity_mask = entity_mask.clone()
            entity_mask[:, 1:7] &= _present_players(players)
            hidden = entity_mask.index_select(1, self.entity_indices)
            ball = ball.masked_fill(entity_mask[:, :1], 0.0)
            players = players.masked_fill(entity_mask[:, 1:7, None], 0.0)
            goals = goals.masked_fill(entity_mask[:, 7:9, None], 0.0)
            game_context = game_context.masked_fill(entity_mask[:, 43:], 0.0)

            if big_boosts is not None:
                big_boosts = big_boosts.masked_fill(entity_mask[:, 9:15, None], 0.0)

            if small_boosts is not None:
                small_boosts = small_boosts.masked_fill(entity_mask[:, 15:43, None], 0.0)

        current = self.encode_streams(
            ball, players, goals, big_boosts, small_boosts, entity_types, entity_teams, hidden,
        )
        if player_history is not None:
            # A masked coalition member must also lose its entire history.
            if entity_mask is not None:
                player_history = player_history.masked_fill(entity_mask[:, 1:7, None], 0)
            current = current.index_add(1, self.player_entity_positions.to(current.device),
                                        player_history.to(current.dtype))
        current_boosts = None if big_boosts is None and small_boosts is None else torch.cat(
            tuple(value for value in (big_boosts, small_boosts) if value is not None), dim=1)

        if self.config.attention_mode == "relational":
            with torch.autocast(device_type=ball.device.type, enabled=False):
                full_teams = entity_teams.new_full((batch, 43), 2)
                full_teams[:, self.entity_indices] = entity_teams
                geometry, pad_geometry, allowed = self.geometry(
                    ball.float(), players.float(), goals.float(),
                    current_boosts.float() if current_boosts is not None else None, full_teams,
                    core_mask=None if entity_mask is None else entity_mask[:, :9],
                    pad_mask=None if hidden is None else hidden[:, self.core_count:],
                )

            # The default layout already has all nine core tokens in order.
            # Boost slots are packed by selection, even for small boosts alone.
            if self.core_count != 9:
                selected = self.geometry_indices
                core = selected[:self.core_count]
                geometry = geometry.index_select(1, core).index_select(2, core)
                allowed = allowed.index_select(1, selected).index_select(2, selected)
            geometry = torch.nan_to_num(geometry, nan=0.0, posinf=0.0, neginf=0.0).to(current.dtype)
            if pad_geometry is not None:
                pad_geometry = torch.nan_to_num(pad_geometry, nan=0.0, posinf=0.0, neginf=0.0).to(current.dtype)
        else:
            geometry = pad_geometry = None
            allowed = torch.ones(
                batch, entity_count, entity_count, device=ball.device, dtype=torch.bool
            )

        # Context participates in attention but has no physical geometry.
        mask_context = self.context_token is not None and entity_mask is not None
        if self.context_token is not None:
            context = self.context_token(game_context.float() / self.context_scale)
            current = torch.cat((current, context.unsqueeze(1)), dim=1)
            active = allowed.any(dim=-1)
            visible = (~entity_mask[:, 43:44] if mask_context
                       else torch.ones_like(active[:, :1]))
            allowed = torch.cat((allowed, (active & visible).unsqueeze(-1)), dim=2)
            allowed = torch.cat((allowed, torch.cat((active, visible), dim=1).unsqueeze(1)), dim=1)

        types = F.one_hot(entity_types, num_classes=4).float().expand(batch, -1, -1)
        teams = F.one_hot(entity_teams, num_classes=3).float()
        role_ids = torch.where(entity_types == 0, 0, torch.where(entity_types == 1, 1 + entity_teams,
                   torch.where(entity_types == 2, 3 + entity_teams, 5)))
        roles = F.one_hot(role_ids, num_classes=6).float()
        loop_index = 0

        # Zero displacement has a learned, nonzero projection. Suppress the
        # projected bias on both directions of every hidden physical edge.
        hidden_edges = None
        if hidden is not None and geometry is not None:
            hidden_edges = (hidden[:, :, None] | hidden[:, None, :]).unsqueeze(-1)

        for block in self.blocks:
            static_geometry_bias = (
                block.attention.static_geometry_bias(geometry, pad_geometry, self.core_count)
                if self.config.attention_mode == "relational" else None
            )

            if static_geometry_bias is not None and hidden_edges is not None:
                static_geometry_bias = static_geometry_bias.masked_fill(hidden_edges, 0.0)
            if static_geometry_bias is not None and self.context_token is not None:
                static_geometry_bias = F.pad(static_geometry_bias, (0, 0, 0, 1, 0, 1))

            for _ in range(self.loops_per_block):
                state = current + self.loop_embeddings[loop_index].view(1, 1, -1)
                current = block(state, geometry, types, teams, roles, pad_geometry, allowed,
                                self.core_count, static_geometry_bias, mask_standard=mask_context)
                loop_index += 1

        shared = current[:, :self.core_count]
        if return_players:
            return shared.index_select(1, self.player_entity_positions.to(shared.device))
        pooled = shared[:, 0] if self.pool is None else self.pool(shared)
        logits = self.head(pooled)

        if return_aux and self.aux_tasks:
            positions = self.player_entity_positions.to(shared.device)
            player_streams = shared.index_select(1, positions)
            auxiliary = {}

            if LGPSBallStateAux in self.aux_tasks:
                auxiliary.update(self.ball_state_aux(pooled))

            if LGPSNextTouchAux in self.aux_tasks:
                # Next-touch labels refer to the source roster, even across future frames.
                if order is not None:
                    inverse = order.argsort(dim=1)
                    player_streams = player_streams.gather(1, inverse.unsqueeze(-1).expand_as(player_streams))
                auxiliary['next_touch'] = self.next_touch_aux(player_streams, pooled)

            return logits, auxiliary, shared

        return logits


def load_lgps_checkpoint(checkpoint_path, map_location='cpu'):
    import os
    import pickle
    from pathlib import PurePosixPath, PureWindowsPath

    class CheckpointUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            # Training paths in the checkpoint are metadata and may come from another OS.
            if module == 'pathlib':
                if os.name == 'nt' and name == 'PosixPath':
                    return PurePosixPath
                if os.name != 'nt' and name == 'WindowsPath':
                    return PureWindowsPath
            return super().find_class(module, name)

    class CheckpointPickle:
        Unpickler = CheckpointUnpickler
        load = staticmethod(pickle.load)

    return torch.load(checkpoint_path, map_location=map_location, weights_only=False,
                      pickle_module=CheckpointPickle)


def lgps_checkpoint_config(checkpoint):
    return (LGPSModelConfig(**checkpoint['model_config']),
            checkpoint['model_state_dict'])


def load_lgps_weights(model, state, *, include_aux=False):
    prefixes = ('ball_state_aux.', 'next_touch_aux.')
    # Older training runs may include a reconstruction head.
    inference_state = {name: value for name, value in state.items()
                       if not name.startswith('player_masking.')}

    if not include_aux:
        inference_state = {name: value for name, value in inference_state.items()
                           if not name.startswith(prefixes)}
        inference_state.update({name: value for name, value in model.state_dict().items()
                                if name.startswith(prefixes)})

    # Older checkpoints have no separately trained mask weights.
    if 'mask_embedding.weight' not in inference_state:
        inference_state['mask_embedding.weight'] = model.mask_embedding.weight.detach()
    elif inference_state['mask_embedding.weight'].shape[0] > model.mask_embedding.weight.shape[0]:
        inference_state['mask_embedding.weight'] = inference_state['mask_embedding.weight'][:5]

    model.load_state_dict(inference_state, strict=True)


def _export_inputs(model, batch, device):
    import numpy as np

    types = LGPSEntityTokenizer(model_entities=model.model_entities).entity_types
    ball = torch.zeros(batch, len(BALL_FEATURES))
    ball[:, :3] = torch.tensor([200.0, -100.0, 300.0])
    players = torch.zeros(batch, 6, len(PLAYER_FEATURES))
    players[:, :, :3] = torch.arange(6).view(1, 6, 1) * 100.0
    players[:, :, PLAYER_FEATURES.index('on_field')] = 1.0
    players[:, :, PLAYER_FEATURES.index('rot_w')] = 1.0
    inputs = dict(
        ball=ball, players=players,
        goals=torch.from_numpy(np.stack((BLUE_GOAL, ORANGE_GOAL))).unsqueeze(0).repeat(batch, 1, 1),
        entity_types=types,
        entity_teams=LGPSEntityTokenizer.entity_teams[model.entity_indices.cpu()].expand(batch, -1).clone(),
        game_context=torch.tensor([[100.0, 0.0, 0.0, 1.0, 2.0]]).repeat(batch, 1),
    )
    if 'big_boosts' in model.model_entities:
        inputs['big_boosts'] = torch.zeros(batch, 6, 7)
    if 'small_boosts' in model.model_entities:
        inputs['small_boosts'] = torch.zeros(batch, 28, 7)
    inputs['entity_mask'] = torch.zeros(batch, 44, dtype=torch.bool)
    return {name: value.to(device) for name, value in inputs.items()}


def lgps_convert_to_onnx(checkpoint_path, output_path=None):
    # Export a native LGPS checkpoint as a dynamic-batch ONNX goal model.
    from pathlib import Path

    import numpy as np
    import onnx
    import onnxruntime as ort

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path) if output_path is not None else checkpoint_path.with_suffix('.onnx')

    checkpoint = load_lgps_checkpoint(checkpoint_path, map_location='cpu')
    config, state = lgps_checkpoint_config(checkpoint)
    model = LGPSTransformer(config).eval()
    load_lgps_weights(model, state)

    entities = model.model_entities
    arguments = _export_inputs(model, 2, 'cpu')

    # The ONNX exporter currently gives incorrect quadrants for atan2 in
    # relational geometry. Trace its equivalent atan/where expression.
    original_atan2 = torch.atan2
    original_attention = F.scaled_dot_product_attention

    def export_atan2(y, x):
        safe_x = torch.where(x == 0, torch.ones_like(x), x)
        angle = torch.atan(y / safe_x)
        angle = torch.where(x < 0, torch.where(y >= 0, angle + np.pi, angle - np.pi), angle)
        return torch.where(x == 0, torch.where(y > 0, np.pi / 2,
                           torch.where(y < 0, -np.pi / 2, 0.0)), angle)

    def export_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                         is_causal=False, scale=None):
        scores = query @ key.transpose(-2, -1)
        scores = scores * (scale if scale is not None else query.shape[-1] ** -0.5)

        if attn_mask is not None:
            scores = scores + attn_mask

        return torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0) @ value

    batch = torch.export.Dim('batch', min=1, max=8192)
    shapes = {name: None if name == 'entity_types' else {0: batch} for name in arguments}
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for block in model.blocks:
        block.attention.onnx_export = True

    try:
        torch.atan2 = export_atan2
        F.scaled_dot_product_attention = export_attention
        torch.onnx.export(model, (), output_path, kwargs=arguments,
                          input_names=list(arguments), output_names=['logits'],
                          dynamic_shapes=shapes, opset_version=18,
                          dynamo=True, external_data=False, verbose=False)
    finally:
        torch.atan2 = original_atan2
        F.scaled_dot_product_attention = original_attention

        for block in model.blocks:
            block.attention.onnx_export = False

    exported_model = onnx.load(output_path)
    metadata = {
        'sample_rate': json.dumps(config.sample_rate),
        'model_entities': json.dumps(entities),
        'targets_per_team': str(config.targets_per_team),
        'horizon_seconds': json.dumps(config.horizon_seconds),
        'two_way_prediction': json.dumps(config.two_way_prediction),
        'has_context_token': json.dumps('context' in entities),
    }

    for key, value in metadata.items():
        entry = exported_model.metadata_props.add()
        entry.key = f'lgps.{key}'
        entry.value = value

    onnx.save(exported_model, output_path)
    onnx.checker.check_model(exported_model)
    session = ort.InferenceSession(str(output_path), providers=['CPUExecutionProvider'])

    input_names = {item.name for item in session.get_inputs()}
    for size in (1, 2, 3):
        example = _export_inputs(model, size, 'cpu')
        example['entity_mask'][1:, ::2] = True
        with torch.inference_mode():
            expected = model(**example).numpy()

        feed = {name: example[name].numpy() for name in input_names}
        actual = session.run(None, feed)[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    return output_path


def lgps_convert_to_torchscript(checkpoint_path, output_path=None, device='cpu', batch_size=256):
    # Export a native LGPS checkpoint as a fixed-batch TorchScript goal model.
    from pathlib import Path

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path) if output_path is not None else checkpoint_path.with_suffix('.torchscript.pt')

    checkpoint = load_lgps_checkpoint(checkpoint_path, map_location='cpu')
    config, state = lgps_checkpoint_config(checkpoint)
    model = LGPSTransformer(config).to(device).eval()
    load_lgps_weights(model, state)

    entities = model.model_entities
    if batch_size < 1:
        raise ValueError('batch_size must be positive')

    arguments = _export_inputs(model, batch_size, device)

    # Geometry mask assignments are specialized to this batch size by tracing.
    # Inference pads the last batch and trims its extra output rows.
    with torch.inference_mode():
        traced = torch.jit.trace(model, example_kwarg_inputs=arguments, strict=False, check_trace=False)
        expected = model(**arguments)
        actual = traced(**arguments)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata = json.dumps({
        'sample_rate': config.sample_rate,
        'batch_size': batch_size,
        'model_entities': entities,
        'targets_per_team': config.targets_per_team,
        'horizon_seconds': config.horizon_seconds,
        'two_way_prediction': config.two_way_prediction,
        'has_context_token': 'context' in entities,
    })
    torch.jit.save(traced, str(output_path), _extra_files={'lgps_config.json': metadata})
    loaded = torch.jit.load(str(output_path), map_location=device).eval()

    with torch.inference_mode():
        arguments['entity_mask'][::2, ::2] = True
        torch.testing.assert_close(loaded(**arguments), model(**arguments), rtol=1e-4, atol=1e-4)

    return output_path
