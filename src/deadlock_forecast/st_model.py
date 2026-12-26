"""Causal spatiotemporal encoder and losses for Deadlock experiment A."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

_WIDTH = 192
_HEADS = 6
_FRAMES = 60
_HORIZONS = 5
_GRID_SIDE = 64
_MAP_CHANNELS = 32
_ID_VOCAB = 1024


class _Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(_WIDTH, 3 * _WIDTH)
        self.output = nn.Linear(_WIDTH, _WIDTH)

    def forward(self, tokens: Tensor, bias: Tensor) -> Tensor:
        # 每个 192 维向量拆成 6 个头，每头 32 维。序列轴在空间层对应实体，在时间层对应帧。
        qkv = self.qkv(tokens)
        qkv = qkv.unflatten(-1, (3, _HEADS, _WIDTH // _HEADS)).movedim(-3, 0)
        query, key, value = (part.transpose(-3, -2) for part in qkv.unbind(0))
        result = F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=bias.to(query.dtype),
            dropout_p=0.1 if self.training else 0.0,
        )
        return self.output(result.transpose(-3, -2).flatten(-2))


class _STBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial_norm = nn.LayerNorm(_WIDTH)
        self.temporal_norm = nn.LayerNorm(_WIDTH)
        self.ffn_norm = nn.LayerNorm(_WIDTH)
        self.spatial = _Attention()
        self.temporal = _Attention()
        self.time_bias = nn.Parameter(torch.zeros(_HEADS, _FRAMES))
        self.ffn = nn.Sequential(
            nn.Linear(_WIDTH, 768), nn.GELU(), nn.Dropout(0.1), nn.Linear(768, _WIDTH)
        )
        self.dropout = nn.Dropout(0.1)

    def forward(self, tokens: Tensor, spatial_bias: Tensor, lag: Tensor, history: Tensor) -> Tensor:
        # 输入为 [批量, 60 帧, 16 个实体, 192 维]。先让同一帧的 12 名英雄与 4 个地图区域交换信息。
        tokens = tokens + self.dropout(self.spatial(self.spatial_norm(tokens), spatial_bias))
        # 交换时间轴和实体轴，使每个固定槽位沿自身的 60 帧历史计算注意力。
        by_slot = self.temporal_norm(tokens).transpose(1, 2)
        # 按帧间隔查询各头的时间偏置。未来帧和无效帧的权重经 softmax 后为零。
        temporal_bias = self.time_bias[:, lag.clamp_min(0)].masked_fill(~history, -torch.inf)
        tokens = tokens + self.dropout(self.temporal(by_slot, temporal_bias).transpose(1, 2))
        return tokens + self.dropout(self.ffn(self.ffn_norm(tokens)))


class STEncoder(nn.Module):
    """Produce twelve hero tokens and four map region tokens per frame."""

    def __init__(self):
        super().__init__()
        self.map_encoder = nn.Sequential(
            nn.Conv2d(22, 16, 3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),
            nn.Conv2d(16, _MAP_CHANNELS, 3, padding=1),
            nn.GELU(),
            nn.AvgPool2d(2),
        )
        self.hero_embedding = nn.Embedding(_ID_VOCAB + 1, 32, padding_idx=0)
        self.hero_projection = nn.Linear(19 + 32 + _MAP_CHANNELS, _WIDTH)
        self.region_projection = nn.Linear(_MAP_CHANNELS, _WIDTH)
        self.region_embedding = nn.Parameter(torch.empty(4, _WIDTH))
        nn.init.normal_(self.region_embedding, std=0.02)
        self.spatial_bias = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Linear(32, _HEADS))
        self.blocks = nn.ModuleList(_STBlock() for _ in range(4))
        frame = torch.arange(_FRAMES)
        self.register_buffer("lag", frame[:, None] - frame, persistent=False)

    def _player_bias(self, position: Tensor, relation_valid: Tensor, age: Tensor) -> Tensor:
        # 从查询英雄指向目标英雄的位移、距离和双方位置的时效性共同决定每个头的偏置。
        delta = position.unsqueeze(-3) - position.unsqueeze(-2)
        distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
        players = position.shape[-2]
        age_query = age.unsqueeze(-1).expand(*age.shape, players).unsqueeze(-1)
        age_key = age_query.transpose(-3, -2)
        features = torch.cat((delta, distance, age_query, age_key), dim=-1)
        valid = relation_valid.unsqueeze(-1) & relation_valid.unsqueeze(-2)
        # 坐标不可靠时只取消几何偏置，英雄的存活等公开信息仍可参与注意力。区域槽位也补零。
        bias = self.spatial_bias(features).masked_fill(~valid.unsqueeze(-1), 0)
        return F.pad(bias.movedim(-1, -3), (0, 4, 0, 4))

    def frame_inputs(self, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Project each observation independently of its window position."""
        frame_valid = batch["frame_mask"]
        hero_valid = batch["hero_mask"] & frame_valid[..., None, None]
        grid_valid = batch["grid_mask"] & frame_valid[..., None]
        heroes = batch["heroes"].masked_fill(~hero_valid, 0)
        grid = batch["grid"].masked_fill(~grid_valid[..., None, None], 0)
        # 11 层地图与各自的有效标记拼成 22 个通道，区分已知为空和没有观测。
        # 合并批量与时间轴后逐帧卷积，64×64 的输入经两次池化得到 16×16 特征图。
        grid_flags = grid_valid[..., None, None].expand_as(grid).to(grid.dtype)
        image = self.map_encoder(torch.cat((grid, grid_flags), dim=2).flatten(0, 1))

        position_valid = hero_valid[..., :2].all(dim=-1)
        position = heroes[..., :2].masked_fill(~position_valid.unsqueeze(-1), 0)
        # 地图行号向下增大，采样前翻转世界坐标的 Y 轴。双线性插值得到英雄所在处的局部环境。
        coordinates = (position * position.new_tensor([1, -1])).masked_fill(
            ~position_valid.unsqueeze(-1), 2
        )
        local = F.grid_sample(
            image.float(),
            coordinates.flatten(0, 1).unsqueeze(-2),
            align_corners=False,
            padding_mode="border",
        )
        local = local.squeeze(-1).transpose(-1, -2).unflatten(0, frame_valid.shape)
        # 缺坐标时清空边界采样结果，避免给隐藏敌人附加虚假的局部环境。
        local = local.masked_fill(~position_valid.unsqueeze(-1), 0).to(image.dtype)

        hero_id = heroes[..., 8].long()
        known_id = hero_valid[..., 8] & (hero_id >= 0) & (hero_id < _ID_VOCAB)
        identity = self.hero_embedding((hero_id + 1).masked_fill(~known_id, 0))
        # Compress elapsed times while retaining their ordering.
        age = heroes[..., 7].clamp_min(0).log1p()
        respawn_age = heroes[..., 9].clamp_min(0).log1p()
        state = torch.cat(
            (position, heroes[..., 2:7], age.unsqueeze(-1), respawn_age.unsqueeze(-1)), dim=-1
        )
        # 每名英雄拼接 9 个状态值、10 个有效标记、32 维身份嵌入和 32 维局部特征。
        players = self.hero_projection(torch.cat((state, hero_valid, identity, local), dim=-1))
        # 全图另分成四个区域，加入可学习的区域向量以区分四个方位。
        regions = F.adaptive_avg_pool2d(image, (2, 2)).flatten(-2).transpose(-1, -2)
        regions = self.region_projection(regions).unflatten(0, frame_valid.shape)
        tokens = torch.cat((players, regions + self.region_embedding), dim=2)
        spatial_bias = self._player_bias(position, position_valid & hero_valid[..., 7], age)
        return tokens, spatial_bias

    def encode_window(self, tokens: Tensor, spatial_bias: Tensor, frame_valid: Tensor) -> Tensor:
        """Apply the complete causal encoder to a fixed-length window."""
        # lag[i,j] = i - j。第 i 帧只能读取 j ≤ i 的有效帧，保证窗口内每个预训练起点都看不到未来。
        history = (self.lag >= 0) & frame_valid[:, None, None, None, :]
        for block in self.blocks:
            tokens = block(tokens, spatial_bias, self.lag, history)
        return tokens.masked_fill(~frame_valid[..., None, None], 0)

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        tokens, spatial_bias = self.frame_inputs(batch)
        return self.encode_window(tokens, spatial_bias, batch["frame_mask"])


class STPretrainer(nn.Module):
    """Decode enemy position logits for the last ten anchors and five horizons."""

    def __init__(self):
        super().__init__()
        self.encoder = STEncoder()
        self.horizon_embedding = nn.Embedding(_HORIZONS, 32)
        self.head = nn.Sequential(
            nn.Linear(_WIDTH + 32, _WIDTH), nn.GELU(), nn.Linear(_WIDTH, _GRID_SIDE * _GRID_SIDE)
        )

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        # 末 10 帧分别作为起点，取每帧的 6 名敌人。对当前及未来 5、10、15、30 秒分别预测
        # 64×64 个格子的分数，让同一敌人可以有多个高概率去向。
        enemies = self.encoder(batch)[:, -10:, 6:12, None, :].expand(-1, -1, -1, _HORIZONS, -1)
        horizon = self.horizon_embedding.weight.expand(*enemies.shape[:-1], -1)
        return self.head(torch.cat((enemies, horizon), dim=-1)).unflatten(
            -1, (_GRID_SIDE, _GRID_SIDE)
        )


class STDefense(nn.Module):
    """Read the final observer token as a single-window defense logit."""

    def __init__(self):
        super().__init__()
        self.encoder = STEncoder()
        self.head = nn.Sequential(
            nn.LayerNorm(_WIDTH),
            nn.Linear(_WIDTH, 64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1),
        )
        self._mode = "A0"

    def configure(self, mode: str) -> None:
        if mode not in ("A0", "A1", "A2"):
            raise ValueError(f"Unknown defense mode: {mode}")
        self._mode = mode
        # A0 更新整个编码器，A1 只训练分类头，A2 在分类头之外还微调第 4 个时空块。
        self.encoder.requires_grad_(mode == "A0")
        self.encoder.blocks[-1].requires_grad_(mode in ("A0", "A2"))
        self.train(self.training)

    def train(self, mode: bool = True) -> "STDefense":
        super().train(mode)
        # 关闭梯度并不会禁用 Dropout。冻结层保持评估模式，A2 的末块单独跟随训练开关。
        if self._mode != "A0":
            self.encoder.eval()
            self.encoder.blocks[-1].train(mode and self._mode == "A2")
        return self

    def forward(self, batch: dict[str, Tensor]) -> Tensor:
        final = self.encoder(batch)[:, -1]
        # 槽位按队伍和英雄编号排列，从末帧取被评估玩家的向量，输出未来 30 秒受袭的原始分数。
        observer = final[torch.arange(final.shape[0], device=final.device), batch["observer_index"]]
        return self.head(observer).squeeze(-1)


def _position_distribution(xy: Tensor) -> Tensor:
    axis = torch.arange(_GRID_SIDE, device=xy.device, dtype=torch.float32)
    dx = (axis - xy[..., 0, None]).square()
    dy = (axis - xy[..., 1, None]).square()
    distance_squared = dx.unsqueeze(-2) + dy.unsqueeze(-1)
    # 用标准差为一格的高斯软标签容纳位置误差。截断到三格半径后重新归一化，兼顾边缘落点。
    gaussian = torch.exp(-0.5 * distance_squared).masked_fill(distance_squared > 9, 0)
    return gaussian / gaussian.sum(dim=(-2, -1), keepdim=True).clamp_min(
        torch.finfo(torch.float32).tiny
    )


def pretrain_loss(
    logits: Tensor, batch: dict[str, Tensor], *, hidden_weight: float = 0.25
) -> Tensor:
    """Balance visible and hidden anchor groups per supported future horizon."""
    visible = batch["visible"][..., None]
    valid = batch["target_mask"]
    xy = batch["target_xy"].float().masked_fill(~valid.unsqueeze(-1), 0)
    target = _position_distribution(xy).flatten(-2)
    log_probs = F.log_softmax(logits.flatten(-2).float(), dim=-1)
    cross_entropy = -(target * log_probs).sum(dim=-1)

    # 各预测时距分别计算起点可见和不可见两组的平均交叉熵，避免可见样本数量主导损失。
    groups = torch.stack((valid & ~visible, valid & visible))
    count = groups.sum(dim=(1, 2, 3))
    group_loss = cross_entropy.masked_fill(~groups, 0).sum(dim=(1, 2, 3))
    group_loss = group_loss / count.clamp_min(1)
    # 只在有标签的组和未来时距上取平均。第 0 项单独监督当前隐藏位置，默认权重为 0.25。
    active_groups = (count[:, 1:] > 0).sum(dim=0)
    future_loss = group_loss[:, 1:].sum(dim=0) / active_groups.clamp_min(1)
    return future_loss.sum() / (active_groups > 0).sum().clamp_min(1) + (
        hidden_weight * group_loss[0, 0]
    )


def pair_loss(positive: Tensor, negative: Tensor) -> Tensor:
    """Apply pointwise and ranking terms to aligned defense pairs."""
    # 配对实验额外惩罚正例分数低于负例的情况。当前 A2 微调使用 a2.weighted_bce。
    positive, negative = positive.float(), negative.float()
    return (
        (F.softplus(-positive) + F.softplus(negative)) / 2 + F.softplus(negative - positive)
    ).mean()
