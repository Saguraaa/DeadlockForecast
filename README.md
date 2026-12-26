# DeadlockForecast

利用《Deadlock》6 对 6 回放训练 ST A2 模型。模型从一名玩家的视角读取最近 60 个半秒观测，预测该玩家在接下来 30 秒内遭遇一次新 Gank 的风险。输出是原始分数（logit），数值越大代表模型判定的风险越高。

仓库包含本地回放解析、事件自动标注、样本抽取、敌方位置预训练、A2 微调和自然验证。比赛回放、数据集、权重和概率校准参数均需自行准备或生成。无需其他工程或远程服务。

## 安装与快速检查

建议在 Python 3.11 的独立虚拟环境中执行。以下命令在仓库根目录运行。

```bash
python -m venv .venv
```

Windows PowerShell 使用 `./.venv/Scripts/Activate.ps1` 激活环境，Linux 和 macOS 使用 `source .venv/bin/activate`。已有预处理数据时可以省略 `replay` 可选依赖。

```bash
python -m pip install -e ".[replay]"
python -m deadlock_forecast smoke
```

`smoke` 只在临时目录构造两场合成数据。它在 CPU 上运行真实网络的预训练、A2 反向传播、参数更新和验证，检查冻结参数是否保持原值，并确认重新加载检查点后的分数逐项一致。这里显示的指标仅用于验证流程。

## 用自己的回放训练

1. 按整场比赛划分数据。把可合法使用的完整、未压缩 `.dem` 文件分别放进 `replays/train/` 和 `replays/validation/`。两组之间不能重复。请将测试数据放在这两个目录之外。
2. 用 `prepare` 构建逐场观测、逐轮训练表和完整的自然验证表。每份训练表对应全局一轮，文件编号从 00 开始。
3. 先用训练组做敌方位置预训练，再把验证损失最低的编码器加载到 A2。每条命令的输出目录都应是新路径。

```bash
python -m deadlock_forecast prepare --train replays/train --validation replays/validation --epochs 20 --out data
python -m deadlock_forecast pretrain --data data --out runs/position --device cuda --epochs 10 --batch-size 16 --seed 0
python -m deadlock_forecast train --data data --checkpoint runs/position/model.pt --out runs/a2 --device cuda --epochs 20 --batch-size 256 --micro-batch-size 16 --window-batch-size 64 --seed 0
python -m deadlock_forecast evaluate --data data --checkpoint runs/a2/model.pt --out runs/validation --device cuda --window-batch-size 64
```

以上配置使用 CUDA 版 PyTorch。CPU 调试可将两阶段都设为 `--device cpu --epochs 1 --batch-size 1`，微调时指定 `--micro-batch-size 1 --window-batch-size 1`，单独验证时也用 `--window-batch-size 1`。缩小微批次可以降低单次显存需求。微调将多轮用到的唯一观测压缩后缓存在主机内存，大数据集仍需预留足够内存。调整微批次、设备或软件版本时，浮点计算与随机失活序列可能发生变化。

`prepare` 只读取指定目录顶层的回放。解析器要求比赛时钟完整、两队各六名不同英雄、三路建筑和小地图数据可用。回放格式与游戏版本不兼容时可能无法解析。若训练集某个阶段的负例不足，抽样会报出缺口。此时可补充训练比赛并选择新目录重新构建。训练与验证都需有正负样本。

## 输入协议

原始回放由 `boon-deadlock` 解析。也可直接使用已有的观测归档与抽样表，按下列结构组织。文件中的 `cohort` 仅用作路径分组，取值为 `public` 或 `original`。新建数据默认使用 `public`，所有数据都只写入本地。

```text
data/
  matches.csv
  features/<cohort>/<match_id>/frames.npz
  boon/<cohort>/<match_id>/states.parquet
  train_00.parquet
  train_01.parquet
  ...
  validation_natural.parquet
```

- `matches.csv` 包含 `match_id,cohort,split` 三列。每个正整数比赛编号只出现一次，`split` 只接受 `train` 和 `validation`。各阶段均可用 `--matches` 指向单独的划分表。调整划分后需重新预训练。
- `frames.npz` 由 [build_frames](src/deadlock_forecast/replay_windows.py) 和 [from_demo](src/deadlock_forecast/prepare.py) 生成。时钟 `times` 为严格递增的比赛秒数。英雄数组按时间、观察者、目标、特征排列，`heroes` 和 `hero_mask` 形状均为 `[T,12,12,9]`。版本 2 另存 `seconds_since_respawn`、`respawn_mask`、兵线、建筑、自身坐标及掩码。新归档内嵌 `camp_xy`、`camp_available`、`camp_mask`。外置营地数据可放在 `map-v1/<cohort>/<match_id>.npz`，兼容同结构的 `map-v1-500`。导入历史版本 1 时，需在相应的 `boon` 目录提供 `kills.parquet` 与 `minimap.parquet`，载入时在内存中修正生死与重生状态。
- `states.parquet` 保存预训练监督所需的 `match_s,hero_id,x,y,is_alive`。真实敌方位置只用于生成监督目标。微调和验证 A2 时不读取该表。
- 每份决策表包含整数 `match_id,hero_id,frame_index`、整数秒 `decision_s`、`cohort,split` 和二值标签 `will_be_attacked`。前三列组成唯一键，零基的 `frame_index` 必须指向该决策时刻。训练表还需提供有限且大于零的 `loss_weight`。验证表保留所有可评估决策，不抽负例。微调和验证均支持 `--tables` 单独指定表目录。

可运行 `python -m deadlock_forecast train --help` 查看各项参数。每个阶段的 `--data` 均指向包含 `features` 的根目录。

## 从观测到风险分数

每个窗口截止到决策时刻，最早一帧在 29.5 秒前。缺失帧和无效字段用掩码表示。第 3 队视角旋转 180 度，己方和敌方各自按英雄 ID 排序。敌人位置取自小地图当前图标或本次生命的最近观测。确认死亡后清除旧点，重新露头之前保持未知。双方公开生死，敌方血量和经济始终屏蔽。

| 模型输入 | 单个窗口的形状 | 内容 |
| --- | --- | --- |
| `heroes`、`hero_mask` | `60 × 12 × 10` | 归一化世界坐标 x、y，血量比例、相对经济、敌我、生死、可见性、距上次可见秒数、英雄 ID、距重生秒数 |
| `grid` | `60 × 11 × 64 × 64` | 双方兵线、四组建筑、营地、一个始终屏蔽的预留层、己方人数、可见敌人和敌人旧点 |
| `grid_mask`、`frame_mask` | `60 × 11`、`60` | 各层有效性及帧有效性 |
| `observer_index` | 标量 | 观察者在己方六人中的下标 |

[ST 模型](src/deadlock_forecast/st_model.py) 将每帧编码为 12 个英雄和 4 个区域表示。四个时空块分别处理同帧关系和带因果掩码的历史。位置预训练以 5 秒为步长，从双方视角采样，以最后 10 帧为锚点，学习敌方当前隐藏位置和未来 5、10、15、30 秒的位置分布。缺行或死亡会截断监督。AdamW 学习率为 `3e-4`，当前隐藏位置项权重为 0.25。验证使用固定采样，以平均验证损失最低的一轮为准。

[事件判定](src/deadlock_forecast/gank_v2.py) 和 [样本筛选](src/deadlock_forecast/fight_site.py) 使用离线交战证据。正例对应未来 `(0, 30]` 秒内最早的合格 Gank。未解决的交战和缺少充分未来观测的窗口不会直接当作安全样本。自动标签存在误差，评估只覆盖符合筛选条件的决策。

[训练抽样](src/deadlock_forecast/sampling.py) 对每次事件按提前量分成三个 10 秒区间，每个非空区间抽一条。按比赛阶段和近期交战状态分层，为每条正例匹配两条负例。同场同英雄的负例至少相隔 30 秒。随机种子由 182 和轮号共同决定。正例按事件等权后归一化，负例权重为 1。

A2 只更新第四个时空块与分类头，AdamW 学习率分别为 `1e-5` 和 `1e-3`。损失为逐样本二元交叉熵乘权重后的算术平均。模型按自然验证集的平均精度（AP）选择，同分保留较早一轮，同时记录 ROC AUC。它们衡量窗口排序能力。实战预警还需要按事件评估召回、冷却策略和误报频率。

## 结果与兼容性

各阶段的 `config.json` 和 `metrics.jsonl` 分别记录配置与逐轮指标。预训练和微调目录中的 `model.pt` 均为各自阶段选出的最佳检查点。A2 目录的 `validation-best.parquet` 和单独验证目录的 `validation.parquet` 含三列决策键及原始 `score`。只加载自己信任的检查点。

```python
import torch
from deadlock_forecast.st_model import STDefense

checkpoint = torch.load("runs/a2/model.pt", map_location="cpu", weights_only=True)
model = STDefense()
model.configure("A2")
model.load_state_dict(checkpoint["model"], strict=True)
model.eval()
```

此处使用与下游 A2 相同的网络定义。训练得到的检查点带有 `kind=defense`、`mode=A2`、`protocol=v2-fight-site`、版本和本地数据指纹。自行训练的权重不能直接替换客户端发布包中固定哈希的权重，原有概率校准也不能直接沿用。对接自训模型需单独验证输入、模型版本和校准效果。历史训练数据及人工留出清单未随仓库分发，因此本地重建不会重现历史样本划分或发布权重的哈希。
