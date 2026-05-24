# TAAC2026 PCVR 推荐模型

本目录是 TAAC2026 广告推荐任务的训练、验证与推理代码。任务目标是基于用户、广告物料、上下文与多域行为序列预测 post-click conversion rate，主指标关注 AUC。

全量训练数据只能在比赛主办方服务器上使用，本地只能看到 sample dataset。当前实现的核心原则是：先把数据语义处理清楚，再让模型学习。尤其要避免把真实 0、缺失、padding、连续数值、类别 ID、时间戳等不同语义混成同一种输入。

## 与 master baseline 的主要区别

| 模块 | master baseline | 当前分支 |
| --- | --- | --- |
| sparse 非正值 | `<=0 -> padding 0`，真实 0、缺失、`-1` 混在一起 | `zero_missing` 可把 padding、missing、raw 0、negative sentinel 分开 |
| `item_id` | 不进入模型 | 可稳定 hash 后追加为 item sparse 特征 |
| user dense | 全部 dense 拼成一个大 Linear | 支持 `per_fid`，每个 dense fid 单独编码后按样本加权融合 |
| dense mask | master 无逐维 valid mask | dataset 始终产出 mask；默认只用于 per-FID 有效性，不拼进输入 |
| dense normalize | 无 | 支持训练 split 统计的 robust z-score |
| sequence 时间 | 离散 time bucket | 保留 time bucket，并可叠加连续相对时间特征 |
| 样本绝对时间 | 不进入模型 | 可把样本 `timestamp` 派生为 `utc+8` hour/weekday 两个 synthetic user int；embedding 零初始化并记录训练覆盖率 |
| sequence side-info | 全部按 categorical embedding 处理 | 支持把指定 seq fid 改走 numeric projection |
| scalar int | 全部 sparse embedding | 支持把指定 scalar int 改成 dense numeric value + present |
| sparse reset | 按 embedding table cardinality 整表 reset | 支持 train-frequency sidecar、row reset、lowfreq dropout、row norm clip、freq-weighted pooling、freq bucket、lowfreq remap |
| trainer | BCE/Focal + dense/sparse optimizer + 表级 reset | 增加 LR schedule、AMP、DDP 安全逻辑、sidecar 自包含 checkpoint、严格 infer 同步 |

## 数据输入链路

入口在 [dataset.py](/Users/williamhwang/Desktop/Research/recommend/algoqq/taac2026/dataset.py)。数据来自 parquet + `schema.json`，主要输出：

```text
user_int_feats
item_int_feats
user_dense_feats
user_dense_valid_mask
item_dense_feats
seq_a / seq_b / seq_c / seq_d
{domain}_len
{domain}_time_bucket
{domain}_rel_time_feats        # 可选
{domain}_numeric_feats/mask    # 可选
label
timestamp
user_id
```

训练/验证切分由 `--split_strategy` 控制：

- 当前代码和 `run.sh` 默认 `row_group_tail`：验证集取文件顺序下全量 Row Groups 尾部 `valid_ratio`。这是为了沿用近期远程实验口径，不代表严格时间验证。
- 可切到 `time_tail`：按全体样本 `timestamp` 求验证尾部 cutoff，在每个 Row Group 内过滤行；train 为 `timestamp < cutoff`，valid 为 `timestamp >= cutoff`。
- `train_ratio` 只影响训练区域取多少 Row Groups，不改变验证时间 cutoff。
- sparse frequency 统计使用同一个行过滤器，只扫描训练样本，避免把验证分布扫进 sidecar。

### Sparse 语义编码

master baseline 的旧逻辑是：

```text
raw <= 0 -> 0 padding
```

这会损失大量信息。sample audit 显示不少字段中 raw `0` 是高频合法值，很多 sequence channel 也有真实 0。当前新增：

```bash
--sparse_value_encoding legacy|zero_missing
```

`zero_missing` 编码：

```text
0 = padding
1 = scalar null / missing
2 = raw value 0
3 = raw negative sentinel
raw positive x -> x + 3
```

这个编码会同步影响 dataset、sparse frequency state、模型 vocab size 和 infer。普通字段的 1..3 特殊行会避开低频 dropout/remap、row reset、row norm clip。`item_id` hash 字段的低编号 row 是普通 hash bucket，不使用这个保护。

### item_id hash

sample audit 显示 `item_id` 并非完全唯一，存在复用，因此有推荐信号价值。当前可用：

```bash
--use_item_id_hash
--item_id_hash_buckets 262144
--item_id_feature_id 1000000
```

raw `item_id` 会通过稳定 SHA1 hash 到 `[1, item_id_hash_buckets]`，追加成一个 synthetic item sparse fid。`user_id` 在 sample 中基本唯一，当前不默认加入。

### Dense 特征

dataset 会按 schema 把每个 `user_dense_feats_{fid}` pad/truncate 到固定长度，并输出：

```text
user_dense_feats:      [B, total_dense_dim]
user_dense_valid_mask: [B, total_dense_dim]
```

`user_dense_valid_mask` 表示该位置是否来自源数据中的有限值。默认不把 mask 拼入 dense encoder 输入；per-FID dense encoder 只用它判断某个 dense fid 在当前样本是否有效。

可选 robust normalization：

```bash
--dense_stats_path /path/to/feature_stats.json
--dense_norm_type robust_zscore
```

统计文件必须只来自训练样本；`build_feature_stats.py` 默认跟随 `time_tail` 的样本级 timestamp cutoff。如果训练实验用 `row_group_tail`，构建 dense stats 时也要显式传同一个 split 策略。

### Aligned Dense-Int 融合

官方说明中 `user_int_feats_{62-66,89-91}` 与 `user_dense_feats_{62-66,89-91}` 同 fid、同长度、逐元素对齐。当前支持三种 ablation：

```bash
--aligned_user_fids 62,63,64,65,66,89,90,91
--aligned_fusion_type field|element|value_residual|simple_weighted|simple_gate
```

`field` 是旧接口：先把整个 int list 和 dense list 分别编码成 fid 级向量，再 gate 融合。`element` 会先融合每个位置的 `(int_id_i, dense_value_i)`，再做 masked pooling，不新增 NS token，也不改变 RankMixer 的 `T`。

`value_residual` 是更保守的 dual-path：先保留原 user sparse fid 的 pooled embedding，再用 dense value 对逐元素 int embedding 做 value-weighted pooling，并以零初始化 residual 形式加回原 sparse 表达。它适合优先验证 `65/66` 这类中高基数 profile/value pair，避免直接替换掉当前 full_hash sparse 路径。

`simple_weighted` / `simple_gate` 是低自由度 pair correction：先得到 value-weighted `pair_emb`，再把 `pair_emb - base_emb` 以固定小系数加回原 sparse fid；`simple_gate` 额外用 `[log_sum, max_log, top1_share, len_log]` 学一个 scalar gate。配合 `--aligned_dense_token_mode exclude_aligned` 时，`62-66/89-91` dense value 不再进入普通 user dense token，只通过 aligned pair 使用；`61/87` UE 和 synthetic dense（例如 long_history_summary）仍保留。

新的 pair token 路径用 `--use_pair_tokens`，默认会把官方 aligned fids 从普通 user sparse/dense token 中移出，单独生成 pair NS token。当前 run.sh 的 `time_activity_full_advanced_pairtok_compact_s3p2/s4p1` 预设使用 `--pair_value_weight_mode rank_log_mix`：dense value 先做 `log1p`，再和固定 rank 衰减权重混合，避免 62-66/89-91 的大数值直接主导 pair pooling。

`time_activity_full_advanced_pairdense_aux_keepint_s5a1` 是更保守的 aux-token 对照：`--pair_keep_user_int_path` 保留 baseline 的 5 个 user sparse tokens，并让 pair pooling 复用普通 user sparse embedding；`--pair_fuse_with_user_dense` 不额外增加 pair token，而是把一个 merged pair token 与 `61/87` user dense token 融成 1 个 aux token：`aux = (1 - beta) * user_dense + beta * pair`，其中 `--pair_dense_fusion_beta` 可调。

`time_activity_full_advanced_pairtok_additive_s5p2_d72` 保留 baseline 的 ordinary user int 和 user dense 主路径，但把 `62-66/89-91` dense 从普通 dense token 分离，并额外加入两个独立 pair token。该实验的 `T=18`，因此显式使用 `d_model=72`，属于结构性 pair 增量实验。

对 `62-66` 这类大值统计 dense，可加：

```bash
--aligned_log_value_fids 62,63,64,65,66
--aligned_pooling attention
```

### Numeric int 实验

有些 scalar int 更像计数、金额、频次等连续数值，不一定只适合查 embedding。当前支持：

```bash
--numeric_int_mode off|dense|dual
--numeric_user_int_fids 54
--numeric_item_int_fids 16,85
```

`dense` 是旧的 destructive 路径：这些 scalar int 会从 sparse schema 移出，转成两个 dense 通道：

```text
[signed_log1p(value) / numeric_log_scale, present_flag]
```

`dual` 是更干净的 ablation：保留原 sparse id embedding，同时额外追加同样的 numeric dense 通道。`--feature_semantics_preset sample_audit` 只提供硬编码候选集合：

```text
user_int: 54       # 最推荐先做 dual-path
item_int: 16, 85   # plausible numeric，但会新增 item_dense token
```

不加 `--numeric_int_mode dense|dual` 不会启用这条路径。注意 item numeric 无论 `dense` 还是 `dual` 都会新增 `item_dense` token，可能改变 RankMixer 的 token 总数 `T`。当前最推荐先跑 `EXPERIMENT="numeric_user54_dual"`。

### Sequence 输入

每个序列 domain 独立处理，不把四个 domain 混成一个 flat sequence。每个 domain 包含：

- side-info sparse channel
- timestamp channel
- 可选 numeric side-info channel
- sequence length
- time bucket
- 可选 continuous relative time features

time bucket 由当前样本 `timestamp - event_timestamp` 得到，padding 为 0，其余为 bucket id。当前 sample 文档显示序列按新到旧排序，保留前 `max_len` 等价于保留最近行为。

`--use_cont_time_feats` 额外生成四类连续时间特征：

```text
log1p(delta) / log1p(max_delta)
clipped_delta / max_delta
position_from_end
future_timestamp_flag
```

可选 sequence numeric：

```bash
--seq_numeric_mode dense
--seq_numeric_fids '<schema_domain>:<fid>[,<fid>]'
```

这会把指定 side-info fid 从 sparse embedding 路径移出，改为 `{domain}_numeric_feats` 和 `{domain}_numeric_mask`，再由模型投影到 sequence token。该开关只适合确认是连续数值/计数的 side-info；最新 sample audit 已把 `domain_c_seq_47` 修正为高基数 ID 序列，应继续走 embedding 路径，不应作为 sequence numeric 候选。

### 样本绝对时间与序列活跃度

当前 `run.sh` 顶部默认 `EXPERIMENT_DEFAULT="time_activity_full_advanced"`，它是 `time_activity_lhsummary` 的当前默认别名，会同时打开 `utc+8` 样本绝对时间 user-int 和 long history summary dense。若要拆分 ablation，可用 `time_activity_int` 只开绝对时间、`time_activity_seqact` 只开序列长度活跃度，或 `time_activity_full` 打开绝对时间加 sequence activity。

绝对时间路径由 `--use_abs_time_user_int_feats --abs_time_timezone utc+8` 控制。dataset 从每行样本的 `timestamp` 派生两个 synthetic user int：

```text
user_int_feats_1000001 = utc+8 hour, id in 1..24
user_int_feats_1000002 = utc+8 weekday, id in 1..7, Monday=1
```

这两个 fid 被追加到 `user_int_schema`，不走 `zero_missing` 的 1/2/3 特殊值编码，也不参与低频 dropout、lowfreq hash remap、freq bucket embedding 或 freq-weighted pooling。模型侧把它们当低基数 embedding，用 RankMixer user sparse token 路径消费；为了避免未见过的 hour/weekday 在 test 里输出随机向量，abs-time embedding 全 row 零初始化，训练 split 中出现过的 row 再由梯度更新。

训练时 sparse sidecar 会统计 train split 的 hour/weekday 覆盖率，并写入日志和 TensorBoard：

```text
AbsTime/hour_coverage
AbsTime/weekday_coverage
```

推理时 `infer.py` 也会在日志里输出 checkpoint sparse sidecar 的训练覆盖、当前 eval/test 数据覆盖，以及 eval 中出现但训练 split 没出现过的 `eval_only_values`，方便判断绝对时间是否发生 train/test 覆盖错位。

远程实验已观察到：绝对 hour/weekday 对时区和训练轮数很敏感。`utc+8` 明显优于 `utc`，说明本地业务时间语义重要；但如果 train/val/test 曝光时间窗口错位，hour/weekday 仍可能成为不可泛化的时间捷径。因此这条功能应视为高收益但高风险特征，不应只根据 validation AUC 判断。

sequence activity 是另一条独立路径，由 `--use_seq_activity_feats` 控制。它按 domain 读取原始行为序列长度，生成 `log1p(raw_len) / seq_activity_log_scale` 后追加为 synthetic `user_dense` fid。

更强的长历史统计由 `--use_long_history_summary --long_history_windows 86400,604800,2592000` 控制。它同样追加 synthetic `user_dense` fid，但除 `log1p(raw_len)` 外，还包含最近/最早行为距当前样本的时间差、历史跨度、近 1/7/30 天行为数、side-info 非零比例和 negative sentinel 比例。近期远程对比显示，在同样使用 `utc+8` 绝对时间的口径下，`long_history_summary` 单独替代 `seq_activity` 优于只使用 `seq_activity`。由于两者都包含 log length 信息，第一轮 ablation 推荐先做替换式对比，不要默认直接叠加。

`--use_long_history_summary_v2 --long_history_v2_short_windows 3600,21600` 会在上述每个 domain 的 v1 block 后追加短窗和形态统计：短窗/中窗行为数、day/long 与 week/all 等比例、day-vs-long 和 medium-vs-week burst，以及 dormant score。v2 的后 3 个锚点直接复用 `long_history_windows`，所以当前预设的完整锚点是 `3600,21600,86400,604800,2592000`。`time_activity_full_advanced_v2` 是对应 run.sh 预设；它只增加 synthetic user dense 维度，不改变 RankMixer token 数、`T` 或 `d_model`。

### Profile-Sequence Cross Match

`cross_match_audit.md` 显示 item 与 sequence 的直接 exact match 覆盖较低，当前更值得先试的是用户画像多值列表与历史行为序列 side-info 的重叠。新增：

```bash
--use_profile_seq_cross_feats
--profile_seq_cross_preset min|audit|all
--profile_seq_cross_recent_windows 16,64,256
```

它会追加一个 synthetic `user_dense` fid，只用当前 row 内的 `user_int_feats_{15,65,66}` 和若干 sequence side channel 做 clean overlap 统计，不读取 label，也不扫描跨样本统计。输出包括 pair-level hit、full/recent hit count、latest match age、profile hit ratio，以及 domain-level aggregate。关闭时不改变 sparse schema、sparse sidecar 或 RankMixer token 数。

run.sh 里推荐先跑：

```bash
EXPERIMENT="profile_seq_cross_min"
```

再看 `profile_seq_cross_all`。这里的 `all` 是 audit 文档中通过 row-hit/lift 筛过的用户画像-序列 top pair，不是所有字段笛卡尔积。

## 模型结构

入口在 [model.py](/Users/williamhwang/Desktop/Research/recommend/algoqq/taac2026/model.py)，主类是 `PCVRHyFormer`。整体流程：

```text
user/item sparse + dense -> NS tokens
sequence side-info + time -> sequence tokens
NS tokens + sequence pooled info -> per-domain Q tokens
Q/NS/sequence tokens -> MultiSeqHyFormerBlock
all Q tokens -> classifier -> PCVR logit
```

### Non-Sequence Tokens

user/item int 特征支持两种 tokenizer：

```bash
--ns_tokenizer_type group|rankmixer
```

- `group`：按 fid/group 产生 token。
- `rankmixer`：把所有 fid embedding 串接后切成固定数量 token，当前 `run.sh` 使用 `user_ns_tokens=5`、`item_ns_tokens=2`。

多值 sparse fid 默认 mean pooling，可选：

```bash
--multi_value_pool freq_weighted
```

这会用 train frequency 的 `log1p(count)` 做权重，让高置信度 ID 在多值字段里占更高权重。

### Per-FID Dense Encoder

```bash
--dense_encoder_type linear|per_fid
```

`linear` 是 master baseline 风格：

```text
all dense values -> one Linear -> user dense token
```

`per_fid` 是当前推荐：

```text
fid slice -> fid-specific encoder -> fid embedding
all fid embeddings -> masked softmax weighted merge -> user dense token
```

详细说明见 [PER_FID_AND_CONT_TIME_FEATS.md](/Users/williamhwang/Desktop/Research/recommend/algoqq/taac2026/PER_FID_AND_CONT_TIME_FEATS.md)。

### Sequence Tokens

每个 domain 的 sparse side-info 先按 channel embedding，再 concat + Linear 到 `d_model`。之后叠加：

```text
time bucket embedding
continuous time projection       # --use_cont_time_feats
sequence numeric projection      # --seq_numeric_mode dense
frequency bucket embedding       # --use_freq_bucket_embedding
```

sequence encoder 可选：

```bash
--seq_encoder_type transformer|longer|swiglu
```

- `transformer`：标准 self-attention encoder。
- `longer`：Top-K 压缩长序列路径。TAAC sequence 是新到旧排列，默认 `--seq_recent_side head`，因此 Longer 的 Q token 来自最近行为。
- `swiglu`：attention-free 轻量 encoder。

`sf` 分支的 q-attention Longer 已移植，可通过 `--longer_topk_mode q_attention` 让 Longer 用当前 HyFormer Q token 对长序列 token 打分选 top-k；默认 `recent` 保持原最近行为选择。

DIN 相关模型侧 ablation 也已移植：

```bash
--use_din_aux
--use_new_din
--new_din_fusion output|q|both
--use_din_item_id_target
--din_item_id_target_mode residual|only
```

`din_aux` 会把 item-target aware 的序列兴趣向量 gated residual 到各 domain Q token；`new_din_*` 是独立 DIN tower，可融合到 classifier input、初始 Q token 或二者。默认的 DIN target 来自 item sparse NS token 和可选 item dense token 的均值。`--use_din_item_id_target` 会额外读取 raw `item_id`，hash 成 DIN 专用 embedding，只作为 DIN query 使用，不追加到 item sparse schema，不进入 RankMixer 主路径，也不改变 sparse sidecar。`residual` 用一个小初始 gate 把 item_id target 加到旧 target 上，`only` 则完全替换旧 target。`new_din` 与 `seq_encoder_type=longer` 互斥，和 `din_aux` 也互斥。

RankUp 论文启发的模块默认关闭：

```bash
--erank_log_every 200
--erank_sample_size 128
--erank_log_valid_batches 0
--use_global_context_residual
--use_global_context_token
--use_ue_item_cross
--ue_item_cross_mode residual|token
--ue_item_cross_formula rich|hadamard
--ue_item_cross_user_dense_fids 61,87
--use_ns_output_fusion
--ns_output_fusion_gate_init -2.0
--use_item_target_in_qgen
--use_ns_self_attn
--num_cross_layers 2
--cross_low_rank 64
--cross_dropout 0.1
--use_se_net
--se_reduction 2
--se_gate_init -2.0
```

`erank` 只做诊断，在 TensorBoard 写 `ERank/*` 和 `ERankRatio/*`，不改变模型输出。`global_context_residual` 把 NS token 均值经 MLP 后 gated residual 到所有 NS token，不改变 `T`；`global_context_token` 则把显式 global NS token 前置到 NS token 段。`ue_item_cross` 要求 `dense_encoder_type=per_fid`，`rich` 公式使用 `[ue,item,ue*item,ue-item]` 交叉，`hadamard` 公式使用更贴近 RankUp 的 `Proj(ue*item)`；`residual` 模式加到 user dense token，不改变 `T`，`token` 模式追加一个显式 cross NS token。`ns_output_fusion` 在 HyFormer blocks 后把最终 NS tokens 融合到 classifier 前的 output：不开 `global_context_token` 时使用 mean pooling，开启时直接使用前置的 global token，不改变 `T`。`item_target_in_qgen` 把 pooled item target 显式拼入 Q generator 输入，也不改变 `T`。当前 run.sh 的 `time_activity_full_advanced_rankup_tokens_d72` 同时打开 global token 和 UE×item cross token，默认 schema 下 `T=16 -> 18`，因此显式使用 `d_model=72`，并使用 `ue_item_cross_formula=hadamard`。

`arch_v9` 结构模块参考了另一版分支中的搜广推常见交叉网络：`use_ns_self_attn` 在每个 HyFormer block 内对 NS tokens 做一次 Pre-LN self-attention；`num_cross_layers` 在 Q generator 之前对展平后的 NS token 集合做 DCN-v2/CrossNet 交叉，支持低秩分解和 dropout；`use_se_net` 对 NS token 做 identity-safe SENet gating。三者都默认关闭，不改变输入 schema，也不改变 token 数。

长序列采样可选：

```bash
--seq_sampling_strategy recent|short_long_log|short_long_uniform
--seq_recent_len 128
```

- `recent`：保留最新 `seq_max_lens` 个 token，等价旧截断。
- `short_long_log`：保留最近 `seq_recent_len` 个 token，再从更旧历史中按 log spacing 采样。
- `short_long_uniform`：保留最近前缀，再从更旧历史中均匀采样。

dataset 和 sparse frequency sidecar 共用同一采样策略，避免训练 token 与频率统计不一致。

### Backbone

`MultiSeqQueryGenerator` 为每个 sequence domain 生成独立 Q token；`MultiSeqHyFormerBlock` 处理 Q token、NS token 与各 domain sequence token。RankMixer 支持：

```bash
--rank_mixer_mode full|ffn_only|none
```

`full` 模式要求：

```text
d_model % T == 0
T = num_queries * num_sequence_domains + num_ns_tokens
```

如果某个 ablation 新增 token，比如 `numeric_int_mode=dense|dual` 追加 `item_dense` token，可能需要改 `d_model`、token 数，或临时使用 `ffn_only`。

FFN 类型可选：

```bash
--ffn_type gelu|swiglu
```

## Sparse Frequency 与长尾正则

入口在 [sparse_frequency.py](/Users/williamhwang/Desktop/Research/recommend/algoqq/taac2026/sparse_frequency.py)。当启用 row reset、lowfreq dropout、freq-weighted pooling、freq bucket 或 lowfreq remap 时，训练会构建 sparse frequency sidecar：

```text
sparse_freq_state.npz
sparse_policy.json
```

manifest 会记录：

```text
schema_hash
seq_max_lens
valid_ratio/train_ratio
feature_semantics_fingerprint
lowfreq_remap config
```

配置不匹配会 rebuild，避免训练/推理输入空间不一致。

`SPARSE_PRESET` 控制 sparse ablation：

```text
baseline       table_reset + reinit_cardinality_threshold=0
stats          只构建/加载 sparse stats
row_reset      只按低频 row reset
full           row reset + lowfreq dropout
full_norm      full + sparse row norm clip
full_pool      full_norm + freq_weighted pooling
full_bucket    full_pool + frequency bucket embedding
full_hash      full_bucket + lowfreq hash remap，当前默认服务器实验
off            关闭 sparse reset
```

## Loss 与 Trainer

入口在 [trainer.py](/Users/williamhwang/Desktop/Research/recommend/algoqq/taac2026/trainer.py)。当前是 pointwise binary classification：

```bash
--loss_type bce|focal
```

- `bce`：默认 `BCEWithLogitsLoss`。
- `focal`：用于正负样本极不均衡时的 ablation，参数为 `--focal_alpha`、`--focal_gamma`。

验证指标：

```text
Binary AUC
Binary logloss
```

优化器分治：

- sparse embedding 参数：Adagrad，`--sparse_lr`
- 其他 dense 参数：AdamW，`--lr`
- dense/sparse 梯度分别 clip
- dense LR 支持 warmup + cosine
- sparse LR 支持独立 warmup
- 可选 `--ema_decay 0.999 --ema_scope dense`：只对 AdamW 管理的 dense 参数维护 EMA，验证和导出的 `model.pt` 使用 EMA 权重，`training_state.pt` 仍保留 raw 权重和 EMA shadow 以便续跑。sparse embedding 不进 EMA，避免和 full_hash 的 row reset / hash remap 冲突。

checkpoint 会保存 `schema.json`、`train_config.json`、dense stats、sparse sidecar、feature semantics config 等必要文件。`infer.py` 会按 checkpoint 内配置重建 dataset 与 model，并严格加载 `state_dict`，避免 validation/infer 输入不一致。

## 当前默认命令

直接训练：

```bash
bash run.sh
```

当前脚本默认实验标签：

```bash
EXPERIMENT_DEFAULT=time_activity_full_advanced
SPARSE_PRESET_DEFAULT=full_hash
SPLIT_STRATEGY=row_group_tail
FEATURE_SEMANTICS_PRESET_DEFAULT=sample_audit
SPARSE_VALUE_ENCODING_DEFAULT=zero_missing
USE_ITEM_ID_HASH_DEFAULT=false
SPARSE_CACHE_TAG=full_hash_rg_sampleaudit_zm_noitemid_time_utc8_zinit_int_lhsummary
NUM_WORKERS_DEFAULT=2
NUM_EPOCHS_DEFAULT=5
```

默认 active config：

```bash
--ns_tokenizer_type rankmixer
--user_ns_tokens 5
--item_ns_tokens 2
--num_queries 2
--ns_groups_json ""
--emb_skip_threshold 1000000
--use_cont_time_feats
--dense_encoder_type per_fid
--feature_semantics_preset sample_audit
--sparse_value_encoding zero_missing
--no_item_id_hash
--item_id_hash_buckets 262144
--split_strategy row_group_tail
--split_time_col timestamp
--use_abs_time_user_int_feats
--abs_time_timezone utc+8
--use_long_history_summary
--long_history_windows 86400,604800,2592000
--num_epochs 5
--best_checkpoint_mode last_epoch
--warmup_steps 1000
--dense_lr_schedule cosine
--dense_lr_decay_epochs 10
--dense_min_lr_ratio 0.1
--dense_weight_decay 0.01
--sparse_warmup_steps 0
--sparse_lr 0.02
--dense_clip_norm 1.0
--sparse_clip_norm 1.0
--num_workers 2
--reinit_sparse_after_epoch 1
--amp_dtype fp16
```

训练/RankUp 相关可选预设：

```bash
EXPERIMENT=arch_v9_nsattn
EXPERIMENT=arch_v9_nsattn_nsfusion
EXPERIMENT=arch_v9_cross
EXPERIMENT=arch_v9_cross_nsfusion
EXPERIMENT=arch_v9_se
EXPERIMENT=arch_v9_se_nsfusion
EXPERIMENT=arch_v9_cross_se
EXPERIMENT=arch_v9_cross_se_nsfusion
EXPERIMENT=arch_v9_nsattn_cross
EXPERIMENT=arch_v9_nsattn_cross_nsfusion
EXPERIMENT=time_activity_full_advanced_ema
EXPERIMENT=time_activity_full_advanced_nsfusion
EXPERIMENT=time_activity_full_advanced_itemq
EXPERIMENT=time_activity_full_advanced_nsfusion_itemq
EXPERIMENT=time_activity_full_advanced_ema_nsfusion_itemq
EXPERIMENT=time_activity_full_advanced_v9arch_ema_nsfusion
EXPERIMENT=time_activity_full_advanced_v2
EXPERIMENT=time_activity_full_advanced_v2_ema
EXPERIMENT=time_activity_full_advanced_v2_nsfusion
EXPERIMENT=time_activity_full_advanced_v2_itemq
EXPERIMENT=time_activity_full_advanced_v2_nsfusion_itemq
EXPERIMENT=time_activity_full_advanced_v2_ema_nsfusion_itemq
EXPERIMENT=time_activity_full_advanced_v2_v9arch_ema_nsfusion
EXPERIMENT=time_activity_full_advanced_erank
EXPERIMENT=time_activity_full_advanced_globalres
EXPERIMENT=time_activity_full_advanced_uecross
EXPERIMENT=time_activity_full_advanced_globalres_uecross
EXPERIMENT=time_activity_full_advanced_rankup_tokens_d72
EXPERIMENT=time_activity_full_advanced_v2_rankup_tokens_d72
EXPERIMENT=time_activity_full_advanced_rankup_tokens_rich_d72
EXPERIMENT=time_activity_full_advanced_v2_rankup_tokens_rich_d72
EXPERIMENT=time_activity_full_advanced_v2_rankup_tokens_rich_d72_ema
EXPERIMENT=time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion
EXPERIMENT=time_activity_full_advanced_v2_rankup_tokens_rich_d72_itemq
EXPERIMENT=time_activity_full_advanced_v2_rankup_tokens_rich_d72_nsfusion_itemq
```

base/v2 的 `ema/nsfusion/itemq` 预设保持默认 `T=16,d_model=64`；`rankup_tokens_d72` 预设把 global context 和 UE×item cross 都作为独立 NS token，默认 schema 下 `T=18,d_model=72`。不带 `rich` 的版本使用论文式 Hadamard `Proj(ue*item)`，带 `rich` 的版本使用 `[ue,item,ue*item,ue-item] -> MLP`。`v2` 版本额外打开 long-history summary v2。`*_ema` 加入 dense-only EMA，不改变模型结构或输入。`nsfusion` 和 `itemq` 分别加入 NS output fusion、item-conditioned Q generator，均不改变 token 数。

近期远程结果显示，`time_activity_full_advanced_v2_ema_nsfusion_itemq` 在 epoch 5 的 validation AUC/logloss 优于 `time_activity_full_advanced`，但黑箱 test AUC 更差，说明 v2 短窗统计被更强交互路径放大后可能更贴合本地 validation 而不泛化。最后一次低风险候选建议使用 `time_activity_full_advanced_v2_ema`；如果其 test 仍不如当前最佳 `time_activity_full_advanced`，最终提交应回到 `time_activity_full_advanced`。

默认 `SPARSE_PRESET=full_hash`，额外展开：

```bash
--sparse_policy full
--row_reset_max_count 1001
--row_reset_period 1
--use_lowfreq_dropout
--use_sparse_row_norm_clip
--row_norm_count5 0.3
--row_norm_count20 0.5
--multi_value_pool freq_weighted
--use_freq_bucket_embedding
--freq_bucket_boundaries 1,5,20,100,1000
--freq_bucket_dim 8
--lowfreq_remap hash
--sparse_min_id_freq 3
--lowfreq_hash_buckets 1024
```

## 训练续跑

当前训练会默认额外保存 true-resume 状态：

```text
<TRAIN_CKPT_PATH>/latest_training_state.pt
<TRAIN_CKPT_PATH>/global_step*.best_model/training_state.pt
```

`training_state.pt` 不只是 `model.pt`，还包含 dense/sparse optimizer、AMP scaler、early-stopping 状态、`global_step`、LR schedule 进度、RNG 状态，以及启用 EMA 时的 dense EMA shadow。续跑只用于固定 epoch / `--best_checkpoint_mode last_epoch` 口径；early-stopping AUC 口径应让它自己按 validation AUC 停下，不做手动续跑。续跑时应保持数据语义、模型结构、sparse sidecar 和实验 preset 不变，只把目标总 epoch 调大，并设置：

```bash
RESUME_FROM_DEFAULT="/path/to/latest_training_state.pt"
NUM_EPOCHS_DEFAULT="6"
```

也可以把 `RESUME_FROM_DEFAULT` 指向某个 `global_step*.best_model` 目录或该目录下的 `model.pt`，脚本会自动寻找同目录的 `training_state.pt`。`latest_training_state.pt` 是每个 epoch 结束后的最新训练状态；`best_model/training_state.pt` 更接近“从这个输出模型继续训”的语义。

远程平台的缓存/输出目录可能不会长期保留旧权重。`run.sh` 默认：

```bash
RESUME_MISSING_OK_DEFAULT="true"
```

因此当设置了 `RESUME_FROM_DEFAULT` 但对应 `training_state.pt` 已被清空时，训练会在日志里明确写出 `resume requested ... falling back to scratch initialization`，然后从随机初始化重新训练；如果成功恢复，会写出 `restored full training state from ...`。想让缺失 resume 状态直接报错，可设 `RESUME_MISSING_OK_DEFAULT="false"`。

多卡/DDP 不支持 true resume；当前续跑只按单卡训练路径维护。

当前续跑粒度是 epoch 边界；不会从一个 epoch 中间的 batch 精确恢复。

常用 ablation：

```bash
# 黑箱平台优先直接改 run.sh 的 EXPERIMENT=...
EXPERIMENT="time_activity_full"         # utc+8 abs-time + sequence activity
EXPERIMENT="time_activity_lhsummary"    # utc+8 abs-time + long history summary
EXPERIMENT="time_activity_full_advanced_din_aux"
EXPERIMENT="time_activity_full_advanced_newdin_output"
EXPERIMENT="time_activity_full_advanced_newdin_output_itemidtarget"
EXPERIMENT="time_activity_full_advanced_v2"
EXPERIMENT="aligned_899091"
EXPERIMENT="time_activity_full_advanced_aligned_value_residual_6566"
EXPERIMENT="time_activity_full_advanced_aligned_routed_weighted"
EXPERIMENT="time_activity_full_advanced_aligned_routed_gated"
EXPERIMENT="time_activity_full_advanced_pairtok_compact_s3p2"
EXPERIMENT="time_activity_full_advanced_pairtok_compact_s4p1"
EXPERIMENT="time_activity_full_advanced_pairdense_aux_keepint_s5a1"
EXPERIMENT="time_activity_full_advanced_pairtok_additive_s5p2_d72"
EXPERIMENT="numeric_user54_dual"
EXPERIMENT="profile_seq_cross_min"
EXPERIMENT="profile_seq_cross_all"

# 若平台允许环境变量，也可改 sparse preset：
SPARSE_PRESET=baseline bash run.sh
SPARSE_PRESET=full_bucket bash run.sh
```

建议记录每个实验的完整命令、validation AUC/logloss、黑箱 test 分数、sparse sidecar 是否 rebuild、是否改变 token 总数 `T`。

## 推理同步

[infer.py](/Users/williamhwang/Desktop/Research/recommend/algoqq/taac2026/infer.py) 会从 `MODEL_OUTPUT_PATH` 读取：

```text
model.pt
train_config.json
schema.json
sparse_freq_state.npz / sparse_policy.json
feature_stats.json
feature_semantics_config
```

推理侧会重建同样的：

- feature semantics
- dense schema 与 per-FID dense encoder
- item_id hash
- seq numeric dims
- sparse vocab expansion / lowfreq remap
- time feature配置
- model hyperparameters

如果 checkpoint 配置需要 sparse sidecar 但文件缺失，推理会直接报错，不会静默退回 baseline 输入。

## 工程能力

这些是训练稳定性和效率优化，不是主要建模创新。

### DDP

设置 `NPROC_PER_NODE` 会使用 `torchrun`：

```bash
NPROC_PER_NODE=4 bash run.sh
```

DDP 下 `--batch_size` 表示全局 batch size。训练 Row Groups 会按行数做 greedy balancing；验证只在 rank 0 跑完整验证集。为避免不同 rank 训练步数不一致，trainer 使用最小本地 step 数做 epoch 内对齐。

### AMP 与 compile

```bash
--amp_dtype none|fp16
--use_compile
--compile_mode default|reduce-overhead|max-autotune
```

FP16 AMP 只包 forward/loss；dense projection 中容易受 raw dense 数值影响的部分会保持 FP32。`torch.compile` 只包训练 forward model，checkpoint 和 optimizer 仍使用原始模型对象。

### DataLoader 性能

dataset 做了预分配 buffer、变长 list vectorized padding、shuffle buffer 重排、文件系统 tensor sharing 等优化。`user_id` 会跟随 shuffle 索引一起重排，避免样本与元数据错位。

## 重要风险

1. full data 是黑箱。sample audit 可作为方向依据，但上云前最好复核 raw 0、`-1`、item_id 复用率、numeric candidate 分布。
2. `--use_user_dense_mask` 当前 AUC 负向，默认不要打开。
3. `numeric_int_mode=dense|dual` 如果包含 item numeric，可能新增 `item_dense` token，从而改变 RankMixer `T`。优先用 `numeric_user54_dual` 这种不改 `T` 的 ablation。
4. dense stats 必须只由训练样本生成，不能扫验证/测试。
5. continuous time features 包含 `future_timestamp_flag`。sample 文档显示序列 timestamp 早于样本 timestamp，但全量仍建议统计一次。
6. `full_bucket/full_hash` 会改变 sparse embedding 结构，checkpoint 必须携带对应 sidecar。
7. 当前 trainer 完整支持的是单 logit 二分类；`action_num > 1` 尚未作为主路径验证。
