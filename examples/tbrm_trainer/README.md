# TBRM 训练运行指南

TBRM（Trajectory-level Bellman Residual Minimization）是一种 **无 critic** 的 RL 目标：将策略的
`v_s1_lse`（预测首个 response token 的 logits 在词表维上的 logsumexp）回归到轨迹级奖励上。
没有 critic、没有 GAE/advantage、没有 old-log-prob 计算；对参考策略的 KL 仅作为 **metric** 记录，
不进入损失。

本目录是 `verl/tbrm`（commit `c0deb75`）向 **V1 架构**（engine-worker / TransferQueue）的移植。
移植的核心改动：参考策略统计量（`traj_level_rewards_ref` / `v_s1_lse_ref`）在训练开始前
用 `algorithm.ref_infer_k` 个参考样本对全数据集**预计算**，并**持久化**为训练 parquet 文件的
两个 float32 列（`tbrm_ref_reward_mean` / `tbrm_ref_v_s1_lse_mean`），训练时直接从数据集读取。

## 环境要求

- NVIDIA GPU（默认）或 Ascend NPU；单机多卡即可运行
- 依赖通过仓库根目录的 `uv.lock` 管理：GPU + vllm/sglang + fsdp 组合会自动走
  `uv run --frozen --all-packages --extra vllm --extra fsdp`（需安装 [uv](https://astral.sh/uv)）；
  其他后端 / NPU 回退到当前 python 环境
- 从 **verl 仓库根目录** 运行所有命令

## 第 1 步：准备数据

用 `examples/data_preprocess/tbrm_math.py` 把 HuggingFace 数据集转成 verl 需要的 parquet
（生成 `prompt`（messages 列表）/ `reward_model`（`ground_truth` + `style`）/ `data_source` 列）：

```bash
mkdir -p ~/data/tbrm_math

# 训练集
python3 examples/data_preprocess/tbrm_math.py \
    --hf_repo_id agentica-org/DeepScaleR-Preview-Dataset \
    --split train \
    --system_prompt qwen-math \
    --output_path ~/data/tbrm_math/train.parquet \
    --shuffle

# 测试集
python3 examples/data_preprocess/tbrm_math.py \
    --hf_repo_id agentica-org/DeepScaleR-Preview-Dataset \
    --split test \
    --system_prompt qwen-math \
    --output_path ~/data/tbrm_math/test.parquet
```

### 参数说明

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--hf_repo_id` | 必填 | HuggingFace 数据集 ID |
| `--output_path` | 必填 | 输出 parquet 路径 |
| `--split` | `train` | 数据集 split |
| `--system_prompt` | `qwen-math` | 系统提示词，可选 `qwen-math` / `r1-zero` / `r1-zero-boxed` |
| `--append_instruction` | `qwen-math` | 追加到问题末尾的指令，可选 `qwen-math` / `r1-zero` / `null`（不追加） |
| `--problem_key` / `--answer_key` | `problem` / `answer` | 数据集中问题/答案字段名 |
| `--data_source` | 数据集 ID | 自定义 `data_source` 列 |
| `--gt_style` | `rule` | ground truth 风格 |
| `--filter` | 无 | 行过滤，格式 `列名:shell通配符`，支持 `&`（与）/ `\|`（或），如 `--filter "level:3-5&subject:algebra"` |
| `--shuffle` | 关 | 处理前打乱数据 |

> `data_source` 列是可选的：不写该列时，TBRM 的稳定 prompt key 会自动降级（`data_source=""`）。

## 第 2 步（推荐）：两阶段运行

TBRM 分为两个阶段：**阶段 1** 只做参考统计预计算（推理密集，写入 parquet 后退出），
**阶段 2** 只做 RL 训练（自动跳过预计算）。

**阶段 1：预计算 ref 统计（独立运行）**

```bash
bash examples/tbrm_trainer/run_ref_precompute.sh
```

预计算 pipeline（`algorithm.ref_infer_backend=rollout`，默认）针对推理效率做了三点优化：

1. **生成走 colocated vLLM rollout 引擎**（TP=4 连续批处理 + 每 prompt 的 k 个采样共享
   prompt KV 前缀缓存），替代旧的 FSDP ref 模型 HF generate——能吃满全部 4 张 H100；
2. **`v_s1_lse` 只对 prompt 做一次前向**：预测首个 response token 的 logits 位于
   prompt 最后一个位置，由因果注意力可知它与采样出的 response 无关——因此每个
   unique prompt 只需一次 ≤`max_prompt_length` 长度的前向（旧实现对每个样本做
   prompt+response 全长前向）；
3. **全量数据集扫描 + 去重**：不再经过 `drop_last=True` 的 dataloader（旧实现会丢掉
   末尾不足一个 batch 的行，后续训练撞到这些行会 KeyError），重复 prompt 只算一次。

**阶段 2：RL 训练**

```bash
bash examples/tbrm_trainer/run.sh
```

阶段 2 检测到 parquet 中已有 `tbrm_ref_reward_mean` / `tbrm_ref_v_s1_lse_mean` 列时，
自动跳过预计算直接训练。

### 断点续跑

预计算 pipeline 每"生成+打分"一个 wave（`ref_infer_wave_prompts`，默认 2048 个 prompt）、
每算完一批 `v_s1_lse` 前向，就把累计的每 prompt 统计**原子写入 sidecar 文件**
`<train_file>.tbrm_ref_stats.pt`（按稳定 prompt key 索引）：

- 运行**中途失败/OOM**：直接重跑 `run_ref_precompute.sh`，已完成的 prompt 自动跳过，
  只补缺失部分（日志：`TBRM: resume state — N/M prompts already scored ...`）
- 最终成功后：结果原子写回 parquet 两列，sidecar 保留（换 `REF_INFER_K` 重算时用作增量基线；
  改了 k 会自动全部失效重算）
- 想强制全量重算：`REF_INFER_OVERWRITE=True ...`（忽略 parquet 列），
  或删掉 sidecar 文件 `rm /workspace/train.parquet.tbrm_ref_stats.pt`

### 相关参数（两个脚本通用）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `REF_INFER_K` | `4` | 预计算时每个 prompt 的参考采样数 |
| `REF_INFER_BACKEND` | `rollout` | 预计算生成后端：`rollout`（vLLM/sglang 引擎，快）/ `hf`（FSDP ref worker HF generate，慢） |
| `REF_INFER_GEN_CONCURRENCY` | `512` | `rollout` 后端的最大在途请求数（仅预计算脚本） |
| `REF_INFER_OVERWRITE` | `False` | `True` 强制重算参考统计（忽略数据集中已有列） |
| `REF_INFER_WAVE_PROMPTS` | `2048` | rollout 后端每个"生成+打分" wave 的 prompt 数（决定 sidecar 存档粒度） |

> 注意：`rollout` 后端要求 actor 处于**初始权重**（`global_steps == 0`）。若要从
> 断点续训的 run 里补算统计，请用 `REF_INFER_BACKEND=hf`（ref worker 始终持有
> `model.path` 的初始权重），或从头运行阶段 1。

## 第 2 步（单阶段替代）：直接启动训练

也可以不分工况，一条命令完成"预计算 + 训练"（首次运行时先预计算再训练，后续运行
直接训练）：

```bash
bash examples/tbrm_trainer/run.sh
```

默认配置：`Qwen/Qwen2.5-Math-1.5B`、8 GPU、vLLM rollout、`TRAIN_BATCH_SIZE=128`。
所有参数都可用环境变量覆盖，例如：

```bash
MODEL_PATH=Qwen/Qwen2.5-Math-1.5B \
TRAIN_FILE=~/data/tbrm_math/train.parquet \
TEST_FILE=~/data/tbrm_math/test.parquet \
NGPUS_PER_NODE=8 \
REF_INFER_K=8 \
bash examples/tbrm_trainer/run.sh
```

### 常用环境变量

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `MODEL_PATH` | `Qwen/Qwen2.5-Math-1.5B` | 模型路径（本地路径或 HF ID） |
| `TRAIN_FILE` / `TEST_FILE` | `~/data/tbrm_math/{train,test}.parquet` | 训练/验证数据 |
| `NNODES` / `NGPUS_PER_NODE` | `1` / `8` | 节点数 / 每节点卡数 |
| `TRAIN_BATCH_SIZE` | `128` | 每步全局样本数 |
| `PPO_MINI_BATCH_SIZE` | `128` | **保持等于 `TRAIN_BATCH_SIZE`**（旧 TBRM 单整批更新语义，见下） |
| `PPO_MICRO_BATCH_SIZE_PER_GPU` | `8` | actor 每 GPU micro-batch |
| `REF_GEN_MICRO_BATCH_SIZE` | `16` | 预计算阶段 ref 生成 micro-batch（经 hydra `+` 注入的新键） |
| `MAX_PROMPT_LENGTH` / `MAX_RESPONSE_LENGTH` | `1024` / `2048` | 长度上限 |
| `ACTOR_LR` | `2e-6` | actor 学习率 |
| `BETA` | `0.02` | KL 系数（仅 metric，不进损失） |
| `REF_INFER_K` | `8` | 预计算时每个 prompt 的参考采样数 |
| `REF_INFER_OVERWRITE` | `False` | `True` 强制重算参考统计（忽略数据集中已有列） |
| `ROLLOUT_TP` / `ROLLOUT_GPU_MEM_UTIL` / `ROLLOUT_N` | `1` / `0.6` / `1` | rollout 并行/显存/每 prompt 采样数 |
| `INFER_BACKEND` | `vllm` | rollout 后端（`vllm` / `sglang`） |
| `DEVICE` | 自动探测 | `gpu` 或 `npu` |
| `VERL_USE_UV` | `1` | `0` 用系统 python 启动（不走 uv） |
| `SAVE_FREQ` / `TEST_FREQ` / `TOTAL_EPOCHS` | `20` / `5` / `15` | checkpoint / 验证频率、总 epoch |
| `PROJECT_NAME` / `EXPERIMENT_NAME` | `verl_tbrm_example` / `qwen25math_1.5b_tbrm` | wandb 项目/实验名 |

其余参数直接追加到命令行即可（脚本末尾 `"$@"` 透传），例如：

```bash
bash examples/tbrm_trainer/run.sh trainer.total_training_steps=50
```

## 首次运行 vs 后续运行

**首次运行**（parquet 无 ref 统计列）：

1. `on_init_end` 检测到 `tbrm_ref_reward_mean` / `tbrm_ref_v_s1_lse_mean` 列缺失
2. 自动用参考策略对**全数据集**每 prompt 采样 `REF_INFER_K` 个回复（默认经
   rollout 引擎；`ref_infer_backend=hf` 时为 FSDP ref 模型 HF generate），
   用 reward manager 打分，计算 `v_s1_lse`，得到每 prompt 均值
   （日志：`TBRM: precomputing reference statistics over the dataset ...`）
3. 结果**原子写回**训练 parquet（tmp 文件 + `os.replace`；未匹配行写 NaN）
   （日志：`TBRM: reference statistics persisted into N parquet file(s) ...`）
4. 开始训练

**后续运行**（列已存在）：跳过预计算直接训练
（日志：`TBRM: reference statistics found in the dataset columns; skipping the precompute`）。
想强制重算：`REF_INFER_OVERWRITE=True bash examples/tbrm_trainer/run.sh`。

> 注意：预计算阶段会**修改训练 parquet 文件**（追加两列）。建议先备份数据，
> 或对只读数据集先复制一份再训练。

## rollout_brm：用首次 rollout 的 reward mean 参数化 value

`examples/tbrm_trainer/run_rollout_brm_qwenmath.sh` 使用
`actor_rollout_ref.actor.tbrm_loss_type=rollout_brm`，不再预计算初始策略的参考统计量，
而是把 value 参数化为：

```
value = kl_coef * (v_s1_lse - v_s1_lse_at_first_rollout) + first_rollout_reward_mean
```

每个 prompt 在 GRPO 中会 rollout `n` 条轨迹。该 prompt **第一次出现**时：

1. 用这 `n` 条轨迹的 reward 求均值 `first_rollout_reward_mean`；
2. 用**当前 actor**（同步训练下尚未更新，即 rollout 时的策略）对该 prompt 做一次
   prompt-only 前向，得到 `v_s1_lse_at_first_rollout`；
3. 把两者写入训练 parquet 的 `tbrm_rollout_reward_mean` /
   `tbrm_rollout_v_s1_lse` 两列。

写入后这两个量不再改变；后续 epoch / step 再次遇到同一 prompt 时直接复用固定锚点，
只有公式中的 `v_s1_lse` 随当前策略变化。脚本中 `MAX_CKPT`（默认 10）对应
`trainer.max_actor_ckpt_to_keep`。

> 注意：该模式会**就地修改训练 parquet**（新增 `tbrm_rollout_reward_mean` /
> `tbrm_rollout_v_s1_lse` 两列）。建议先备份数据；重启训练时会从这两列恢复锚点，
> 已写入的锚点不会被覆盖。

## SAO-token：逐 token 后缀优势 + log-partition 校正（`tbrm_loss_type=sao_token`）

`examples/tbrm_trainer/run_sao_token_qwenmath.sh` 与 `run_tbrm_qwenmath.sh`
**只差损失**（`actor_rollout_ref.actor.tbrm_loss_type=sao_token`，其余数据/模型/
优化器/rollout 参数完全相同）。它把 TBRM 的轨迹级平方残差换成 SAO-token 的
actor 损失（reward 单位，$\beta$ = `algorithm.kl_ctrl.kl_coef` = `BETA`）：

```
S_t     = sum_{j>=t} [log pi_0(a_j|s_j) - log pi_ref(a_j|s_j)]
V_t(θ)  = beta * [U_θ(s_t) - U_ref(s_t)]
A_t     = R - B_t - V_t(θ_0) - beta * S_t
L_U     = -(1/M) sum_t sg(A_t) * V_t(θ)
L       = L_PPO + L_U
```

若希望实验名（`trainer.experiment_name`）和保存目录（`trainer.default_local_dir`）
都直接使用 `sao-token`，用 `examples/tbrm_trainer/run_sao_token.sh`：其余超参与
本脚本完全一致，只是 `EXPERIMENT_NAME=sao-token`、`SAVE_DIR=./sao-token`、
`SWANLAB_LOG_DIR=swanlog_sao-token`。

- $U_\theta(s_t)$ / $U_0(s_t)$ / $U_{\rm ref}(s_t)$：每个动作位置上的 token 级
  logsumexp（`calculate_logsumexp=True`），分别来自当前 actor forward、
  批首 actor recompute（`prox_logp` / `tbrm_u_prox`）和 ref forward
  （`ref_logsumexp`，仅 `sao_token` 模式额外计算）。
- $B_t$：`traj_level_rewards_ref`（parquet 的 `tbrm_ref_reward_mean` 列，逐 prompt
  的参考奖励均值，广播到该回答的每个 token），即 SAO-token 的冻结 `reward_ref`
  baseline；`R` 是 `traj_level_scores`。
- $L_{\rm PPO}$：使用在**全 batch 有效 token 上标准化**的 $A_t$ 与
  `ratio = exp(logpi_theta - prox_logp)`，ratio 裁剪到
  `[1 - sao_token_eps_clip_low, 1 + sao_token_eps_clip_high]`（默认 `[0.7, 6.0]`）；
  若 batch 里有 `rollout_log_probs`，DIS 以 `w_t = exp(prox_logp - rollout_log_probs)`
  （带内 `[sao_token_dis_lower, sao_token_dis_upper]` = `[0.3, 5.0]`）加权 PPO 项，
  带外 PPO 权重为 0；**`L_U` 不使用 DIS，覆盖所有有效动作**，且用原始 $A_t$
  （`sao_u_grad = -beta * A_t`）。
- 同步 on-policy 且每步只做一次整批更新（`PPO_MINI_BATCH_SIZE == TRAIN_BATCH_SIZE`、
  `ppo_epochs=1`）时，`prox_logp == log_prob.detach()`，PPO ratio 恒为 1（裁剪不生效），
  PPO 项梯度为 `-A_hat_t * grad log pi_theta`；`L_U` 的梯度只经 `log_partition` 传回
  logits：`∂L_U/∂U_θ(s_t) = -beta * A_t / M`。
- `M` 为全局有效动作 token 数（`batch_num_tokens`），损失按 verl 的 `token-mean`
  约定做 DP/micro-batch 归一化（与 PPO 的 `agg_loss` 一致）。
- 训练日志：`actor/sao_token_pg_loss`、`actor/sao_token_partition_loss`、
  `actor/sao_token_clip_frac`、`actor/sao_token_dis_mask_ratio` 等；trainer 侧
  `tbrm/sao_token_*` 记录 $A_t$ 的均值/标准差、suffix log-ratio 与 correction 均值。
- `sao_token` 要求 `kl_coef`（$\beta$）为正；除曲线上的差异外，其余 ref 统计列
  （`tbrm_ref_reward_mean`）与其他 TBRM/BRM 实验完全复用。
- 当前 `sao_token` 只在在线同步 TBRM trainer（`trainer.v1.trainer_mode=tbrm`，
  如 `run_sao_token_qwenmath.sh`）里接线；offline / off-policy trainer 未接入。
  由于 `prox_logp` 用批首 actor recompute 得到，每步会多一次 actor forward（与 PPO
  的 `old_log_prob` recompute 同量级）。

## 注意事项与限制

- **ref policy 使用 actor 的初始权重**（标准 PPO 参考语义）。新版配置没有独立的
  ref 模型路径覆盖（`init_model` 中 `ref_config.model_config = deepcopy(model_config)`）；
  这与旧版 `ref_model_path` 可指向不同模型的行为不同
- **KL 仅是 metric**：对纯 `tbrm`/`reval`，`algorithm.kl_ctrl.kl_coef`（`BETA`）主要影响日志里的
  KL 统计；对 `brm`/`lambda_brm`/`rollout_brm`，`kl_coef` 同时进入 value 参数化
  （loss 中仍保留 `kl_coef * kl` 项）；对 `sao_token`，`kl_coef` 是 $\beta$，进入
  value 参数化与 `L_U`（要求为正）
- **`PPO_MINI_BATCH_SIZE` 必须等于 `TRAIN_BATCH_SIZE`**：旧 TBRM 语义是每步一个整批更新
  （`actor_mini_batch_size == train_batch_size`），损失的全局归一化依赖这一点
- TBRM 强制 `algorithm.adv_estimator=none`、`use_kl_in_reward=False`、
  `actor.use_kl_loss=False`、无 LoRA ref-in-actor（启动时有断言检查）
- 本移植未做运行时验证（开发环境无 torch）；首次运行建议先小规模冒烟：

```bash
TRAIN_BATCH_SIZE=8 PPO_MINI_BATCH_SIZE=8 PPO_MICRO_BATCH_SIZE_PER_GPU=2 \
NGPUS_PER_NODE=2 TOTAL_EPOCHS=1 \
bash examples/tbrm_trainer/run.sh
```

## 移植文件清单

| 文件 | 改动 |
| --- | --- |
| `verl/trainer/ppo/v1/tbrm_trainer.py` | 新增：`TBRMPPOTrainer`（`@register_trainer("tbrm")`），ref 统计预计算 + parquet 持久化 + TBRM 训练步 |
| `verl/workers/utils/tbrm_loss.py` | 新增：`tbrm_loss`（按 `ppo_loss` 契约）+ `compute_policy_brm_loss`（与 c0deb75 逐字一致） |
| `verl/workers/engine_workers.py` | `ActorRolloutRefWorker` 新增 `generate_sequences_ref` / `compute_v_s1_lse_ref` |
| `verl/workers/engine/fsdp/transformer_impl.py` | 新增 `calculate_logsumexp` 开关（默认关闭，对非 TBRM 路径零影响） |
| `verl/trainer/config/algorithm.py` | `AlgoConfig` 新增 `ref_infer_k=8` / `ref_infer_overwrite=False` |
| `verl/trainer/config/ppo_trainer.yaml` | algorithm 段新增同名默认值 |
| `verl/trainer/config/tbrm_trainer.yaml` | 新增：TBRM 训练配置（`trainer.v1.trainer_mode=tbrm`） |
| `verl/trainer/main_tbrm.py` | 新增：入口（`python3 -m verl.trainer.main_tbrm`） |
| `examples/tbrm_trainer/run.sh` | 新增：启动脚本（阶段 2：RL 训练；列缺失时兼容单阶段） |
| `examples/tbrm_trainer/run_ref_precompute.sh` | 新增：阶段 1 脚本（仅预计算 ref 统计并写回 parquet，`algorithm.ref_infer_only=True`） |
| `examples/data_preprocess/tbrm_math.py` | 新增：数据预处理 |
| `verl/workers/utils/tbrm_loss.py` + `verl/trainer/ppo/v1/tbrm_trainer.py` | 新增：`tbrm_loss_type=sao_token`（`compute_sao_token_advantages` / `compute_policy_sao_token_loss`，ref 逐 token `ref_logsumexp`，批首 actor `prox_logp`/`tbrm_u_prox`） |
| `examples/tbrm_trainer/run_sao_token_qwenmath.sh` | 新增：Qwen2.5-Math-7B SAO-token 脚本（与 `run_tbrm_qwenmath.sh` 相同参数，仅 `tbrm_loss_type=sao_token`） |
| `examples/tbrm_trainer/run_sao_token.sh` | 新增：同上，仅实验名 `sao-token`、保存目录 `./sao-token`、SwanLab 日志目录 `swanlog_sao-token` |
| `tests/trainer/ppo/test_sao_token_loss_on_cpu.py` | 新增：SAO-token loss 公式/梯度/DIS/DP 归一化的 CPU 单测 |
