# RI-TBRM

TBRM（Trajectory-level Bellman Residual Minimization）/ BRM / REVAL / GRPO 的
verl 实现与实验脚本集合。项目基于 verl V1（engine-worker / TransferQueue）架构，
新增了 critic-free 的 TBRM 训练路径（`verl/trainer/main_tbrm.py`、
`verl/trainer/ppo/v1/tbrm_trainer.py`、`verl/workers/utils/tbrm_loss.py` 等），
并在 `examples/tbrm_trainer/` 下提供了完整的训练、预计算和对比实验脚本。

- 训练脚本目录：`examples/tbrm_trainer/`
- 详细算法/参数说明（TBRM 设计、损失类型、断点续跑、离线/off-policy 模式）：
  `examples/tbrm_trainer/README.md`
- 原始 verl 仓库 README 副本：`README_VERL.md`

本仓库不包含模型权重、训练 checkpoint、`transfer_queue` 缓存，以及超过 GitHub
100 MB 单文件限制的两个超大离线响应缓存（
`examples/tbrm_trainer/train_qwenmath_8.parquet.k4.tbrm_offline_responses.pt` 和
`.k16.tbrm_offline_responses.pt`）。这些文件都可以由脚本重新生成，见下文。

---

## 1. 运行环境：conda 环境 `tbrm`

**所有 Python / CUDA / vLLM / verl 依赖都必须安装在名为 `tbrm` 的 conda 环境中。**
训练脚本默认直接使用当前 `python3`（`VERL_USE_UV=0`），不会创建或使用 `uv` 的
`.venv`。因此每次运行前请先 `conda activate tbrm`，不要设置 `VERL_USE_UV=1`。

原始可运行环境的关键信息：

| 项目 | 版本 / 配置 |
| --- | --- |
| conda 环境 | `tbrm`（`/workspace/anaconda3/envs/tbrm`） |
| Python | 3.12.14 |
| PyTorch | 2.11.0+cu130 |
| torchvision / torchaudio | 0.26.0+cu130 / 2.11.0+cu130 |
| vLLM | 0.24.0 |
| Transformers | 5.9.0 |
| flash-attn | 2.8.3 |
| triton | 3.6.0 |
| numpy / pandas / pyarrow | 2.4.6 / 3.0.3 / 24.0.0 |
| ray | 2.55.1 |
| tensordict | 0.10.0 |
| hydra-core / omegaconf | 1.3.3 / 2.3.1 |
| swanlab / wandb | 0.10.0 / 0.27.2 |
| lm-eval / evalscope | 0.4.13 / 1.11.1 |
| TransferQueue | 0.1.11.dev0（editable，`/workspace/TransferQueue`） |
| verl | 0.10.0.dev0（editable，本仓库根目录） |
| GPU / 驱动 | NVIDIA H100 80GB（4 卡或 8 卡）；驱动 590.48.01 |
| CUDA | torch wheel 为 cu130（CUDA 13.0 runtime）；系统 `/usr/local/cuda` 为 12.9 toolkit（仅用于 JIT / CUDA_HOME 探测） |

完整的 pip 包版本快照保存在仓库根目录的 `requirements-tbrm.txt` 中。

### 1.1 从零创建 `tbrm` 环境

```bash
# 1) 创建 conda 环境（原环境实际解析到 Python 3.12.14）
conda create -y -n tbrm python=3.12
conda activate tbrm

# 2) 安装 PyTorch cu130（得到 2.11.0+cu130）
python -m pip install --upgrade pip
python -m pip install \
    torch==2.11.0 \
    torchvision==0.26.0 \
    torchaudio==2.11.0 \
    --index-url https://download.pytorch.org/whl/cu130

# 3) 安装与 tbrm 环境一致的其余 Python 依赖（含 vllm、flash-attn、transformers、
#    ray、swanlab、lm-eval、evalscope、tensordict 等）
#    注意：在仓库根目录执行
python -m pip install -r requirements-tbrm.txt \
    --extra-index-url https://download.pytorch.org/whl/cu130

# 4) 安装 TransferQueue（原环境中为 /workspace/TransferQueue 的 editable 安装）
git clone https://github.com/Ascend/TransferQueue.git /workspace/TransferQueue
python -m pip install -e /workspace/TransferQueue

# 5) 以 editable 方式安装本仓库中的 verl（不要加依赖，依赖已由上一步安装）
cd /workspace/1        # 或你克隆本仓库后的根目录
python -m pip install --no-deps -e .
```

说明：

- `requirements-tbrm.txt` 包含原环境的精确版本（包括 `vllm==0.24.0`、
  `transformers==5.9.0`、`flash-attn==2.8.3`、`swanlab==0.10.0` 等）。
  如果 `flash-attn` 没有匹配的预编译 wheel 而开始源码编译，请确保系统有可用的
  `nvcc`/CUDA toolkit，或预先安装与 cu130 / torch 2.11 匹配的预编译 wheel。
- 如果环境中已经存在 `tbrm`，只需 `conda activate tbrm`，不需要重建。
- 不要使用 `uv sync` / `uv run` 创建的 `.venv`；不要把依赖装到 base 或其他环境。
- 运行脚本前建议设置（大部分训练脚本内部也会自动设置）：

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="${CUDA_HOME}/bin:${PATH}"
```

### 1.2 验证环境

```bash
conda activate tbrm

python - <<'PY'
import torch
import vllm
import transformers
import flash_attn
import verl
import swanlab

print("python       :", __import__("sys").version.split()[0])
print("torch        :", torch.__version__, "cuda:", torch.version.cuda)
print("cuda avail   :", torch.cuda.is_available(), "count:", torch.cuda.device_count())
print("vllm         :", vllm.__version__)
print("transformers :", transformers.__version__)
print("flash_attn   :", flash_attn.__version__)
print("swanlab      :", swanlab.__version__)
print("verl         :", verl.__file__)
PY
```

预期 torch 输出 `2.11.0+cu130` 且 `cuda avail: True`，verl 指向本仓库的
`verl/__init__.py`。

> 原始机器通过 `/workspace/load_proxy.sh` 为 SwanLab cloud 配置了出网代理。
> 在其他机器上如不需要云端 SwanLab，训练时设置 `SWANLAB_MODE=offline` 即可；
> 如果使用云端，请设置自己的 `SWANLAB_API_KEY` 和代理环境变量，不要依赖原机器路径。

---

## 2. 模型权重与数据

仓库不包含模型权重。脚本默认使用以下**本地目录**（可通过 `MODEL_PATH` 覆盖）：

| 实验组 | 默认 `MODEL_PATH` | 对应 HuggingFace 模型 | 默认 GPU 数 |
| --- | --- | --- | --- |
| qwenmath | `/workspace/models/qwenmath` | Qwen/Qwen2.5-Math-7B | 4 |
| qwen34b | `/workspace/models/Qwen3-4B` | Qwen/Qwen3-4B | 8 |
| qwen38b | `/workspace/models/Qwen3-8B` | Qwen/Qwen3-8B | 8 |

请自行下载权重到上述目录（或任意目录并导出 `MODEL_PATH=/your/path`）。
脚本默认导出 `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1`，
所以训练时请传入本地模型目录。

### 2.1 仓库内已包含的训练数据

`examples/tbrm_trainer/` 下包含处理好的 parquet 数据（每份 17,917 条，来自
DAPO-Math-17k / DeepScaleR，且已包含预计算好的
`tbrm_ref_reward_mean` / `tbrm_ref_v_s1_lse_mean` 两列）：

- `train_qwenmath_8.parquet`、`train_qwenmath_16.parquet`（Qwen2.5-Math-7B 对比实验）
- `train_qwen34b_4.parquet`（Qwen3-4B）
- `train_qwen38b_2.parquet`（Qwen3-8B）
- `train_qwenmath_8.parquet.tbrm_ref_stats.pt`：参考统计断点续跑 sidecar
- `old/train_qwenmath_8.parquet`、`train_qwenmath_8 copy.parquet`：历史备份

> 因为 parquet 中已经有 `tbrm_ref_*` 列，直接用训练脚本会**跳过预计算阶段**，
> 直接开始 RL 训练。若要强制重算参考统计，请运行对应的
> `run_ref_precompute_*.sh`（会强制覆盖）或在训练脚本中设置
> `REF_INFER_OVERWRITE=True`。注意预计算会**原地修改 parquet**，建议先备份。

验证集默认路径为 `/workspace/test.parquet`（30 条 AIME 2024，verl 格式），
仓库未包含该文件；请自行准备并通过 `TEST_FILE` 指定，或用下述预处理脚本生成。

### 2.2 从 HuggingFace 重新生成数据（可选）

```bash
conda activate tbrm
cd /workspace/1

python3 examples/data_preprocess/tbrm_math.py \
    --hf_repo_id agentica-org/DeepScaleR-Preview-Dataset \
    --split train \
    --system_prompt qwen-math \
    --output_path /workspace/train.parquet \
    --shuffle

python3 examples/data_preprocess/tbrm_math.py \
    --hf_repo_id agentica-org/DeepScaleR-Preview-Dataset \
    --split test \
    --system_prompt qwen-math \
    --output_path /workspace/test.parquet
```

该脚本生成 verl 所需的 `prompt`（messages 列表）、`reward_model`
（`ground_truth` + `style`）和可选 `data_source` 列。

---

## 3. 训练

所有命令都在**仓库根目录**执行，并确保已经 `conda activate tbrm`：

```bash
source /workspace/anaconda3/etc/profile.d/conda.sh   # 或你机器上的 conda 初始化
conda activate tbrm
cd /workspace/1                                      # 或你克隆本仓库的目录
```

### 3.1 推荐流程：两阶段训练（以 Qwen2.5-Math-7B 为例）

阶段 1（可选，仓库内 parquet 已包含参考统计列，可直接跳过）：

```bash
# 强制重新计算 train_qwenmath_8.parquet 的参考统计并写回 parquet。
# OFFLINE_SAVE_RESPONSES=False 表示只算 ref 统计，不保存超大离线响应缓存。
TRAIN_FILE="$PWD/examples/tbrm_trainer/train_qwenmath_8.parquet" \
REF_INFER_K=8 \
NGPUS_PER_NODE=4 \
OFFLINE_SAVE_RESPONSES=False \
bash examples/tbrm_trainer/run_ref_precompute_qwenmath.sh
```

阶段 2（RL 训练；检测到 parquet 中已有 `tbrm_ref_*` 列会直接开始训练）：

```bash
# TBRM 损失
bash examples/tbrm_trainer/run_tbrm_qwenmath.sh

# SAO-token 损失（L_PPO + L_U，相同超参，只改 actor.tbrm_loss_type=sao_token）
bash examples/tbrm_trainer/run_sao_token_qwenmath.sh

# 其它对比损失（相同超参，只改 actor.tbrm_loss_type）
bash examples/tbrm_trainer/run_brm_qwenmath.sh
bash examples/tbrm_trainer/run_reval_qwenmath.sh
bash examples/tbrm_trainer/run_grpo_qwenmath.sh
bash examples/tbrm_trainer/run_lambda_brm_qwenmath.sh
bash examples/tbrm_trainer/run_rollout_brm_qwenmath.sh
bash examples/tbrm_trainer/run_offline_qwenmath.sh        # k=16 离线固定数据
bash examples/tbrm_trainer/run_offline_qwenmath_k4.sh     # k=4 离线固定数据
bash examples/tbrm_trainer/run_offpolicy_qwenmath.sh      # 每步刷新前向的 off-policy
```

阶段 1 的 `run_ref_precompute_qwenmath.sh` 默认 `TRAIN_FILE` 是
`train_qwenmath_16.parquet`、`REF_INFER_K=16`；如果改为 `train_qwenmath_8.parquet`
请像上面示例一样同时设置 `TRAIN_FILE` 和 `REF_INFER_K=8`。

### 3.2 Qwen3-4B / Qwen3-8B 对比实验

```bash
# Qwen3-4B（默认 8 GPU，400 steps，train_qwen34b_4.parquet，REF_INFER_K=4）
bash examples/tbrm_trainer/run_ref_precompute_qwen34b.sh   # 可选：仓库 parquet 已有列
bash examples/tbrm_trainer/run_tbrm_qwen34b.sh
bash examples/tbrm_trainer/run_reval_qwen34b.sh
bash examples/tbrm_trainer/run_brm_qwen34b.sh
bash examples/tbrm_trainer/run_grpo_qwen34b.sh
bash examples/tbrm_trainer/run_offline_qwen34b.sh

# Qwen3-8B（默认 8 GPU，400 steps，train_qwen38b_2.parquet，REF_INFER_K=2）
bash examples/tbrm_trainer/run_ref_precompute_qwen38b.sh  # 可选：仓库 parquet 已有列
bash examples/tbrm_trainer/run_tbrm_qwen38b.sh
bash examples/tbrm_trainer/run_reval_qwen38b.sh
bash examples/tbrm_trainer/run_brm_qwen38b.sh
bash examples/tbrm_trainer/run_grpo_qwen38b.sh
```

### 3.3 常用覆盖参数

所有训练脚本都支持用环境变量覆盖默认值，例如：

```bash
MODEL_PATH=/path/to/Qwen2.5-Math-7B \
TRAIN_FILE=/path/to/train.parquet \
TEST_FILE=/path/to/test.parquet \
NGPUS_PER_NODE=4 \
SEED=3407 \
TRAIN_BATCH_SIZE=128 \
PPO_MINI_BATCH_SIZE=128 \
ACTOR_LR=2e-6 \
BETA=0.002 \
REF_INFER_K=8 \
ROLLOUT_N=4 \
TOTAL_STEPS=800 \
SAVE_DIR=./TBRM_qwenmath_n4_seed3407 \
SWANLAB_MODE=offline \
bash examples/tbrm_trainer/run_tbrm_qwenmath.sh
```

其他全局环境变量：`DEVICE=gpu|npu`、`INFER_BACKEND=vllm|sglang`、
`VERL_USE_UV=0`、`SWANLAB_API_KEY`、`SWANLAB_LOG_DIR`、`HYDRA_FULL_ERROR=1` 等。
脚本末尾的 `"$@"` 会把额外参数直接透传给 `python3 -m verl.trainer.main_tbrm`，
例如：

```bash
bash examples/tbrm_trainer/run_tbrm_qwenmath.sh trainer.total_training_steps=50
```

### 3.4 批量/调度脚本（仓库根目录）

- `run_seed_all.sh`、`run_seed1234_all.sh`：依次运行 BRM / REVAL / TBRM 三个
  Qwen2.5-Math-7B 实验（`SEED=3407` 或 `1234`，4 GPU）。
- `run_lambda_brm_all.sh`：依次运行 lambda=1.5 和 lambda=0.5 的 Lambda-BRM。
- `run_tbrm_in_5h.sh`、`run_tbrm_qwen38b_in_1h.sh`、
  `run_offline_qwen34b_in_6h.sh`、`run_offpolicy_qwenmath_in_6h.sh`、
  `run_reval_qwenmath_in_8h.sh`：定时启动包装脚本（内部会 `source conda` 并
  `conda activate tbrm`；按需修改 `/workspace/1` 和 conda 路径）。
- 单卡/多卡运行所需的 NCCL 环境变量（如 `/dev/shm` 很小的容器里
  `NCCL_SHM_DISABLE=1`、`NCCL_CUMEM_ENABLE=1`）已在各训练脚本内部处理。

### 3.5 重要约定

- 旧 TBRM 单整批更新语义要求 `PPO_MINI_BATCH_SIZE == TRAIN_BATCH_SIZE`；
  不要只改其中一个。
- TBRM 默认强制 `algorithm.adv_estimator=none`、无 critic、无 GAE/advantage、
  `use_kl_in_reward=False`、`actor.use_kl_loss=False`；对 `tbrm`/`reval`，KL 只作为
  metric 记录，不进入损失；对 `brm`/`lambda_brm`/`rollout_brm`，`kl_coef` 同时进入
  value 参数化。
- `REF_INFER_BACKEND=rollout`（默认）要求预计算从初始权重运行；断点续训后补算
  统计请改用 `REF_INFER_BACKEND=hf`，或从头运行阶段 1。
- TBRM/BRM/REVAL/Lambda-BRM/GRPO 对比实验默认会通过 SwanLab 记录（脚本中保留
  了原始使用的默认 key）；公开复现时建议设置 `SWANLAB_MODE=offline` 或使用自己的
  `SWANLAB_API_KEY`，并注意不要把你自己的密钥提交到仓库。
- 训练产生的 checkpoint / 权重目录（`BRM*`、`TBRM*`、`REVAL*`、`GRPO*`、
  `LambdaBRM*`、`OffPolicy*`、`checkpoints/` 等）不在仓库中；它们包含
  `actor/`、`hf_model/`、`transfer_queue/`，体积从数十 GB 到上百 GB。
- 离线模式 `.offline_responses.pt` 缓存大于 GitHub 单文件限制，未提交；需要时
  用 `run_ref_precompute_qwenmath.sh`（`OFFLINE_SAVE_RESPONSES=True`）或
  `run_offline_qwenmath*.sh` 重新生成到 `examples/tbrm_trainer/` 下。

---

## 4. 评测

仓库包含以下评测脚本（评测同样在 `tbrm` 环境中运行，依赖 `lm-eval`、
`evalscope`、`math-verify`、`vllm` 等，均已装在 `tbrm` 中）：

- `eval_benchmarks.sh <model_path> <output_dir>`：用 `lm-eval` 评测 AIME 2024/2025、
  MATH-500、GPQA Diamond、Minerva Math 500。
- `eval_both_models.sh`：对 Qwen3-4B 与 qwenmath 批量评测并汇总。
- `custom_eval.py`：用 vLLM 生成 + math-verify 打分评测 AMC / Olympiad Bench 等。
- `run_eval_all.py`：批量评测入口。

评测模型路径默认指向原机器的 `/workspace/models/...` 或
`/workspace/1/<run>/global_step_*/hf_model`，在其他机器上请通过参数或环境变量修改。

示例：

```bash
conda activate tbrm
bash eval_benchmarks.sh /path/to/hf_model /workspace/1/eval_results/my_eval
python custom_eval.py --model_path /path/to/hf_model --benchmarks amc olympiad \
    --output_dir /workspace/1/eval_results/my_eval
```

### 4.1 统一评测脚本、数据集与汇总结果

本轮 `seed42 / seed1234 / seed3407` 全量评测所用代码和文件也保存在仓库中：

- 统一评测脚本（AIME24/25 val 协议 + AMC23 / MATH500 / MinervaMath / OlympiadBench 4 个
  pass@1 benchmark）：`eval_results/run_eval_full.py`
- 最早的 AIME-only val 评测脚本：
  `eval_results/REVAL_qwenmath_n4_seed3407_step780/run_eval_val_protocol.py`
- 批量运行脚本：
  - `eval_results/run_val_all_seed3407.sh`：seed3407 各运行的 AIME 评测
  - `eval_results/run_full_eval_all.sh`：seed42 / seed1234 / seed3407 全量评测
  - `eval_results/run_extra_brm_candidates.sh`：seed42 BRM 其他候选权重评测
- 评测数据集：
  - AIME2024：`eval_results/aime24_test.parquet`（原路径 `/workspace/test.parquet`）
  - AIME2025：`eval_results/REVAL_qwenmath_n4_seed3407_step780/aime25_test.parquet`
  - AMC23 / MATH500 / MinervaMath / OlympiadBench：
    `eval_results/pass1_benchmarks_trainprompt.parquet`（由
    `/workspace/TBRM_official_eval/eval_data_aligned/*_trainprompt.parquet` 合并）
- 汇总结果：
  - `eval_results/latest_results_summary.csv` / `.json`
  - `eval_results/complete_results_mean.csv` / `.json`
  - `eval_results/brm_candidates_mean.csv` / `.json`
- 各模型 checkpoint 的详细评测结果（`*_results.json`、`pass1_details.jsonl`、日志等）
  保存在 `eval_results/<run>_step<step>/` 下；`hf_model/model.safetensors` 权重不包含在仓库中。

评测结果 JSON / 日志 / 图表还保留在 `eval_results/`、`plots_all_runs/`、
`logs/`、`outputs/` 和 `swanlog*` 目录中。

---

## 5. 目录结构

```
.
├── verl/                         # verl 源码（含 TBRM / offpolicy / offline trainer 改动）
│   ├── trainer/main_tbrm.py
│   ├── trainer/ppo/v1/tbrm_trainer.py
│   ├── trainer/ppo/v1/offpolicy_trainer.py
│   ├── trainer/ppo/v1/offline_trainer.py
│   ├── trainer/config/tbrm_trainer.yaml
│   └── workers/utils/tbrm_loss.py
├── examples/
│   ├── data_preprocess/tbrm_math.py
│   └── tbrm_trainer/             # 所有训练脚本 + parquet 训练数据 + 详细说明 README
├── scripts/                      # verl 工具脚本
├── tests/                        # verl 单元测试
├── docs/                         # verl 文档
├── docker/                       # 容器配置
├── eval_results/                 # 评测结果（不含权重）
├── plots_all_runs/               # 训练曲线图
├── logs/                         # 实验训练日志
├── outputs/                      # hydra 配置与日志输出
├── swanlog*                      # SwanLab 本地日志
├── requirements-tbrm.txt         # tbrm 环境 pip 精确版本快照
├── run_seed_all.sh / run_seed1234_all.sh / run_lambda_brm_all.sh
├── eval_benchmarks.sh / eval_both_models.sh / custom_eval.py / run_eval_all.py
├── README_VERL.md                # 原始 verl README 备份
└── README.md                     # 本文件
```
