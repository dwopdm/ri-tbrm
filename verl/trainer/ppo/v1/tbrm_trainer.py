# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
TBRM (Trajectory-level Bellman Residual Minimization) trainer for the V1 architecture.

Ported from ``verl/tbrm`` (commit c0deb75) and adapted to the V1 engine-worker /
TransferQueue architecture.

TBRM is a critic-free RL objective: the policy's ``v_s1_lse`` (logsumexp over the
vocab of the logits predicting the first response token) is regressed onto the
trajectory-level reward. There is no critic, no GAE/advantage and no old-log-prob
computation; the KL against the reference policy is kept as a *metric only*.

The ported change (c0deb75): the reference-policy statistics
(``traj_level_rewards_ref``, ``v_s1_lse_ref``) are PRECOMPUTED over the whole
dataset (``algorithm.ref_infer_k`` samples per prompt from the reference policy)
BEFORE training starts and persisted as extra float32 columns in the training
parquet files (``tbrm_ref_reward_mean`` / ``tbrm_ref_v_s1_lse_mean``), instead of
being estimated on-the-fly during training. On subsequent runs the columns are
detected and the precompute is skipped entirely (unless
``algorithm.ref_infer_overwrite=true``).

``actor_rollout_ref.actor.tbrm_loss_type=rollout_brm`` selects an alternative,
fully on-policy value parameterization:

    value = kl_coef * (v_s1_lse - v_s1_lse_at_first_rollout) + first_rollout_reward_mean

The first time a prompt is rolled out (n GRPO samples), its reward mean and the
actor's rollout-time ``v_s1_lse`` are captured and written to the training
parquet as ``tbrm_rollout_reward_mean`` / ``tbrm_rollout_v_s1_lse``. Both are
immutable afterwards: later occurrences reuse the stored anchor and only the
current ``v_s1_lse`` moves. This mode skips the initial-policy precompute.
"""

import asyncio
import glob
import logging
import os
import uuid
from functools import partial

import numpy as np
import pandas as pd
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict
from transfer_queue import KVBatchMeta

from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.fs import copy_to_local
from verl.utils.metric import reduce_metrics
from verl.utils.offline_data import (
    build_stable_prompt_keys,
    encode_chat_prompt,
    load_offline_ref_logprobs,
    load_offline_responses,
    mark_offline_ref_logprobs_complete,
    offline_responses_path,
    save_offline_responses,
)
from verl.utils.offline_data import (
    to_python as _to_python,
)
from verl.utils.py_functional import rename_dict
from verl.workers.utils.padding import response_from_nested, response_to_nested
from verl.workers.utils.tbrm_loss import compute_sao_token_advantages, tbrm_loss

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

# Extra parquet columns carrying the precomputed per-prompt reference statistics.
TBRM_REF_REWARD_COLUMN = "tbrm_ref_reward_mean"
TBRM_REF_V_S1_LSE_COLUMN = "tbrm_ref_v_s1_lse_mean"

# Extra parquet columns carrying the immutable first-rollout value anchor used
# by ``tbrm_loss_type=rollout_brm``:
#   value = kl_coef * (v_s1_lse - v_s1_lse_at_first_rollout) + reward_mean_at_first_rollout
# Both columns are written the first time a prompt is rolled out and are never
# updated afterwards.
TBRM_ROLLOUT_REWARD_COLUMN = "tbrm_rollout_reward_mean"
TBRM_ROLLOUT_V_S1_LSE_COLUMN = "tbrm_rollout_v_s1_lse"

# Host-memory chunk bounds for the reference precompute (the reward workers and
# the ref engine micro-batch internally, so these only bound per-call payloads):
# reward-manager rows per call, unique prompts per v_s1_lse forward call, and
# (prompt, response) pairs per ref-logprob forward call.
REF_REWARD_CHUNK_SIZE = 512
REF_V_S1_CHUNK_SIZE = 4096
REF_LOGPROB_CHUNK_SIZE = 2048


def _as_nested(rows: list[list]) -> torch.Tensor:
    """Jagged nested tensor from variable-length python rows."""
    return torch.nested.as_nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)


def _column_to_float32(value) -> torch.Tensor:
    """Convert a dataset column (np object array / NonTensorStack / tensor) to a float32 tensor."""
    if isinstance(value, torch.Tensor):
        return value.to(torch.float32)
    return torch.from_numpy(np.asarray(list(value), dtype=np.float32))


@register_trainer("tbrm")
class TBRMPPOTrainer(PPOTrainerSync):
    """TBRM trainer: critic-free Bellman residual minimization with precomputed reference statistics.

    Select via ``trainer.v1.trainer_mode=tbrm`` (the entry point is
    ``verl.trainer.main_tbrm``). Requires ``algorithm.adv_estimator=none``,
    a dedicated reference policy (no LoRA ref-in-actor) and a rule-based or
    model-based reward configured through the standard reward config.
    """

    def __init__(self, config: DictConfig):
        assert config.algorithm.adv_estimator == "none", (
            "TBRM requires algorithm.adv_estimator=none (critic-free objective)"
        )
        assert not config.algorithm.get("use_kl_in_reward", False), (
            "TBRM does not support algorithm.use_kl_in_reward (KL is a metric only)"
        )
        assert not config.actor_rollout_ref.actor.get("use_kl_loss", False), (
            "TBRM does not support actor_rollout_ref.actor.use_kl_loss (KL is a metric only)"
        )
        lora_rank = config.actor_rollout_ref.model.get("lora", {}).get("rank", 0)
        if lora_rank <= 0:
            lora_rank = config.actor_rollout_ref.model.get("lora_rank", 0)
        assert lora_rank <= 0 and config.actor_rollout_ref.model.get("lora_adapter_path") is None, (
            "TBRM requires a dedicated reference policy worker (LoRA ref-in-actor is not supported)"
        )
        if str(config.actor_rollout_ref.actor.get("tbrm_loss_type", "brm")) == "sao_token":
            assert float(config.algorithm.kl_ctrl.kl_coef) > 0, (
                "SAO-token requires a positive algorithm.kl_ctrl.kl_coef (beta)"
            )
        super().__init__(config)
        # TBRM is critic-free; force the reference policy worker even though
        # need_reference_policy() is False (KL is a metric only, not a loss term).
        self.use_critic = False
        self.use_reference_policy = True
        self._ref_dataset_cache: dict[tuple[str, str], tuple[float, float]] | None = None
        self._ref_stats_in_dataset = False
        # rollout_brm mode: immutable per-prompt anchor (reward_mean, v_s1_lse at
        # the first on-policy rollout) plus the in-memory parquet frames it is
        # persisted into.
        self._rollout_value_anchor_cache: dict[tuple[str, str], tuple[float, float]] | None = None
        self._rollout_anchor_frames: list[dict] = []
        # set in on_init_end (the dataset is built during init())
        self._has_data_source = False

    def _init_resource_pool_mgr(self):
        super()._init_resource_pool_mgr()
        # The offline algorithm may disable use_reference_policy when the reference
        # log-probs are already cached in the response sidecar, so no ref worker is
        # built at all (see OfflineTBRMPPOTrainer). Otherwise, TBRM needs the
        # reference policy worker, but need_reference_policy() is False (KL is a
        # metric only): force the ActorRolloutRef role so that PPOTrainer._setup
        # builds the colocated ref worker group.
        if not self.use_reference_policy:
            return
        from verl.workers.engine_workers import ActorRolloutRefWorker

        self.role_worker_mapping.pop(Role.ActorRollout, None)
        self.mapping.pop(Role.ActorRollout, None)
        self.role_worker_mapping[Role.ActorRolloutRef] = ray.remote(ActorRolloutRefWorker)
        self.mapping[Role.ActorRolloutRef] = "global_pool"
        if self.resource_pool_manager is not None:
            self.resource_pool_manager.mapping.pop(Role.ActorRollout, None)
            self.resource_pool_manager.mapping[Role.ActorRolloutRef] = "global_pool"

    def on_init_end(self):
        # sync-mode weight update (push the loaded checkpoint to the rollout replicas)
        super().on_init_end()
        # data_source is optional in the dataset; the stable prompt key degrades
        # gracefully when the column is absent.
        self._has_data_source = "data_source" in self.train_dataset.dataframe.column_names
        # TBRM replaces the default PPO loss on the actor worker.
        actor_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.actor)
        self.actor_rollout_wg.set_loss_fn(partial(tbrm_loss, config=actor_config))
        if self._uses_rollout_value_anchor():
            # rollout_brm: no initial-policy precompute. The per-prompt value
            # anchor is captured lazily on the prompt's first on-policy rollout
            # and persisted into the training parquet.
            self._ref_stats_in_dataset = False
            self._rollout_value_anchor_cache = self._load_rollout_value_anchor_cache()
            logger.info(
                "TBRM rollout_brm: loaded immutable value anchors for "
                f"{len(self._rollout_value_anchor_cache)} unique prompts from the dataset; "
                "missing prompts will be anchored on their first rollout"
            )
            return
        self._rollout_value_anchor_cache = None
        # The ported change: precompute per-prompt reference statistics
        # (traj_level_rewards_ref / v_s1_lse_ref) with k reference samples BEFORE
        # training and persist them as extra columns in the training parquet files.
        if self._should_build_ref_cache():
            self._build_ref_dataset_cache()
            self._ref_stats_in_dataset = False
        else:
            self._ref_stats_in_dataset = True
            logger.info("TBRM: reference statistics found in the dataset columns; skipping the precompute")

    def _uses_rollout_value_anchor(self) -> bool:
        """Whether the actor loss uses the first-rollout value anchor.

        Selected with ``actor_rollout_ref.actor.tbrm_loss_type=rollout_brm``.
        This mode replaces the initial-policy reference statistics with an
        immutable per-prompt anchor captured at the prompt's first on-policy
        rollout (reward mean over the n GRPO samples + actor v_s1_lse).
        """
        loss_type = str(self.config.actor_rollout_ref.actor.get("tbrm_loss_type", "brm"))
        return loss_type == "rollout_brm"

    def _uses_sao_token_loss(self) -> bool:
        """Whether the actor loss is the SAO-token loss (``tbrm_loss_type=sao_token``).

        SAO-token needs per-token reference log-partitions (``ref_logsumexp``)
        and the batch-start actor log-probs / log-partitions (``prox_logp`` /
        ``tbrm_u_prox``) to build suffix advantages before the actor update.
        """
        loss_type = str(self.config.actor_rollout_ref.actor.get("tbrm_loss_type", "brm"))
        return loss_type == "sao_token"

    def _should_build_ref_cache(self) -> bool:
        """Whether ``on_init_end`` must (re)run the reference precompute.

        The offline trainer overrides this to also trigger when the cached
        reference log-probs are missing from the response sidecar.
        """
        return bool(self.config.algorithm.get("ref_infer_overwrite", False)) or not self._dataset_has_ref_stats()

    def fit(self, agent_loop_manager) -> None:
        """Stage-2 entry: with ``algorithm.ref_infer_only=True`` this run stops after
        the reference precompute (the columns are persisted in ``on_init_end``),
        so a separate training run can pick them up (stage 2)."""
        if self.config.algorithm.get("ref_infer_only", False):
            logger.info("TBRM: algorithm.ref_infer_only=True — reference precompute done; skipping RL training")
            return
        super().fit(agent_loop_manager)

    # ------------------------------ reference precompute ------------------------------

    @staticmethod
    def _expand_data_files(train_files) -> list[str]:
        """Expand (glob) the configured training parquet files."""
        if isinstance(train_files, str):
            train_files = [train_files]
        files = []
        for path in train_files:
            if any(ch in path for ch in "*?["):
                matched = sorted(glob.glob(path))
                files.extend(matched if matched else [path])
            else:
                files.append(path)
        return files

    def _dataset_has_ref_stats(self) -> bool:
        """Check whether the training parquet files already carry the reference-stat columns."""
        data_files = self._expand_data_files(self.config.data.train_files)
        if not data_files:
            return False
        try:
            first = pd.read_parquet(
                copy_to_local(data_files[0]), columns=[TBRM_REF_REWARD_COLUMN, TBRM_REF_V_S1_LSE_COLUMN]
            )
        except Exception:
            return False
        return not first[TBRM_REF_REWARD_COLUMN].isna().all() and not first[TBRM_REF_V_S1_LSE_COLUMN].isna().all()

    def _build_ref_dataset_cache(self):
        """Precompute per-prompt reference statistics over the whole training dataset.

        For every unique prompt: sample ``algorithm.ref_infer_k`` responses from
        the reference policy, score them with the reward manager and compute
        ``v_s1_lse`` under the reference policy, then store the per-prompt means.
        The pipeline runs in three phases over the FULL dataset (iterating the
        dataloader instead would silently drop its ``drop_last=True`` tail rows):

        1. generation — ``algorithm.ref_infer_backend`` picks the backend:
           ``rollout`` (default) fans the requests out to the colocated
           vLLM/SGLang rollout replicas (continuous batching + prompt prefix
           caching across the k samples, saturating every GPU); ``hf`` falls
           back to HF ``generate`` on the FSDP ref worker. The rollout engine
           holds the actor's initial weights at this point (no update has
           happened yet), which is exactly the TBRM reference semantics.
        2. rewards — chunked rule-based scoring through the reward manager.
        3. ``v_s1_lse`` — ONE prompt-only forward per unique prompt: the logits
           predicting the first response token are produced at the LAST prompt
           position and causal attention makes them independent of the sampled
           response. So the forward needs only the prompt (<= max_prompt_length
           tokens instead of prompt+response) and runs once per unique prompt
           instead of once per sample (the k per-prompt values were identical).

        Interrupted runs resume instead of restarting: after every completed
        work unit (generation+scoring wave, v_s1_lse forward chunk) the
        accumulated per-prompt statistics are checkpointed into a sidecar file
        (``<train_file>.tbrm_ref_stats.pt``, keyed by the stable prompt key). A
        re-run skips every prompt that already has complete rewards and
        v_s1_lse, and only recomputes the missing parts (e.g. an earlier run
        crashed mid-pipeline, or ref_infer_k was raised). On success the parquet
        columns are written as before; the sidecar is kept for future re-runs.
        """
        ref_infer_k = self.config.algorithm.get("ref_infer_k", 8)
        assert ref_infer_k >= 1, "algorithm.ref_infer_k must be >= 1"
        eos_token_id = self.tokenizer.eos_token_id
        pad_token_id = self.tokenizer.pad_token_id
        assert eos_token_id is not None and pad_token_id is not None, (
            "TBRM reference precompute requires tokenizer eos_token_id/pad_token_id"
        )
        backend = str(self.config.algorithm.get("ref_infer_backend", "rollout")).lower()
        assert backend in ("rollout", "hf"), (
            f"algorithm.ref_infer_backend must be 'rollout' or 'hf', got {backend!r}"
        )
        if backend == "rollout" and self.global_steps > 0:
            raise RuntimeError(
                "TBRM: the rollout-engine reference precompute requires the actor's INITIAL weights "
                "(global_steps == 0), but this run resumed from a checkpoint, so the rollout engine "
                "holds trained weights. Re-run the precompute from scratch (e.g. "
                "examples/tbrm_trainer/run_ref_precompute.sh) or set algorithm.ref_infer_backend=hf."
            )
        dp_size = self.resource_pool_manager.get_n_gpus()
        ref_infer_only = bool(self.config.algorithm.get("ref_infer_only", False))
        # Offline algorithm: additionally persist the sampled responses (not just
        # their reward mean) so training can replay a fixed trajectory dataset.
        save_responses = bool(self.config.algorithm.get("offline_save_responses", False))
        # Cache the reference log-probs of the stored response tokens so offline
        # training can read ref_log_prob from the sidecar and skip the ref model.
        save_ref_logprobs = save_responses and bool(
            self.config.algorithm.get("offline_save_ref_logprobs", True)
        )
        # Only the vLLM server is known to return the sampled-token log-probs in the
        # token-in/token-out path; other rollout engines fall back to the FSDP ref
        # worker backfill below.
        rollout_name = str(self.config.actor_rollout_ref.rollout.get("name", "")).lower()
        use_rollout_logprobs = save_ref_logprobs and backend == "rollout" and rollout_name == "vllm"
        offline_path = self._offline_responses_path() if save_responses else None
        offline_responses = load_offline_responses(offline_path) if save_responses else {}
        offline_ref_logprobs = load_offline_ref_logprobs(offline_path) if save_ref_logprobs else {}
        if save_responses and offline_responses:
            logger.info(
                f"TBRM: loaded {len(offline_responses)} prompts with saved offline responses "
                f"({len(offline_ref_logprobs)} with cached ref logprobs) from {offline_path}"
            )

        # Resume state: key -> [reward_sum, reward_count, v_s1_lse | None].
        sidecar_path = self._ref_stats_sidecar_path()
        stats = self._load_ref_stats_sidecar(sidecar_path)
        records = self._collect_dataset_records()
        logger.info(
            f"TBRM: precomputing reference statistics over the dataset "
            f"(unique prompts={len(records)}, ref_infer_k={ref_infer_k}, backend={backend}, dp_size={dp_size}) ..."
        )
        prompt_ids = [encode_chat_prompt(self.tokenizer, rec["raw_prompt"]) for rec in records]
        for ids in prompt_ids:
            assert ids and isinstance(ids[0], int), "TBRM: prompt tokenization did not produce token ids"

        def _count(i: int) -> int:
            entry = stats.get(records[i]["key"])
            return int(entry[1]) if entry else 0

        def _v_s1(i: int):
            entry = stats.get(records[i]["key"])
            return entry[2] if entry else None

        def _has_responses(i: int) -> bool:
            return records[i]["key"] in offline_responses

        def _prompt_complete(i: int) -> bool:
            # Offline: the response sidecar is the source of truth (it is saved
            # together with the stats sidecar every wave). Online: complete when
            # all k reference rewards were scored.
            if save_responses:
                return _has_responses(i)
            return _count(i) == ref_infer_k

        def _needs_v_s1(i: int) -> bool:
            if save_responses:
                return records[i]["key"] in stats and _v_s1(i) is None
            return _count(i) == ref_infer_k and _v_s1(i) is None

        need_gen = [i for i in range(len(records)) if not _prompt_complete(i)]
        need_v_s1 = [i for i in range(len(records)) if _needs_v_s1(i)]
        logger.info(
            f"TBRM: resume state — {len(records) - len(need_gen)}/{len(records)} prompts already scored, "
            f"{len(records) - len(need_v_s1)}/{len(records)} have v_s1_lse"
        )

        # The FSDP ref forward (v_s1_lse, and HF generation for the "hf" backend)
        # is colocated with the vLLM/SGLang rollout servers, which pin
        # ``gpu_memory_utilization`` of every GPU. Sleep the replicas whenever the
        # generation phase does not need them so the ref forward gets the full
        # card. NOTE: vLLM sleep only takes effect with rollout.free_cache_engine
        # set (the stage-1 precompute script enables it); with it off (training
        # default) the sleep is a no-op and the colocated memory split is
        # unchanged. A combined run (not ref_infer_only) re-syncs weights through
        # update_weights afterwards — a bare wake_up cannot restore weights after
        # a vLLM level-2 sleep discards them.
        replicas_asleep = False
        try:
            # 1+2. generation + reward scoring, wave by wave. Every completed
            # wave is checkpointed into the sidecar file, so an interrupted run
            # resumes instead of restarting from scratch.
            if backend == "rollout":
                wave_size = max(1, int(self.config.algorithm.get("ref_infer_wave_prompts", 2048)))
            else:
                wave_size = max(1, int(self.config.algorithm.get("ref_infer_hf_chunk_prompts", 128)))
            for wave_start in range(0, len(need_gen), wave_size):
                wave = need_gen[wave_start : wave_start + wave_size]
                wave_prompt_ids = [prompt_ids[i] for i in wave]
                wave_records = [records[i] for i in wave]
                wave_valid_logprobs = None
                if save_responses:
                    # Offline: collect exactly k VALID responses per prompt
                    # (invalid ones are discarded and re-sampled).
                    if backend == "hf" and not replicas_asleep:
                        self.checkpoint_manager.sleep_replicas()
                        replicas_asleep = True
                    wave_valid, wave_valid_logprobs = self._ref_generate_offline_wave(
                        wave_prompt_ids,
                        ref_infer_k,
                        backend,
                        dp_size,
                        eos_token_id,
                        pad_token_id,
                        request_id_offset=wave[0],
                        request_logprobs=use_rollout_logprobs,
                    )
                    responses = [resp for group in wave_valid for resp in group]
                else:
                    if backend == "rollout":
                        responses = self._ref_generate_rollout(
                            wave_prompt_ids, ref_infer_k, request_id_offset=wave[0]
                        )
                    else:
                        if not replicas_asleep:
                            self.checkpoint_manager.sleep_replicas()
                            replicas_asleep = True
                        responses = self._ref_generate_hf(
                            wave_prompt_ids, ref_infer_k, dp_size, eos_token_id, pad_token_id
                        )
                wave_rewards = self._ref_score_rewards(wave_records, wave_prompt_ids, responses, pad_token_id)
                flat_logprobs = (
                    [lp for group in wave_valid_logprobs for lp in group]
                    if wave_valid_logprobs is not None
                    else None
                )
                for j, record in enumerate(wave_records):
                    # Overwrite any partial entry (crashed mid-wave) with fresh,
                    # complete statistics for this prompt. _ref_score_rewards
                    # returns one flat reward per sample in (prompt * k) order.
                    sample_rewards = wave_rewards[j * ref_infer_k : (j + 1) * ref_infer_k]
                    stats[record["key"]] = [float(sum(sample_rewards)), ref_infer_k, None]
                    if save_responses:
                        offline_responses[record["key"]] = [
                            list(resp) for resp in responses[j * ref_infer_k : (j + 1) * ref_infer_k]
                        ]
                        if flat_logprobs is not None:
                            offline_ref_logprobs[record["key"]] = [
                                torch.tensor(lp, dtype=torch.float32)
                                for lp in flat_logprobs[j * ref_infer_k : (j + 1) * ref_infer_k]
                            ]
                self._save_ref_stats_sidecar(sidecar_path, stats)
                if save_responses:
                    save_offline_responses(
                        offline_path,
                        offline_responses,
                        ref_infer_k,
                        ref_logprobs=offline_ref_logprobs if save_ref_logprobs else None,
                    )
                logger.info(
                    f"TBRM: reference generation+scoring wave done "
                    f"({min(wave_start + wave_size, len(need_gen))}/{len(need_gen)} prompts this run)"
                )

            # Re-evaluate after the waves: prompts that just gained complete
            # rewards (the whole fresh-run case) now need their v_s1_lse.
            need_v_s1 = [i for i in range(len(records)) if _needs_v_s1(i)]
            # Prompts whose responses were already cached (e.g. an older sidecar
            # written before ref-logprob caching) still need their ref logprobs.
            need_ref_logprobs = (
                [
                    i
                    for i in range(len(records))
                    if records[i]["key"] in offline_responses and records[i]["key"] not in offline_ref_logprobs
                ]
                if save_ref_logprobs
                else []
            )

            # The FSDP ref forward below needs the full GPU: sleep the rollout
            # replicas once for both the ref-logprob backfill and v_s1_lse.
            if (need_v_s1 or need_ref_logprobs) and backend == "rollout" and not replicas_asleep:
                logger.info("TBRM: generation finished; sleeping the rollout replicas to free GPU memory ...")
                self.checkpoint_manager.sleep_replicas()
                replicas_asleep = True

            # 3a. ref logprobs for stored responses that lack them (FSDP forward).
            if need_ref_logprobs:
                self._ref_backfill_ref_logprobs(
                    [i for i in need_ref_logprobs],
                    records,
                    prompt_ids,
                    offline_responses,
                    offline_ref_logprobs,
                    dp_size,
                    on_checkpoint=lambda: save_offline_responses(
                        offline_path, offline_responses, ref_infer_k, ref_logprobs=offline_ref_logprobs
                    ),
                )

            # 3b. v_s1_lse per unique prompt (response-independent, see the docstring)
            #     for prompts with complete rewards but no value yet.
            if need_v_s1:
                self._ref_compute_v_s1_lse(
                    [prompt_ids[i] for i in need_v_s1],
                    dp_size,
                    keys=[records[i]["key"] for i in need_v_s1],
                    stats=stats,
                    on_checkpoint=lambda: self._save_ref_stats_sidecar(sidecar_path, stats),
                )
        finally:
            if replicas_asleep and not ref_infer_only:
                logger.info("TBRM: precompute done; restoring the rollout replicas for training ...")
                self.checkpoint_manager.update_weights(self.global_steps)

        # 4. per-prompt means over the k valid samples; every prompt must be complete now.
        cache: dict[tuple[str, str], tuple[float, float]] = {}
        for i, record in enumerate(records):
            reward_sum, reward_count, v_s1 = stats.get(record["key"], [0.0, 0, None])
            assert reward_count == ref_infer_k, (
                f"TBRM: incomplete reference rewards for prompt (data_source={record['key'][0]!r}, "
                f"prompt={record['key'][1][:80]}...): {reward_count}/{ref_infer_k} samples scored"
            )
            assert v_s1 is not None, (
                f"TBRM: missing v_s1_lse for prompt (data_source={record['key'][0]!r}, "
                f"prompt={record['key'][1][:80]}...)"
            )
            cache[record["key"]] = (reward_sum / reward_count, float(v_s1))
        logger.info(f"TBRM: reference statistics computed for {len(cache)} unique prompts; persisting to dataset ...")
        self._ref_dataset_cache = cache
        self._write_ref_stats_to_dataset(cache)
        if save_ref_logprobs:
            save_offline_responses(
                offline_path, offline_responses, ref_infer_k, ref_logprobs=offline_ref_logprobs
            )
            mark_offline_ref_logprobs_complete(offline_path)
            logger.info(
                f"TBRM: cached reference log-probs for {len(offline_ref_logprobs)} prompts in {offline_path}"
            )

    def _ref_stats_sidecar_path(self) -> str:
        """Sidecar checkpoint file for the incremental precompute (anchored at the first training file)."""
        data_files = self._expand_data_files(self.config.data.train_files)
        base = copy_to_local(data_files[0]) if data_files else "train"
        return f"{base}.tbrm_ref_stats.pt"

    def _offline_responses_path(self) -> str:
        """Sidecar file holding the k sampled responses per prompt for the offline algorithm."""
        data_files = self._expand_data_files(self.config.data.train_files)
        base = copy_to_local(data_files[0]) if data_files else "train"
        configured = self.config.algorithm.get("offline_data_file", None)
        return offline_responses_path([base], configured)

    def _load_ref_stats_sidecar(self, path: str) -> dict[tuple[str, str], list]:
        """Load the interrupted-precompute checkpoint (key -> [reward_sum, count, v_s1|None])."""
        if not os.path.exists(path):
            return {}
        try:
            payload = torch.load(path, weights_only=False)
            if payload.get("version") == 1 and isinstance(payload.get("stats"), dict):
                logger.info(f"TBRM: resuming the reference precompute from sidecar {path} ...")
                return payload["stats"]
        except Exception as exc:
            logger.warning(f"TBRM: failed to load the reference-stats sidecar ({exc}); starting fresh")
        return {}

    def _save_ref_stats_sidecar(self, path: str, stats: dict[tuple[str, str], list]) -> None:
        """Atomically persist the accumulated per-prompt statistics."""
        tmp_path = f"{path}.tmp"
        torch.save({"version": 1, "stats": stats}, tmp_path)
        os.replace(tmp_path, path)

    def _collect_dataset_records(self) -> list[dict]:
        """Enumerate all training rows, deduped by the stable prompt key.

        Iterates the dataset dataframe directly (mirroring ``RLHFDataset.__getitem__``)
        so no row is lost to the dataloader's ``drop_last=True``, and dedupes so
        duplicated prompts are generated/scored once. Each record carries the
        fields the reward manager consumes.
        """
        dataset = self.train_dataset
        columns = set(dataset.dataframe.column_names)
        records: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for i in range(len(dataset.dataframe)):
            row_dict = dataset.dataframe[i]
            raw_prompt = dataset._build_messages(row_dict, key=dataset.prompt_key)
            data_source = str(_to_python(row_dict["data_source"])) if "data_source" in columns else ""
            key = build_stable_prompt_keys([raw_prompt], [data_source])[0]
            if key in seen:
                continue
            seen.add(key)
            extra_info = _to_python(row_dict.get("extra_info", None)) or {}
            records.append(
                {
                    "key": key,
                    "raw_prompt": raw_prompt,
                    "data_source": data_source,
                    "reward_model": _to_python(row_dict.get("reward_model", {})),
                    "uid": str(uuid.uuid4()),
                    "index": _to_python(extra_info.get("index", i)),
                    "tools_kwargs": _to_python(extra_info.get("tools_kwargs", {})),
                    "interaction_kwargs": _to_python(extra_info.get("interaction_kwargs", {})),
                    "extra_info": extra_info,
                }
            )
        return records

    def _ref_generate_rollout(
        self, prompt_ids: list[list[int]], ref_infer_k: int, request_id_offset: int = 0
    ) -> list[list[int]]:
        """Sample k responses per prompt through the colocated rollout LLM servers.

        Every request goes through the same load-balanced token-in/token-out path
        the agent loop uses; the vLLM/SGLang servers batch continuously across
        requests, which saturates all GPUs. The request_id is scoped per prompt
        so the load balancer's sticky session routes all k samples of one prompt
        to the same replica and they share the prompt KV via prefix caching
        (re-saved prefill for k-1 of the k samples). Returns the flat response
        token ids in ``(prompt * k)`` order.
        """
        grouped, _ = self._ref_generate_rollout_counts(
            prompt_ids,
            [ref_infer_k] * len(prompt_ids),
            [0] * len(prompt_ids),
            request_id_offset=request_id_offset,
        )
        return [resp for group in grouped for resp in group]

    def _ref_generate_rollout_counts(
        self,
        prompt_ids: list[list[int]],
        counts: list[int],
        session_offsets: list[int],
        request_id_offset: int = 0,
        request_logprobs: bool = False,
    ) -> tuple[list[list[list[int]]], list[list[list[float]]]]:
        """Sample ``counts[i]`` responses for prompt ``i`` and group them per prompt.

        ``session_offsets[i]`` is the number of samples already generated for that
        prompt (across rounds) so ``full_determinism`` request ids stay unique.

        With ``request_logprobs=True`` the rollout engine also returns the sampled
        token log-probabilities (the offline precompute caches them as the
        reference policy's ``ref_log_prob``); the second return value holds the
        per-prompt log-prob lists (``None`` when not requested).
        """
        client = self.llm_server_manager.get_client()
        rollout_config = self.config.actor_rollout_ref.rollout
        full_determinism = bool(getattr(rollout_config, "full_determinism", False))
        sampling_params = dict(
            temperature=rollout_config.temperature,
            top_p=rollout_config.top_p,
            top_k=rollout_config.top_k,
            repetition_penalty=1.0,
        )
        if request_logprobs:
            sampling_params["logprobs"] = True
        concurrency = max(1, int(self.config.algorithm.get("ref_infer_gen_concurrency", 512)))
        n_total = int(sum(counts))
        if n_total == 0:
            return [[] for _ in prompt_ids], None
        logger.info(
            f"TBRM: sampling {n_total} reference responses on the rollout engine "
            f"(in-flight concurrency={concurrency}, logprobs={request_logprobs}) ..."
        )

        async def _generate_all() -> list[tuple[list[int], list[float] | None]]:
            semaphore = asyncio.Semaphore(concurrency)
            done = 0

            async def _one(request_id: str, ids: list[int]) -> tuple[list[int], list[float] | None]:
                nonlocal done
                async with semaphore:
                    output = await client.generate(
                        request_id=request_id,
                        prompt_ids=ids,
                        sampling_params=dict(sampling_params),
                    )
                done += 1
                if done % 2000 == 0 or done == n_total:
                    logger.info(f"TBRM: reference sampling progress {done}/{n_total}")
                token_ids = list(output.token_ids)
                log_probs = list(output.log_probs) if output.log_probs is not None else None
                if request_logprobs:
                    assert log_probs is not None and len(log_probs) == len(token_ids), (
                        "TBRM offline: the rollout engine did not return per-token log-probs for a "
                        f"reference sample (tokens={len(token_ids)}, "
                        f"logprobs={None if log_probs is None else len(log_probs)}); "
                        "set algorithm.offline_save_ref_logprobs=False or use ref_infer_backend=hf."
                    )
                return token_ids, log_probs

            tasks = []
            for i, ids in enumerate(prompt_ids):
                # Sticky LB session per prompt (all copies share the id and the
                # replica's prefix cache); offset keeps ids globally unique across
                # generation waves. full_determinism passes the id through to
                # vLLM, where it must stay unique per request.
                prompt_idx = request_id_offset + i
                for j in range(counts[i]):
                    session = session_offsets[i] + j
                    request_id = (
                        f"tbrm-ref-{prompt_idx}"
                        if not full_determinism
                        else f"tbrm-ref-{prompt_idx}-{session}"
                    )
                    tasks.append(_one(request_id, ids))
            return list(await asyncio.gather(*tasks))

        flat = asyncio.run(_generate_all())
        grouped: list[list[list[int]]] = []
        grouped_logprobs: list[list[list[float]]] | None = [] if request_logprobs else None
        pos = 0
        for count in counts:
            grouped.append([item[0] for item in flat[pos : pos + count]])
            if grouped_logprobs is not None:
                grouped_logprobs.append([item[1] for item in flat[pos : pos + count]])
            pos += count
        self._log_ref_truncation_stats([item[0] for item in flat], int(rollout_config.response_length))
        return grouped, grouped_logprobs

    def _log_ref_truncation_stats(self, responses: list[list[int]], max_response_length: int) -> None:
        """Log how many reference responses hit the generation cap (truncation rate).

        A response with ``len(response) >= max_response_length`` was cut off by the
        rollout engine instead of ending with EOS. The per-wave and cumulative
        rates are logged so a precompute that is silently losing tails to the
        length cap is visible in the console output.
        """
        n_truncated = sum(1 for resp in responses if len(resp) >= max_response_length)
        n_total = len(responses)
        cumulative = getattr(self, "_ref_truncation_stats", [0, 0])
        cumulative[0] += n_truncated
        cumulative[1] += n_total
        self._ref_truncation_stats = cumulative
        wave_rate = n_truncated / n_total if n_total else 0.0
        total_truncated, total_generated = cumulative
        cumulative_rate = total_truncated / total_generated if total_generated else 0.0
        logger.info(
            f"TBRM: reference response truncation rate this wave {wave_rate:.4f} "
            f"({n_truncated}/{n_total}); cumulative {cumulative_rate:.4f} "
            f"({total_truncated}/{total_generated}) hit max_response_length={max_response_length}"
        )

    def _ref_generate_hf(
        self, prompt_ids: list[list[int]], ref_infer_k: int, dp_size: int, eos_token_id, pad_token_id
    ) -> list[list[int]]:
        """Fallback: sample k responses per prompt with HF generate on the FSDP ref worker.

        Functionally identical to ``_ref_generate_rollout`` but far slower
        (no continuous batching); kept for runs without a rollout server or for
        resumed runs (where the rollout engine no longer holds the initial weights).
        """
        chunk_prompts = max(1, int(self.config.algorithm.get("ref_infer_hf_chunk_prompts", 128)))
        n_prompts = len(prompt_ids)
        responses: list[list[int]] = []
        for start in range(0, n_prompts, chunk_prompts):
            prompt_ids_rep = prompt_ids[start : start + chunk_prompts] * ref_infer_k
            n_total = len(prompt_ids_rep)

            # Left-pad the prompts for HF generate.
            max_prompt_len = max(len(ids) for ids in prompt_ids_rep)
            input_ids = torch.full((n_total, max_prompt_len), pad_token_id, dtype=torch.long)
            attention_mask = torch.zeros((n_total, max_prompt_len), dtype=torch.long)
            position_ids = torch.zeros((n_total, max_prompt_len), dtype=torch.long)
            for i, ids in enumerate(prompt_ids_rep):
                n = len(ids)
                input_ids[i, max_prompt_len - n :] = torch.tensor(ids, dtype=torch.long)
                attention_mask[i, max_prompt_len - n :] = 1
                position_ids[i, max_prompt_len - n :] = torch.arange(n)

            gen_batch = TensorDict(
                {"input_ids": input_ids, "attention_mask": attention_mask, "position_ids": position_ids},
                batch_size=n_total,
            )
            tu.assign_non_tensor_data(gen_batch, "eos_token_id", eos_token_id)
            tu.assign_non_tensor_data(gen_batch, "pad_token_id", pad_token_id)

            # The dispatch requires equal chunks across DP ranks.
            padded_dp, _pad_size = pad_dataproto_to_divisor(DataProto(batch=gen_batch), dp_size)
            output_td = self.ref_policy_wg.generate_sequences_ref(padded_dp.batch)
            prompt_width = output_td["prompts"].size(1)
            resp_mask = output_td["attention_mask"][:, prompt_width:]
            resp_ids = output_td["responses"]
            for row in range(n_total):
                resp_len = int(resp_mask[row].sum())
                responses.append(resp_ids[row, :resp_len].tolist())
            logger.info(
                f"TBRM: HF reference generation progress {min(start + chunk_prompts, n_prompts)}/{n_prompts} prompts"
            )
        self._log_ref_truncation_stats(
            responses, int(self.config.actor_rollout_ref.rollout.response_length)
        )
        return responses

    @staticmethod
    def _is_valid_offline_response(response: list[int], min_response_length: int, max_response_length: int) -> bool:
        """Offline validity: not cut off by the length cap and not an immediate-EOS stub."""
        length = len(response)
        return min_response_length <= length < max_response_length

    @staticmethod
    def _pad_list_to_k(items: list[list], k: int) -> list[list]:
        """Pad a non-empty list up to k by cycling (for replay with rollout.n=k)."""
        if not items:
            return []
        padded = [list(item) for item in items]
        i = 0
        while len(padded) < k:
            padded.append(list(items[i % len(items)]))
            i += 1
        return padded

    @staticmethod
    def _pad_responses_to_k(responses: list[list[int]], k: int) -> list[list[int]]:
        """Pad a non-empty valid-response list up to k by cycling (for replay with rollout.n=k)."""
        return TBRMPPOTrainer._pad_list_to_k(responses, k)

    def _ref_generate_offline_wave(
        self,
        prompt_ids: list[list[int]],
        ref_infer_k: int,
        backend: str,
        dp_size: int,
        eos_token_id,
        pad_token_id,
        request_id_offset: int,
        request_logprobs: bool = False,
    ) -> tuple[list[list[list[int]]], list[list[list[float]]] | None]:
        """Collect exactly ``ref_infer_k`` VALID responses per prompt.

        Invalid responses (truncated at ``max_response_length`` or shorter than
        ``offline_min_response_length``) are discarded and the prompt is re-sampled
        until it has k valid responses or the attempt budget
        (``ref_infer_k * offline_max_attempt_factor`` samples) is exhausted. If a
        prompt still falls short at the budget, its valid responses are repeated
        (or, when it produced no valid response at all, its generated responses are
        used) so EVERY prompt still has exactly k answers for offline training.

        With ``request_logprobs`` (rollout backend only) the per-response sampled
        log-probabilities are collected and returned aligned with the responses;
        otherwise ``None`` is returned and the caller backfills them with the ref
        FSDP worker.
        """
        if request_logprobs and backend != "rollout":
            raise ValueError("TBRM offline: request_logprobs requires ref_infer_backend=rollout")
        min_len = max(1, int(self.config.algorithm.get("offline_min_response_length", 20)))
        max_len = int(self.config.actor_rollout_ref.rollout.response_length)
        factor = max(1, int(self.config.algorithm.get("offline_max_attempt_factor", 10)))
        budget = max(ref_infer_k, ref_infer_k * factor)
        n_prompts = len(prompt_ids)
        valid: list[list[list[int]]] = [[] for _ in range(n_prompts)]
        valid_logprobs: list[list[list[float]]] = [[] for _ in range(n_prompts)]
        # Keep at most k invalid samples per prompt as the last-resort top-up pool.
        invalid: list[list[list[int]]] = [[] for _ in range(n_prompts)]
        invalid_logprobs: list[list[list[float]]] = [[] for _ in range(n_prompts)]
        session_offsets = [0] * n_prompts
        generated = [0] * n_prompts

        while True:
            active = [
                i for i in range(n_prompts) if len(valid[i]) < ref_infer_k and generated[i] < budget
            ]
            if not active:
                break
            if backend == "rollout":
                counts = [0] * n_prompts
                for i in active:
                    counts[i] = min(ref_infer_k - len(valid[i]), budget - generated[i])
                grouped, grouped_logprobs = self._ref_generate_rollout_counts(
                    prompt_ids,
                    counts,
                    session_offsets,
                    request_id_offset=request_id_offset,
                    request_logprobs=request_logprobs,
                )
                for i in active:
                    session_offsets[i] += counts[i]
                    generated[i] += counts[i]
                    for j, resp in enumerate(grouped[i]):
                        if len(valid[i]) >= ref_infer_k:
                            break
                        logprob = grouped_logprobs[i][j] if grouped_logprobs is not None else None
                        if self._is_valid_offline_response(resp, min_len, max_len):
                            valid[i].append(list(resp))
                            if logprob is not None:
                                valid_logprobs[i].append(list(logprob))
                        elif len(invalid[i]) < ref_infer_k:
                            invalid[i].append(list(resp))
                            if logprob is not None:
                                invalid_logprobs[i].append(list(logprob))
            else:
                active_prompts = [prompt_ids[i] for i in active]
                flat = self._ref_generate_hf(active_prompts, ref_infer_k, dp_size, eos_token_id, pad_token_id)
                for local_idx, i in enumerate(active):
                    generated[i] += ref_infer_k
                    for resp in flat[local_idx * ref_infer_k : (local_idx + 1) * ref_infer_k]:
                        if len(valid[i]) >= ref_infer_k:
                            break
                        if self._is_valid_offline_response(resp, min_len, max_len):
                            valid[i].append(list(resp))
                        elif len(invalid[i]) < ref_infer_k:
                            invalid[i].append(list(resp))
            logger.info(
                f"TBRM offline: valid-response collection {sum(len(v) for v in valid)}/{n_prompts * ref_infer_k} "
                f"({sum(1 for v in valid if len(v) >= ref_infer_k)}/{n_prompts} prompts complete)"
            )

        n_topped = 0
        for i in range(n_prompts):
            if len(valid[i]) >= ref_infer_k:
                valid[i] = valid[i][:ref_infer_k]
                if request_logprobs:
                    valid_logprobs[i] = valid_logprobs[i][:ref_infer_k]
                continue
            n_topped += 1
            pool = valid[i] if valid[i] else invalid[i]
            valid[i] = self._pad_responses_to_k(pool, ref_infer_k)
            if request_logprobs:
                pool_logprobs = valid_logprobs[i] if valid_logprobs[i] else invalid_logprobs[i]
                valid_logprobs[i] = self._pad_list_to_k(pool_logprobs, ref_infer_k)
        if n_topped:
            logger.warning(
                f"TBRM offline: {n_topped}/{n_prompts} prompts could not reach {ref_infer_k} valid responses "
                f"within the {budget}-sample budget and were topped up to k "
                f"(min_response_length={min_len}, truncated=max_response_length={max_len})"
            )
        return valid, (valid_logprobs if request_logprobs else None)

    def _ref_score_rewards(
        self, records: list[dict], prompt_ids: list[list[int]], responses: list[list[int]], pad_token_id
    ) -> list[float]:
        """Score every reference sample with the reward manager (chunked).

        Returns the flat trajectory-level reward per sample in ``(prompt * k)``
        order; sample ``flat_idx`` belongs to record ``flat_idx // ref_infer_k``.
        """
        if not responses:
            return []
        ref_infer_k = len(responses) // len(records)
        rewards: list[float] = []
        for start in range(0, len(responses), REF_REWARD_CHUNK_SIZE):
            chunk_idx = range(start, min(start + REF_REWARD_CHUNK_SIZE, len(responses)))
            chunk_responses = [responses[i] for i in chunk_idx]
            chunk_records = [records[i // ref_infer_k] for i in chunk_idx]
            chunk_prompts = [prompt_ids[i // ref_infer_k] for i in chunk_idx]
            rewards.extend(self._score_reward_chunk(chunk_responses, chunk_records, chunk_prompts, pad_token_id))
            logger.info(
                f"TBRM: reference reward scoring progress {min(start + REF_REWARD_CHUNK_SIZE, len(responses))}"
                f"/{len(responses)}"
            )
        return rewards

    def _score_reward_chunk(
        self, responses: list[list[int]], records: list[dict], prompt_ids: list[list[int]], pad_token_id
    ) -> list[float]:
        """Score one chunk of samples: build the same rm_input layout as the legacy
        precompute (left-padded prompts, right-padded responses) and sum the
        token-level rm_scores over the response mask.

        When algorithm.ref_simple_reward=True, use a simple 0/1 reward based on
        answer correctness instead of the full reward manager pipeline.
        """
        use_simple_reward = self.config.algorithm.get("ref_simple_reward", False)

        if use_simple_reward:
            return self._score_reward_simple(responses, records, prompt_ids, pad_token_id)

        n = len(responses)
        max_prompt_len = max(len(ids) for ids in prompt_ids)
        max_resp_len = max(len(resp) for resp in responses)

        prompts = torch.full((n, max_prompt_len), pad_token_id, dtype=torch.long)
        prompt_mask = torch.zeros((n, max_prompt_len), dtype=torch.long)
        responses_t = torch.full((n, max_resp_len), pad_token_id, dtype=torch.long)
        response_mask = torch.zeros((n, max_resp_len), dtype=torch.long)
        for i, (ids, resp) in enumerate(zip(prompt_ids, responses, strict=True)):
            prompts[i, max_prompt_len - len(ids) :] = torch.tensor(ids, dtype=torch.long)
            prompt_mask[i, max_prompt_len - len(ids) :] = 1
            responses_t[i, : len(resp)] = torch.tensor(resp, dtype=torch.long)
            response_mask[i, : len(resp)] = 1
        attention_mask = torch.cat([prompt_mask, response_mask], dim=1)

        rm_input = DataProto(
            batch=TensorDict(
                {"prompts": prompts, "responses": responses_t, "attention_mask": attention_mask},
                batch_size=n,
            ),
            non_tensor_batch={
                "raw_prompt": np.array([rec["raw_prompt"] for rec in records], dtype=object),
                "data_source": np.array([rec["data_source"] for rec in records], dtype=object),
                "reward_model": np.array([rec["reward_model"] for rec in records], dtype=object),
                "uid": np.array([rec["uid"] for rec in records], dtype=object),
                "index": np.array([rec["index"] for rec in records], dtype=object),
                "tools_kwargs": np.array([rec["tools_kwargs"] for rec in records], dtype=object),
                "interaction_kwargs": np.array([rec["interaction_kwargs"] for rec in records], dtype=object),
                "extra_info": np.array([rec["extra_info"] for rec in records], dtype=object),
            },
        )
        rm_output = self.reward_loop_manager.compute_rm_score(rm_input)
        rm_scores = rm_output.batch["rm_scores"]  # (n, max_resp_len) token-level scores
        traj_level_scores = (rm_scores * response_mask.to(torch.float32)).sum(dim=-1).to(torch.float32)
        return traj_level_scores.tolist()

    def _score_reward_simple(
        self, responses: list[list[int]], records: list[dict], prompt_ids: list[list[int]], pad_token_id
    ) -> list[float]:
        """Simple 0/1 reward based on answer correctness.

        Uses the math_dapo verifier to check if the answer is correct.
        Returns 1.0 for correct, 0.0 for incorrect.
        """
        from verl.utils.reward_score.math_dapo import verify

        rewards = []
        for resp_ids, record, prompt_ids_sample in zip(responses, records, prompt_ids, strict=True):
            # Decode response to string
            response_str = self.tokenizer.decode(resp_ids, skip_special_tokens=True)

            # Get ground truth from reward_model
            reward_model = record.get("reward_model", {})
            ground_truth = reward_model.get("ground_truth", "") if isinstance(reward_model, dict) else ""

            # Verify correctness
            correct, _ = verify(response_str, ground_truth)
            reward = 1.0 if correct else 0.0
            rewards.append(reward)

        return rewards

    def _ref_compute_v_s1_lse(
        self,
        prompt_ids: list[list[int]],
        dp_size: int,
        keys: list[tuple[str, str]] | None = None,
        stats: dict[tuple[str, str], list] | None = None,
        on_checkpoint=None,
    ) -> list[float]:
        """Per-prompt ``v_s1_lse`` under the reference policy with a prompt-only forward.

        The logits predicting the first response token sit at the LAST prompt
        position and causal attention makes them independent of the response, so
        (a) one forward per unique prompt replaces the per-sample forwards and
        (b) the forward only needs the prompt. A single dummy response token
        (eos) is appended so ``extract_v_s1_lse`` (which slices the response
        region and takes its first column) lands exactly on the
        last-prompt-position logits.

        With ``keys``/``stats``/``on_checkpoint`` given, each completed chunk is
        written back into ``stats`` (``stats[key][2] = value``) and persisted
        via ``on_checkpoint()`` so an interrupted run resumes.
        """
        eos_token_id = self.tokenizer.eos_token_id
        temperature = self.config.actor_rollout_ref.rollout.temperature
        chunk_size = max(dp_size, REF_V_S1_CHUNK_SIZE - REF_V_S1_CHUNK_SIZE % dp_size)
        v_s1: list[float] = []
        for start in range(0, len(prompt_ids), chunk_size):
            chunk = prompt_ids[start : start + chunk_size]
            n_pad = (-len(chunk)) % dp_size  # equal chunks across DP ranks
            if n_pad:
                chunk = chunk + [chunk[-1]] * n_pad

            sequences = [ids + [eos_token_id] for ids in chunk]
            nested = TensorDict(
                {
                    "input_ids": _as_nested(sequences),
                    "attention_mask": _as_nested([[1] * len(seq) for seq in sequences]),
                    "position_ids": _as_nested([list(range(len(seq))) for seq in sequences]),
                    "prompts": _as_nested(chunk),
                    "responses": _as_nested([[eos_token_id]] * len(chunk)),
                    "loss_mask": _as_nested([[1.0]] * len(chunk)),
                },
                batch_size=len(chunk),
            )
            tu.assign_non_tensor_data(nested, "temperature", temperature)
            v_s1_output = self.ref_policy_wg.compute_v_s1_lse_ref(nested)
            values = v_s1_output["v_s1_lse_ref"].to(torch.float32).tolist()
            real = len(chunk) - n_pad
            v_s1.extend(values[:real])
            if keys is not None and stats is not None:
                for key, value in zip(keys[start : start + real], values[:real], strict=True):
                    stats[key][2] = float(value)
                if on_checkpoint is not None:
                    on_checkpoint()
            logger.info(
                f"TBRM: reference v_s1_lse progress "
                f"{min(start + chunk_size, len(prompt_ids))}/{len(prompt_ids)} prompts"
            )
        return v_s1

    def _ref_compute_ref_log_probs(
        self, prompt_ids: list[list[int]], responses: list[list[int]], dp_size: int
    ) -> list[torch.Tensor]:
        """Per-response reference log-probs with the FSDP ref worker (chunked).

        Backfills the cached ref log-probs for stored responses that were
        generated before log-prob caching existed (or with the hf backend, which
        does not return log-probs). The forward matches the training-time
        ``compute_ref_log_prob`` path (temperature-scaled log-probs over
        prompt+response). Returns one float32 tensor per response.
        """
        temperature = self.config.actor_rollout_ref.rollout.temperature
        chunk_size = max(dp_size, REF_LOGPROB_CHUNK_SIZE - REF_LOGPROB_CHUNK_SIZE % dp_size)
        out: list[torch.Tensor] = []
        for start in range(0, len(prompt_ids), chunk_size):
            p_chunk = [list(ids) for ids in prompt_ids[start : start + chunk_size]]
            r_chunk = [list(resp) for resp in responses[start : start + chunk_size]]
            n_real = len(p_chunk)
            n_pad = (-n_real) % dp_size  # equal chunks across DP ranks
            if n_pad:
                p_chunk = p_chunk + [p_chunk[-1]] * n_pad
                r_chunk = r_chunk + [r_chunk[-1]] * n_pad
            sequences = [p + r for p, r in zip(p_chunk, r_chunk, strict=True)]
            nested = TensorDict(
                {
                    "input_ids": _as_nested(sequences),
                    "attention_mask": _as_nested([[1] * len(seq) for seq in sequences]),
                    "position_ids": _as_nested([list(range(len(seq))) for seq in sequences]),
                    "prompts": _as_nested(p_chunk),
                    "responses": _as_nested(r_chunk),
                    "loss_mask": _as_nested([[1.0] * len(resp) for resp in r_chunk]),
                },
                batch_size=len(sequences),
            )
            tu.assign_non_tensor_data(nested, "temperature", temperature)
            tu.assign_non_tensor_data(nested, "compute_loss", False)
            output = self.ref_policy_wg.compute_ref_log_prob(nested)
            response_mask = _as_nested([[1] * len(resp) for resp in r_chunk])
            response_logprobs = response_from_nested(output["log_probs"], response_mask).to(torch.float32)
            values = response_logprobs.values()
            offsets = response_logprobs.offsets().tolist()
            for j in range(n_real):
                out.append(values[offsets[j] : offsets[j + 1]].clone())
            logger.info(
                f"TBRM: reference logprob backfill progress "
                f"{min(start + chunk_size, len(prompt_ids))}/{len(prompt_ids)} samples"
            )
        return out

    def _ref_backfill_ref_logprobs(
        self,
        indices: list[int],
        records: list[dict],
        prompt_ids: list[list[int]],
        offline_responses: dict,
        offline_ref_logprobs: dict,
        dp_size: int,
        on_checkpoint=None,
    ) -> None:
        """Fill ``offline_ref_logprobs`` for stored responses that lack them."""
        if not indices:
            return
        flat_prompts: list[list[int]] = []
        flat_responses: list[list[int]] = []
        flat_keys: list[tuple[str, str]] = []
        for i in indices:
            key = records[i]["key"]
            for response in offline_responses[key]:
                flat_prompts.append(prompt_ids[i])
                flat_responses.append(response.tolist() if hasattr(response, "tolist") else list(response))
                flat_keys.append(key)
        logger.info(
            f"TBRM offline: backfilling reference log-probs for {len(flat_keys)} stored responses "
            f"({len(indices)} prompts) with the reference FSDP worker ..."
        )
        computed = self._ref_compute_ref_log_probs(flat_prompts, flat_responses, dp_size)
        grouped: dict[tuple[str, str], list[torch.Tensor]] = {records[i]["key"]: [] for i in indices}
        for key, logprob in zip(flat_keys, computed, strict=True):
            grouped[key].append(logprob)
        for i in indices:
            key = records[i]["key"]
            if len(grouped[key]) == len(offline_responses[key]):
                offline_ref_logprobs[key] = grouped[key]
        if on_checkpoint is not None:
            on_checkpoint()

    def _ref_stats_output_path(self) -> str | None:
        """Optional destination for the ref-stat-augmented dataset.

        With ``algorithm.ref_stats_output_file`` set, the precompute writes a NEW
        parquet (a copy of the input with the two reference-stat columns added)
        instead of overwriting ``data.train_files`` in place. Training can then
        point ``data.train_files`` at that file to reuse the columns and skip the
        precompute entirely.
        """
        output = self.config.algorithm.get("ref_stats_output_file", None)
        return str(output) if output else None

    def _write_ref_stats_to_dataset(self, cache: dict[tuple[str, str], tuple[float, float]]):
        """Persist the per-prompt reference statistics as extra float32 parquet columns.

        Rows are matched by the stable prompt key; unmatched rows are written as
        NaN. Each file is written atomically (tmp file + os.replace). When
        ``algorithm.ref_stats_output_file`` is set, the augmented DataFrame is
        written to that NEW file instead of back into the input file.
        """
        data_files = self._expand_data_files(self.config.data.train_files)
        output_file = self._ref_stats_output_path()
        if output_file and len(data_files) > 1:
            raise ValueError(
                "TBRM: algorithm.ref_stats_output_file requires exactly one data.train_files entry, "
                f"got {len(data_files)}"
            )
        n_matched = 0
        n_total = 0
        for file_path in data_files:
            local_path = copy_to_local(file_path)
            df = pd.read_parquet(local_path)
            keys = []
            for i in range(len(df)):
                row_dict = df.iloc[i].to_dict()
                raw_prompt = self.train_dataset._build_messages(row_dict, key=self.train_dataset.prompt_key)
                keys.extend(build_stable_prompt_keys([raw_prompt], [row_dict.get("data_source", "")]))
            rewards = np.full(len(df), np.nan, dtype=np.float32)
            v_s1 = np.full(len(df), np.nan, dtype=np.float32)
            for i, key in enumerate(keys):
                entry = cache.get(key)
                if entry is not None:
                    rewards[i], v_s1[i] = entry
                    n_matched += 1
            n_total += len(df)
            df[TBRM_REF_REWARD_COLUMN] = rewards
            df[TBRM_REF_V_S1_LSE_COLUMN] = v_s1
            write_path = copy_to_local(output_file) if output_file else local_path
            os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
            tmp_path = f"{write_path}.tbrm_ref_stats.tmp.parquet"
            df.to_parquet(tmp_path)
            os.replace(tmp_path, write_path)
        if n_matched < n_total:
            logger.warning(f"TBRM: {n_total - n_matched}/{n_total} dataset rows have no reference statistics (NaN)")
        destination = output_file or f"{len(data_files)} input parquet file(s) (in place)"
        logger.info(
            f"TBRM: reference statistics persisted into {destination} ({n_matched}/{n_total} rows matched)"
        )

    def _write_ref_stats_output_from_dataset(self) -> bool:
        """Copy ``data.train_files`` (already carrying the ref-stat columns) to ``ref_stats_output_file``.

        Used when the precompute is skipped because the input parquet already has
        the columns, but a separate output dataset was requested. Returns False if
        no output file is configured.
        """
        output_file = self._ref_stats_output_path()
        if not output_file:
            return False
        data_files = self._expand_data_files(self.config.data.train_files)
        if len(data_files) != 1:
            raise ValueError(
                "TBRM: algorithm.ref_stats_output_file requires exactly one data.train_files entry, "
                f"got {len(data_files)}"
            )
        local_path = copy_to_local(data_files[0])
        df = pd.read_parquet(local_path)
        write_path = copy_to_local(output_file)
        os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
        tmp_path = f"{write_path}.tbrm_ref_stats.tmp.parquet"
        df.to_parquet(tmp_path)
        os.replace(tmp_path, write_path)
        logger.info(f"TBRM: copied ref-stat-augmented dataset to {write_path}")
        return True

    # ------------------------------ rollout value anchors ------------------------------

    def _dataframe_prompt_keys(self, df: pd.DataFrame) -> list[tuple[str, str]]:
        """Stable prompt key for every row of a training parquet."""
        keys: list[tuple[str, str]] = []
        prompt_key = self.train_dataset.prompt_key
        for i in range(len(df)):
            row_dict = df.iloc[i].to_dict()
            raw_prompt = self.train_dataset._build_messages(row_dict, key=prompt_key)
            keys.append(build_stable_prompt_keys([raw_prompt], [row_dict.get("data_source", "")])[0])
        return keys

    def _load_rollout_value_anchor_cache(self) -> dict[tuple[str, str], tuple[float, float]]:
        """Load the immutable first-rollout anchors already persisted in the dataset.

        Keeps the parquet frames in memory so a newly anchored prompt can be
        written back without re-reading/re-keying the whole dataset every step.
        """
        cache: dict[tuple[str, str], tuple[float, float]] = {}
        self._rollout_anchor_frames = []
        for file_path in self._expand_data_files(self.config.data.train_files):
            local_path = copy_to_local(file_path)
            df = pd.read_parquet(local_path)
            keys = self._dataframe_prompt_keys(df)
            if TBRM_ROLLOUT_REWARD_COLUMN in df.columns and TBRM_ROLLOUT_V_S1_LSE_COLUMN in df.columns:
                rewards = pd.to_numeric(df[TBRM_ROLLOUT_REWARD_COLUMN], errors="coerce").to_numpy(dtype=np.float32)
                v_s1 = pd.to_numeric(df[TBRM_ROLLOUT_V_S1_LSE_COLUMN], errors="coerce").to_numpy(dtype=np.float32)
                for key, reward, value in zip(keys, rewards, v_s1, strict=True):
                    if np.isfinite(reward) and np.isfinite(value):
                        # First occurrence wins: anchors must never change.
                        cache.setdefault(key, (float(reward), float(value)))
            self._rollout_anchor_frames.append({"path": local_path, "df": df, "keys": keys})
        return cache

    def _write_rollout_value_anchors_to_dataset(self, new_keys: list[tuple[str, str]]) -> None:
        """Persist newly anchored prompts as float32 parquet columns (atomic per file).

        Only prompts whose anchor was captured in this step are touched; an
        existing anchor is never overwritten, so the value parameterization is
        fixed after the prompt's first rollout.
        """
        if not new_keys or self._rollout_value_anchor_cache is None:
            return
        cache = self._rollout_value_anchor_cache
        for frame in self._rollout_anchor_frames:
            df = frame["df"]
            keys = frame["keys"]
            rewards = np.full(len(df), np.nan, dtype=np.float32)
            v_s1 = np.full(len(df), np.nan, dtype=np.float32)
            n_matched = 0
            for i, key in enumerate(keys):
                entry = cache.get(key)
                if entry is not None:
                    rewards[i], v_s1[i] = entry
                    n_matched += 1
            df[TBRM_ROLLOUT_REWARD_COLUMN] = rewards
            df[TBRM_ROLLOUT_V_S1_LSE_COLUMN] = v_s1
            write_path = frame["path"]
            os.makedirs(os.path.dirname(os.path.abspath(write_path)), exist_ok=True)
            tmp_path = f"{write_path}.tbrm_rollout_anchor.tmp.parquet"
            df.to_parquet(tmp_path)
            os.replace(tmp_path, write_path)
            logger.info(
                f"TBRM rollout_brm: persisted {len(new_keys)} new value anchor(s) "
                f"into {write_path} ({n_matched}/{len(df)} rows anchored)"
            )

    def _compute_actor_v_s1_lse(self, prompt_ids: list[list[int]], dp_size: int) -> list[float]:
        """``v_s1_lse`` of the CURRENT actor policy for prompt-only inputs.

        Mirrors ``_ref_compute_v_s1_lse`` but runs on the actor worker, which is
        required because the anchor must reflect the policy that generated the
        rollout (not the initial reference policy). Because the trainer is
        synchronous, the actor weights have not been updated yet when this is
        called for a freshly sampled batch, so the value is the rollout-time
        ``v_s1_lse``.
        """
        eos_token_id = self.tokenizer.eos_token_id
        assert eos_token_id is not None, "TBRM rollout_brm requires tokenizer eos_token_id"
        temperature = self.config.actor_rollout_ref.rollout.temperature
        chunk_size = max(dp_size, REF_V_S1_CHUNK_SIZE - REF_V_S1_CHUNK_SIZE % dp_size)
        v_s1: list[float] = []
        for start in range(0, len(prompt_ids), chunk_size):
            chunk = prompt_ids[start : start + chunk_size]
            n_pad = (-len(chunk)) % dp_size  # equal chunks across DP ranks
            if n_pad:
                chunk = chunk + [chunk[-1]] * n_pad

            sequences = [ids + [eos_token_id] for ids in chunk]
            nested = TensorDict(
                {
                    "input_ids": _as_nested(sequences),
                    "attention_mask": _as_nested([[1] * len(seq) for seq in sequences]),
                    "position_ids": _as_nested([list(range(len(seq))) for seq in sequences]),
                    "prompts": _as_nested(chunk),
                    "responses": _as_nested([[eos_token_id]] * len(chunk)),
                    "loss_mask": _as_nested([[1.0]] * len(chunk)),
                },
                batch_size=len(chunk),
            )
            tu.assign_non_tensor_data(nested, "temperature", temperature)
            output = self.actor_rollout_wg.compute_v_s1_lse(nested)
            values = output["v_s1_lse"].to(torch.float32).tolist()
            real = len(chunk) - n_pad
            v_s1.extend(values[:real])
            logger.info(
                f"TBRM rollout_brm: actor v_s1_lse anchor progress "
                f"{min(start + chunk_size, len(prompt_ids))}/{len(prompt_ids)} prompts"
            )
        return v_s1

    def _attach_rollout_value_anchors(
        self,
        data: TensorDict,
        traj_level_scores: torch.Tensor,
        valid_mask: np.ndarray,
        metrics: dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the immutable ``(reward_mean, v_s1_lse)`` anchor for every sample.

        For prompts seen for the first time, the reward mean is computed over
        the n rollouts of this GRPO group and the actor ``v_s1_lse`` is captured
        from the current (rollout) policy. Both are then frozen in the dataset;
        later occurrences reuse the stored anchor.
        """
        assert self._rollout_value_anchor_cache is not None, (
            "TBRM rollout_brm: the value-anchor cache was not initialized in on_init_end"
        )
        cache = self._rollout_value_anchor_cache
        raw_prompts = list(data["raw_prompt"])
        data_sources = list(data["data_source"]) if self._has_data_source else [""] * len(raw_prompts)
        keys = build_stable_prompt_keys(raw_prompts, data_sources)

        # Per-prompt reward mean over this step's n (valid) rollouts, keyed by
        # the stable prompt identity so duplicates/epochs share one anchor.
        reward_sum: dict[tuple[str, str], float] = {}
        reward_count: dict[tuple[str, str], int] = {}
        first_index: dict[tuple[str, str], int] = {}
        for i, (key, valid) in enumerate(zip(keys, valid_mask, strict=True)):
            if not valid:
                continue
            reward_sum[key] = reward_sum.get(key, 0.0) + float(traj_level_scores[i])
            reward_count[key] = reward_count.get(key, 0) + 1
            first_index.setdefault(key, i)

        missing = [key for key in first_index if key not in cache]
        if missing:
            prompt_ids = [encode_chat_prompt(self.tokenizer, raw_prompts[first_index[key]]) for key in missing]
            anchor_values = self._compute_actor_v_s1_lse(prompt_ids, self.resource_pool_manager.get_n_gpus())
            for key, value in zip(missing, anchor_values, strict=True):
                cache[key] = (reward_sum[key] / reward_count[key], float(value))
            self._write_rollout_value_anchors_to_dataset(missing)
            metrics["tbrm/rollout_anchor/new_prompts"] = float(len(missing))
            logger.info(
                f"TBRM rollout_brm: anchored {len(missing)} prompt(s) on their first rollout "
                f"({len(cache)} unique prompts anchored in total)"
            )
        metrics["tbrm/rollout_anchor/total_prompts"] = float(len(cache))

        rewards_ref = np.zeros(len(keys), dtype=np.float32)
        v_s1_ref = np.zeros(len(keys), dtype=np.float32)
        for i, key in enumerate(keys):
            entry = cache.get(key)
            if entry is not None:
                rewards_ref[i], v_s1_ref[i] = entry
        return torch.from_numpy(rewards_ref), torch.from_numpy(v_s1_ref)

    # ------------------------------ training loop ------------------------------

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        """TBRM pipeline: no old_log_prob, no critic/advantage.

        The value target statistics come from the precomputed dataset columns,
        the in-memory reference cache, or (``rollout_brm``) the immutable
        first-rollout per-prompt anchor.
        """
        # 1. sample batch from replay buffer (same as PPOTrainer._step_once)
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics = self.replay_buffer.sample(
                global_steps=self.global_steps,
                partition_id="train",
                batch_size=sample_batch_size,
            )
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            self.on_sample_end()

        # 2. [OPTIONAL] compute reward score with colocated reward model
        if self.reward_loop_manager.reward_loop_worker_handles is None:
            with marked_timer("reward", timing_raw, color="yellow"):
                batch = self._compute_reward_colocate(batch, metrics=metrics)

        # 3. balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)

        # 4. ref_log_prob (KL metric only — not part of the TBRM loss)
        with marked_timer("ref", timing_raw, color="olive"):
            batch = self._compute_ref_log_prob(batch, metrics=metrics)

        # 4b. SAO-token: batch-start actor log-probs / log-partitions (pi_0, U_0)
        if self._uses_sao_token_loss():
            with marked_timer("prox", timing_raw, color="blue"):
                batch = self._compute_prox_log_prob(batch, metrics=metrics)

        # 5. attach TBRM reference statistics + trajectory-level rewards
        with marked_timer("tbrm_ref_stats", timing_raw):
            batch = self._attach_tbrm_ref_stats(batch, metrics=metrics)

        # 5b. SAO-token: suffix advantages A_t and partition coefficients
        if self._uses_sao_token_loss():
            batch = self._attach_sao_token_fields(batch, metrics=metrics)

        # 6. update actor with the TBRM loss (no critic / advantage / old_log_prob)
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                batch = self._update_actor_tbrm(batch, metrics=metrics)

        return batch

    def _attach_tbrm_ref_stats(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Attach ``traj_level_scores`` / ``traj_level_rewards_ref`` / ``v_s1_lse_ref`` to the batch.

        For ``brm`` / ``lambda_brm`` the reference statistics come from the
        persisted dataset columns (second and later runs) or from the in-memory
        cache built by the precompute (first run).

        For ``rollout_brm`` they come from the immutable first-rollout anchor
        (per-prompt reward mean + actor ``v_s1_lse`` at rollout time), which is
        captured lazily and written into the dataset the first time the prompt
        appears.
        """
        use_rollout_anchor = self._uses_rollout_value_anchor()
        fields = ["rm_scores", "response_mask"]
        if use_rollout_anchor or not self._ref_stats_in_dataset:
            fields += ["raw_prompt"]
            if self._has_data_source:
                fields += ["data_source"]
        if self._ref_stats_in_dataset:
            fields += [TBRM_REF_REWARD_COLUMN, TBRM_REF_V_S1_LSE_COLUMN]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)

        # trajectory-level reward: sum of the token-level rm_scores over the response
        scores_td = data.select("rm_scores", "response_mask").to_padded_tensor(padding=0.0)
        traj_level_scores = (
            (scores_td["rm_scores"] * scores_td["response_mask"].to(torch.float32)).sum(dim=-1).to(torch.float32)
        )

        # Per-prompt mean of the current rollout rewards, used by the loss's
        # value-calibration metric (and by the rollout_brm anchor). Trajectory
        # keys have the form ``{prompt_uid}_{session_id}_{index}``, so the uid
        # prefix identifies the GRPO group (the n rollouts of one prompt).
        # Synthetic padding rows (``is_padding``) get mask 0 and must be
        # excluded from the mean.
        sample_uids = [key.split("_", 1)[0] for key in batch.keys]
        valid_mask = np.array([not tag.get("is_padding", False) for tag in batch.tags], dtype=np.float32)
        group_sum: dict[str, float] = {}
        group_count: dict[str, int] = {}
        for uid, valid, score in zip(
            sample_uids, valid_mask, traj_level_scores.detach().cpu().tolist(), strict=True
        ):
            if not valid:
                continue
            group_sum[uid] = group_sum.get(uid, 0.0) + float(score)
            group_count[uid] = group_count.get(uid, 0) + 1
        rollout_reward_group_mean = np.array(
            [
                group_sum[uid] / group_count[uid] if valid else 0.0
                for uid, valid in zip(sample_uids, valid_mask, strict=True)
            ],
            dtype=np.float32,
        )

        if use_rollout_anchor:
            traj_level_rewards_ref, v_s1_lse_ref = self._attach_rollout_value_anchors(
                data, traj_level_scores, valid_mask, metrics
            )
        elif self._ref_stats_in_dataset:
            traj_level_rewards_ref = _column_to_float32(data[TBRM_REF_REWARD_COLUMN])
            v_s1_lse_ref = _column_to_float32(data[TBRM_REF_V_S1_LSE_COLUMN])
        else:
            assert self._ref_dataset_cache is not None, (
                "TBRM reference cache is missing: the precompute did not run"
            )
            data_sources = list(data["data_source"]) if self._has_data_source else [""] * len(batch)
            keys = build_stable_prompt_keys(list(data["raw_prompt"]), data_sources)
            rewards_ref = np.empty(len(keys), dtype=np.float32)
            v_s1_ref = np.empty(len(keys), dtype=np.float32)
            for i, key in enumerate(keys):
                entry = self._ref_dataset_cache.get(key)
                if entry is None:
                    raise KeyError(
                        f"TBRM: no reference statistics for prompt (data_source={key[0]!r}, "
                        f"prompt={key[1][:80]}...). Set algorithm.ref_infer_overwrite=true to re-run the precompute."
                    )
                rewards_ref[i], v_s1_ref[i] = entry
            traj_level_rewards_ref = torch.from_numpy(rewards_ref)
            v_s1_lse_ref = torch.from_numpy(v_s1_ref)

        assert not torch.isnan(traj_level_rewards_ref).any(), "TBRM: NaN in traj_level_rewards_ref"
        assert not torch.isnan(v_s1_lse_ref).any(), "TBRM: NaN in v_s1_lse_ref"

        output = TensorDict(
            {
                "traj_level_scores": traj_level_scores,
                "traj_level_rewards_ref": traj_level_rewards_ref,
                "v_s1_lse_ref": v_s1_lse_ref,
                "rollout_reward_group_mean": torch.from_numpy(rollout_reward_group_mean),
                "metric_mask": torch.from_numpy(valid_mask),
            },
            batch_size=len(batch),
        )
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        return batch

    # ------------------------------ SAO-token ------------------------------

    def _compute_ref_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Reference log-probs; SAO-token also stores per-token reference log-partitions.

        Identical to ``PPOTrainer._compute_ref_log_prob`` for every other loss
        type.  For ``tbrm_loss_type=sao_token`` the reference forward runs with
        ``calculate_logsumexp=True`` and the per-token ``U_ref(s_t)`` is stored as
        ``ref_logsumexp`` (same response alignment as ``ref_log_prob``).
        """
        if not self._uses_sao_token_loss():
            return super()._compute_ref_log_prob(batch, metrics)

        metadata = {
            "calculate_entropy": False,
            "calculate_logsumexp": True,
            "compute_loss": False,
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        batch.extra_info.update(metadata)
        if self.ref_in_actor:
            output = self.actor_rollout_wg.compute_log_prob(batch)
        else:
            output = self.ref_policy_wg.compute_ref_log_prob(batch)
        assert len(output) == len(batch)

        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["log_probs", "logsumexp", "response_mask"],
        )
        data["ref_log_prob"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        data["ref_logsumexp"] = response_from_nested(data.pop("logsumexp"), data["response_mask"])
        tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=data.select("ref_log_prob", "ref_logsumexp"),
        )
        return batch

    def _compute_prox_log_prob(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """SAO-token: recompute batch-start actor log-probs and log-partitions.

        Mirrors PPO's ``old_log_prob`` recompute: the actor forward runs before
        any optimizer step of this batch, so ``prox_logp`` / ``tbrm_u_prox`` are
        the proximal (pi_0 / U_0) statistics used to build the SAO-token suffix
        advantages.
        """
        batch.extra_info.update(
            {
                "calculate_entropy": False,
                "calculate_logsumexp": True,
                "compute_loss": False,
                "temperature": self.config.actor_rollout_ref.rollout.temperature,
            }
        )
        output = self.actor_rollout_wg.compute_log_prob(batch)
        assert len(output) == len(batch)

        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["log_probs", "logsumexp", "response_mask"],
        )
        data["prox_logp"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        data["tbrm_u_prox"] = response_from_nested(data.pop("logsumexp"), data["response_mask"])
        batch = tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=data.select("prox_logp", "tbrm_u_prox"),
        )
        return batch

    def _attach_sao_token_fields(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """SAO-token batch preparation: suffix advantages and partition coefficients.

        Runs over the full (global) batch, so the PPO advantages are standardized
        over all valid action tokens of the batch (matching SAO-token's batch
        advantage normalization).  With beta = ``algorithm.kl_ctrl.kl_coef``::

            S_t = sum_{j>=t} [log pi_0(a_j|s_j) - log pi_ref(a_j|s_j)]
            A_t = R - B_t - beta * [U_0(s_t) - U_ref(s_t)] - beta * S_t

        ``B_t`` is the frozen per-prompt ``reward_ref`` baseline
        (``traj_level_rewards_ref``).  Attaches:

        * ``advantages``: ``A_t`` standardized over valid tokens (PPO term);
        * ``sao_u_grad``: ``-beta * A_t`` (raw, unnormalized; L_U coefficient).

        ``prox_logp`` / ``tbrm_u_prox`` / ``ref_logsumexp`` were stored by the
        earlier forward passes and are selected by the loss.
        """
        fields = [
            "response_mask",
            "prox_logp",
            "tbrm_u_prox",
            "ref_log_prob",
            "ref_logsumexp",
            "traj_level_scores",
            "traj_level_rewards_ref",
        ]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        response_mask = data["response_mask"]
        padded = data.select(*fields).to_padded_tensor(padding=0.0)
        mask = padded["response_mask"].bool()
        beta = float(self.config.algorithm.kl_ctrl.kl_coef)
        out = compute_sao_token_advantages(
            prox_logp=padded["prox_logp"],
            tbrm_u_prox=padded["tbrm_u_prox"],
            ref_log_prob=padded["ref_log_prob"],
            ref_logsumexp=padded["ref_logsumexp"],
            traj_level_scores=padded["traj_level_scores"],
            traj_level_rewards_ref=padded["traj_level_rewards_ref"],
            eos_mask=mask,
            kl_coef=beta,
        )
        output = TensorDict(
            {
                "advantages": response_to_nested(out["advantages"], response_mask),
                "sao_u_grad": response_to_nested(out["sao_u_grad"], response_mask),
            },
            batch_size=len(batch),
        )
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)

        m = mask.to(torch.float32)
        denom = m.sum().clamp_min(1.0)
        baseline = padded["traj_level_rewards_ref"].float().reshape(-1, 1)
        metrics.update(
            {
                "tbrm/sao_token_advantage_mean": float(out["advantage_mean"]),
                "tbrm/sao_token_advantage_std": float(out["advantage_std"]),
                "tbrm/sao_token_suffix_log_ratio_mean": float((out["suffix_log_ratio"] * m).sum() / denom),
                "tbrm/sao_token_correction_mean": float((out["correction"] * m).sum() / denom),
                "tbrm/sao_token_baseline_mean": float((baseline * m).sum() / denom),
            }
        )
        return batch

    def _update_actor_tbrm(self, batch: KVBatchMeta, metrics: dict) -> KVBatchMeta:
        """Update the actor with the TBRM loss (no critic / advantage / old_log_prob)."""
        actor_config = self.config.actor_rollout_ref.actor
        ppo_mini_batch_size = actor_config.ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        # TBRM normalizes the loss by the number of real (non-padding) samples in
        # the global mini-batch; upsampled padding rows contribute zero loss.
        num_samples = sum(not tag.get("is_padding", False) for tag in batch.tags)
        extra_info = {
            "calculate_entropy": False,
            "calculate_logsumexp": True,
            "distillation_use_topk": False,
            "distillation_only": False,
            "global_batch_size": num_samples,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": actor_config.ppo_epochs,
            "seed": actor_config.data_loader_seed,
            "dataloader_kwargs": {"shuffle": actor_config.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
            "kl_coef": self.config.algorithm.kl_ctrl.kl_coef,
        }
        batch.extra_info.update(extra_info)

        output: TensorDict = self.actor_rollout_wg.update_actor(batch)
        output = rename_dict(output["metrics"], "actor/")
        output["perf/mfu/actor"] = output.pop("actor/mfu")
        actor_metrics = reduce_metrics(output)
        metrics.update(actor_metrics)
        return batch

    def _compute_metrics(self, batch: KVBatchMeta, metrics, timing_raw, global_steps, epoch):
        """TBRM metrics: trajectory reward / sequence length stats (no critic/advantage fields)."""
        non_padding_mask = np.array([not tag.get("is_padding", False) for tag in batch.tags], dtype=bool)
        fields = ["prompts", "responses", "traj_level_scores"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        prompt_length = data["prompts"].offsets().diff().to(torch.float32).numpy()
        response_length = data["responses"].offsets().diff().to(torch.float32).numpy()
        traj_scores = data["traj_level_scores"].to(torch.float32).numpy()

        has_samples = bool(non_padding_mask.any())
        max_response_length = float(self.config.actor_rollout_ref.rollout.response_length)
        if has_samples:
            scores = traj_scores[non_padding_mask]
            resp_lens = response_length[non_padding_mask]
            prompt_lens = prompt_length[non_padding_mask]
            truncated = resp_lens >= max_response_length
            metrics["tbrm/traj_level_scores/mean"] = float(scores.mean())
            metrics["tbrm/traj_level_scores/max"] = float(scores.max())
            metrics["tbrm/traj_level_scores/min"] = float(scores.min())
            metrics["response_length/mean"] = float(resp_lens.mean())
            metrics["response_length/max"] = float(resp_lens.max())
            metrics["response_length/min"] = float(resp_lens.min())
            metrics["response_length/truncation_rate"] = float(truncated.mean())
            metrics["response_length/truncated_count"] = float(truncated.sum())
            metrics["prompt_length/mean"] = float(prompt_lens.mean())

        for key, val in timing_raw.items():
            if isinstance(val, (int, float)):
                metrics[f"timing_s/{key}"] = val

        n_gpus = self.resource_pool_manager.get_n_gpus()
        total_tokens = float((response_length + prompt_length)[non_padding_mask].sum()) if has_samples else 0.0
        step_time = float(timing_raw.get("step", 0.0))
        metrics["perf/total_num_tokens"] = total_tokens
        if step_time > 0 and n_gpus > 0:
            metrics["perf/throughput"] = total_tokens / step_time / n_gpus
