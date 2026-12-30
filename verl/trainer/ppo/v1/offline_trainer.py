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

"""Offline TBRM trainer.

The offline algorithm turns TBRM/BRM into a fixed-dataset objective:

1. PRECOMPUTE (trainer side) — the reference policy samples ``k`` responses per
   prompt once and persists them to ``<train_file>.tbrm_offline_responses.pt``
   together with the ``tbrm_ref_reward_mean`` / ``tbrm_ref_v_s1_lse_mean``
   columns. This reuses the TBRM reference precompute with
   ``algorithm.offline_save_responses=True``.
2. TRAIN (agent loop side) — ``OfflineAgentLoop`` replays those stored responses
   (see ``verl/experimental/agent_loop/offline_agent_loop.py``) instead of
   generating on-policy rollouts. The actor is then updated with the ordinary
   BRM loss (``actor_rollout_ref.actor.tbrm_loss_type=brm``) on the fixed
   trajectories; the reference statistics are read from the precomputed columns.

Reference log-probs: with ``algorithm.offline_save_ref_logprobs=True`` (default)
the precompute also caches the reference log-probability of every stored response
token in the sidecar (taken from the rollout engine when
``ref_infer_backend=rollout``, else backfilled with the reference FSDP worker).
The trainer then reads ``ref_log_prob`` from the sidecar and — once the sidecar is
complete — does NOT build/load the reference worker at all.

Select via ``trainer.v1.trainer_mode=offline`` with the entry point
``verl.trainer.main_tbrm``. Set
``actor_rollout_ref.rollout.agent.default_agent_loop=offline_agent`` and
``actor_rollout_ref.rollout.n=algorithm.ref_infer_k``.
"""

import logging
import os

import torch
import transfer_queue as tq
from omegaconf import DictConfig, open_dict
from tensordict import TensorDict

from verl.trainer.ppo.v1.tbrm_trainer import TBRMPPOTrainer
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.utils.offline_data import (
    build_stable_prompt_keys,
    load_offline_ref_logprobs,
    offline_ref_logprobs_complete,
    offline_responses_k,
    offline_responses_path,
)

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("offline")
class OfflineTBRMPPOTrainer(TBRMPPOTrainer):
    """TBRM/BRM trainer over a fixed dataset of precomputed reference responses."""

    def __init__(self, config: DictConfig):
        with open_dict(config):
            config.algorithm.offline_save_responses = bool(
                config.algorithm.get("offline_save_responses", True)
            )
            config.algorithm.offline_save_ref_logprobs = bool(
                config.algorithm.get("offline_save_ref_logprobs", True)
            )
            if not config.algorithm.get("offline_data_file", None):
                config.algorithm.offline_data_file = offline_responses_path(config.data.train_files)
        super().__init__(config)
        self._offline_data_file = str(config.algorithm.offline_data_file)
        self._save_ref_logprobs = bool(config.algorithm.offline_save_ref_logprobs)
        self._offline_ref_logprob_cache: dict | None = None
        # When the sidecar already has complete cached ref log-probs, no reference
        # policy is needed at all: skip building/loading the ref worker.
        self._use_cached_ref_logprob = False
        if self._can_skip_reference_worker():
            self.use_reference_policy = False
            self._use_cached_ref_logprob = True
            logger.info(
                "TBRM offline: cached ref log-probs found in "
                f"{self._offline_data_file}; skipping the reference worker"
            )
        logger.info(f"TBRM offline: response sidecar is {self._offline_data_file}")

    def _offline_responses_ready(self) -> bool:
        k = offline_responses_k(self._offline_data_file)
        ref_infer_k = int(self.config.algorithm.get("ref_infer_k", 8))
        return k is not None and k == ref_infer_k

    def _offline_ref_logprobs_ready(self) -> bool:
        if not self._save_ref_logprobs:
            return False
        if not self._offline_responses_ready():
            return False
        return offline_ref_logprobs_complete(self._offline_data_file)

    def _can_skip_reference_worker(self) -> bool:
        if not self._save_ref_logprobs or not self._offline_ref_logprobs_ready():
            return False
        if self.config.algorithm.get("ref_infer_overwrite", False):
            return False
        # The per-prompt v_s1_lse / reward stats must already be in the dataset.
        return self._dataset_has_ref_stats()

    def _should_build_ref_cache(self) -> bool:
        # TBRM gates on the dataset columns; the offline algorithm must also run
        # the precompute to backfill missing cached ref log-probs.
        return super()._should_build_ref_cache() or (
            self._save_ref_logprobs and not self._offline_ref_logprobs_ready()
        )

    def on_init_end(self):
        if not self._offline_responses_ready():
            logger.info(
                "TBRM offline: no offline response sidecar (with matching k) at "
                f"{self._offline_data_file}; running the reference precompute and saving responses"
            )
            with open_dict(self.config):
                self.config.algorithm.ref_infer_overwrite = True
        super().on_init_end()
        if not self._offline_responses_ready():
            raise RuntimeError(
                "TBRM offline: the reference precompute did not produce the offline response sidecar at "
                f"{self._offline_data_file}. Ensure algorithm.offline_save_responses=True and that the "
                "precompute completed."
            )
        if self._save_ref_logprobs and not self._offline_ref_logprobs_ready():
            raise RuntimeError(
                "TBRM offline: the reference precompute did not produce complete cached ref log-probs at "
                f"{self._offline_data_file}. Ensure algorithm.offline_save_ref_logprobs=True and that the "
                "precompute completed."
            )
        # When a separate output dataset was requested but the precompute was
        # skipped (the input parquet already carries the stat columns), materialize
        # that file from the input dataset.
        output_path = self._ref_stats_output_path()
        if output_path and not os.path.exists(output_path) and self._ref_stats_in_dataset:
            self._write_ref_stats_output_from_dataset()
        # The precompute may have just filled/backfilled the cache in this run; make
        # sure the trainer consumes it (skips the ref forward) even if the ref worker
        # had to be built for the precompute.
        self._use_cached_ref_logprob = self._offline_ref_logprobs_ready()
        self._offline_ref_logprob_cache = None

    def _get_offline_ref_logprob_cache(self) -> dict:
        if self._offline_ref_logprob_cache is None:
            self._offline_ref_logprob_cache = load_offline_ref_logprobs(self._offline_data_file)
            logger.info(
                f"TBRM offline: loaded cached ref log-probs for "
                f"{len(self._offline_ref_logprob_cache)} prompts from {self._offline_data_file}"
            )
        return self._offline_ref_logprob_cache

    def _compute_ref_log_prob(self, batch, metrics):
        """Read ``ref_log_prob`` from the offline sidecar instead of the ref worker."""
        if not self._use_cached_ref_logprob:
            return super()._compute_ref_log_prob(batch, metrics=metrics)

        fields = ["responses", "raw_prompt"]
        if self._has_data_source:
            fields.append("data_source")
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        raw_prompts = list(data["raw_prompt"])
        data_sources = list(data["data_source"]) if self._has_data_source else [""] * len(batch)
        prompt_keys = build_stable_prompt_keys(raw_prompts, data_sources)

        responses = data["responses"]
        resp_lens = responses.offsets().diff().tolist() if responses.is_nested else None
        cache = self._get_offline_ref_logprob_cache()
        ref_logprobs = []
        for pos, (prompt_key, batch_key) in enumerate(zip(prompt_keys, batch.keys, strict=True)):
            entries = cache.get(prompt_key)
            response_len = resp_lens[pos] if resp_lens is not None else None
            if not entries:
                # Synthetic DP-balancing rows are not part of the offline dataset;
                # they are zero-masked in the loss, so a zero ref_log_prob is fine.
                if batch.tags[pos].get("is_padding", False):
                    ref_logprobs.append(torch.zeros(response_len or 0, dtype=torch.float32))
                    continue
                raise KeyError(
                    f"TBRM offline: no cached ref log-probs for prompt "
                    f"(data_source={prompt_key[0]!r}, prompt={prompt_key[1][:80]}...). "
                    "Set algorithm.ref_infer_overwrite=true to re-run the precompute."
                )
            # Keys are {uid}_{session_id}_{index}; the offline agent loop picks
            # entry[session_id % len(entry)].
            session_id = int(batch_key.rsplit("_", 2)[1])
            logprob = torch.as_tensor(entries[session_id % len(entries)], dtype=torch.float32)
            if response_len is not None:
                logprob = logprob[:response_len]
            ref_logprobs.append(logprob)

        nested = torch.nested.as_nested_tensor(ref_logprobs, layout=torch.jagged)
        output = TensorDict({"ref_log_prob": nested}, batch_size=len(batch))
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        return batch
