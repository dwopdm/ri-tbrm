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

"""Off-policy TBRM trainer (refreshed live reference).

Unlike the standard TBRM trainer -- which PRECOMPUTES per-prompt reference
statistics over the whole dataset with a frozen reference policy -- this trainer
treats the LIVE policy as the reference and refreshes it every rollout batch:

1. ROLLOUT (each step) -- the current policy samples a fixed batch of
   ``data.train_batch_size`` prompts x ``rollout.n`` responses (e.g.
   64 prompts x 8 = 512 trajectories). There is no whole-dataset rollout.
2. STORE REFERENCE STATS (once per step, BEFORE any gradient update) -- the
   actor runs one prompt+response forward on the batch and the following are
   persisted under the batch keys in TransferQueue:
     * ``ref_log_prob``           per-token log-prob under the pre-update policy,
     * ``v_s1_lse_ref``           per-sample v_s1_lse under the pre-update policy,
     * ``traj_level_rewards_ref`` per-prompt mean trajectory reward (group mean
                                  over the n rollout samples of that prompt).
3. MINI-BATCH UPDATE -- the actor is updated in
   ``actor.ppo_mini_batch_size * rollout.n`` trajectory mini-batches (512 / 64 =
   8 updates for the default settings) reading the stored reference statistics.
4. SYNC -- ``PPOTrainerSync.on_step_end`` pushes the updated weights to the
   rollout replicas, so the next rollout uses the latest model, which then also
   becomes the next step's reference.

No frozen reference worker is built (``use_reference_policy=False``): the
reference forward runs on the actor itself before the update, halving the model
memory relative to standard TBRM.

Select with ``trainer.v1.trainer_mode=offpolicy`` and the entry point
``verl.trainer.main_tbrm``. Keep the standard (non-offline) agent loop.
"""

import logging
import os
from functools import partial

import torch
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict

from verl.trainer.ppo.v1.tbrm_trainer import TBRMPPOTrainer
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_sync import PPOTrainerSync
from verl.utils.config import omega_conf_to_dataclass
from verl.workers.utils.padding import response_from_nested
from verl.workers.utils.tbrm_loss import extract_v_s1_lse, tbrm_loss

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


@register_trainer("offpolicy")
class OffPolicyTBRMPPOTrainer(TBRMPPOTrainer):
    """TBRM with the live policy as the reference, refreshed every rollout batch."""

    def __init__(self, config: DictConfig):
        super().__init__(config)
        # The reference is the live policy itself (captured before each update),
        # so no dedicated frozen reference worker is needed.
        self.use_reference_policy = False
        self._ref_stats_in_dataset = False
        self._ref_dataset_cache = None

    def _should_build_ref_cache(self) -> bool:
        # Never precompute over the dataset: reference statistics are refreshed
        # from the current rollout batch on every step (see _compute_ref_log_prob
        # and _attach_tbrm_ref_stats).
        return False

    def on_init_end(self):
        # Skip TBRM's whole-dataset precompute entirely and run the normal sync
        # initialization (push the loaded checkpoint to the rollout replicas).
        PPOTrainerSync.on_init_end(self)
        # data_source is optional; the stable prompt key degrades gracefully.
        self._has_data_source = "data_source" in self.train_dataset.dataframe.column_names
        # TBRM replaces the default PPO loss on the actor worker.
        actor_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.actor)
        self.actor_rollout_wg.set_loss_fn(partial(tbrm_loss, config=actor_config))
        self._ref_dataset_cache = None
        self._ref_stats_in_dataset = False
        logger.info(
            "Off-policy TBRM: live reference is refreshed from the current rollout batch every step "
            "(no dataset precompute, no frozen reference worker)"
        )

    def _compute_ref_log_prob(self, batch, metrics):
        """Capture the reference statistics under the CURRENT (pre-update) policy.

        Runs one actor forward with ``calculate_logsumexp`` and stores both the
        per-token reference log-prob (``ref_log_prob``, used for the KL metric)
        and the per-sample reference value ``v_s1_lse_ref`` (used in the BRM
        target). Because this runs before ``_update_actor_tbrm`` it captures the
        policy that generated the batch, i.e. the "latest model" reference.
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
            select_fields=["log_probs", "logsumexp", "response_mask", "prompts", "responses"],
        )
        ref_log_prob = response_from_nested(data["log_probs"], data["response_mask"])
        v_s1_lse_ref = extract_v_s1_lse(data["logsumexp"], data).to(torch.float32)

        output_td = TensorDict(
            {"ref_log_prob": ref_log_prob, "v_s1_lse_ref": v_s1_lse_ref},
            batch_size=len(batch),
        )
        tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output_td)
        return batch

    def _attach_tbrm_ref_stats(self, batch, metrics):
        """Attach ``traj_level_scores`` and the online reference reward mean.

        The reference reward for a prompt is the mean trajectory reward over its
        ``rollout.n`` rollout samples (the reference policy generated them, so
        the group mean is an unbiased estimate of its mean reward). The
        ``v_s1_lse_ref`` / ``ref_log_prob`` were stored by
        :meth:`_compute_ref_log_prob`.
        """
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["rm_scores", "response_mask"],
        )
        scores_td = data.select("rm_scores", "response_mask").to_padded_tensor(padding=0.0)
        traj_level_scores = (
            (scores_td["rm_scores"] * scores_td["response_mask"].to(torch.float32)).sum(dim=-1).to(torch.float32)
        )

        # Per-prompt group mean over the rollout samples (synthetic DP-balancing
        # rows carry a unique ``pad*`` uid and zero scores, so they get a zero ref).
        scores = traj_level_scores.tolist()
        group_sum: dict[str, float] = {}
        group_cnt: dict[str, int] = {}
        for key, score in zip(batch.keys, scores, strict=True):
            uid = key.split("_")[0]
            group_sum[uid] = group_sum.get(uid, 0.0) + float(score)
            group_cnt[uid] = group_cnt.get(uid, 0) + 1
        traj_level_rewards_ref = torch.tensor(
            [group_sum[key.split("_")[0]] / group_cnt[key.split("_")[0]] for key in batch.keys],
            dtype=torch.float32,
        )

        output = TensorDict(
            {
                "traj_level_scores": traj_level_scores,
                "traj_level_rewards_ref": traj_level_rewards_ref,
            },
            batch_size=len(batch),
        )
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        return batch
