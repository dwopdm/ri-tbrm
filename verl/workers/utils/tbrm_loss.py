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
TBRM (Trajectory-level Bellman Residual Minimization) loss.

Ported from verl/tbrm (commit c0deb75) to the V1 engine-worker architecture.

TBRM is a critic-free RL objective: the policy's v_s1_lse (logsumexp over the
vocab of the logits predicting the first response token) is regressed onto the
trajectory-level reward. The reference-policy statistics
(``traj_level_rewards_ref``, ``v_s1_lse_ref``) are precomputed by the trainer
over the whole dataset (k samples per prompt from the reference policy) and
attached to each training batch.

The KL term against the reference log-probs is kept as a *metric only*; it is
not part of the Bellman target (matching the committed TBRM implementation).

``tbrm_loss_type='sao_token'`` selects the SAO-token actor loss instead of a
Bellman-residual regression:

    L = L_PPO + L_U,   L_U = -(1/M) sum_t sg(A_t) * beta * [U_theta(s_t) - U_ref(s_t)]

with per-token suffix advantages

    A_t = R - B_t - beta * [U_0(s_t) - U_ref(s_t)] - beta * S_t,
    S_t = sum_{j>=t} [log pi_0(a_j|s_j) - log pi_ref(a_j|s_j)].

``B_t`` is the frozen per-prompt ``reward_ref`` baseline
(``traj_level_rewards_ref``), ``pi_0`` / ``U_0`` are the batch-start actor
(``prox_logp`` / ``tbrm_u_prox``), and ``U_ref(s_t)`` is the per-token reference
log-partition (``ref_logsumexp``).  The PPO term uses the standardized ``A_t``
and the DIS behavior weight; ``L_U`` uses the raw ``A_t`` (``sao_u_grad``) and
keeps every valid action.
"""

import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType, Metric
from verl.utils.torch_functional import masked_mean, masked_sum
from verl.workers.config import ActorConfig
from verl.workers.utils.padding import no_padding_2_padding


def compute_lse(logits: torch.Tensor) -> torch.Tensor:
    """logsumexp over the vocab dimension (kept for API parity with verl.tbrm.core_algos)."""
    assert len(logits.shape) == 2
    return torch.logsumexp(logits, dim=1)


def compute_policy_brm_loss(
    log_prob,
    ref_log_prob,
    traj_level_rewards,
    traj_level_rewards_ref,
    v_s1_lse,
    v_s1_lse_ref,
    kl_coef,
    eos_mask,
    lambda_ref=1.0,
):
    """BRM Bellman-residual loss.

    ``lambda_ref`` scales the reference trajectory-reward term.  The original
    BRM loss is recovered with ``lambda_ref=1.0``; the lambda-BRM variant uses a
    configurable value (e.g. 1.5 or 0.5):

        value = kl_coef * (v_s1_lse - v_s1_lse_ref) + lambda_ref * traj_level_rewards_ref
        loss  = (value - traj_level_rewards + kl_coef * kl) ** 2

    KL is retained as a metric only; it is not part of the Bellman target.
    """
    assert log_prob.shape == ref_log_prob.shape == eos_mask.shape
    kl = masked_sum(log_prob - ref_log_prob, eos_mask, axis=-1)
    # KL is retained as a metric; it is not part of the Bellman target.
    target = v_s1_lse - v_s1_lse_ref
    losses = (kl_coef * target + lambda_ref * traj_level_rewards_ref - traj_level_rewards + kl_coef * kl) ** 2
    return torch.mean(losses), torch.mean(kl)

def compute_policy_tbrm_loss(
    log_prob,
    ref_log_prob,
    traj_level_rewards,
    v_s1_lse,
    kl_coef,
    eos_mask,
    v_s1_lse_ref,
    loss_type="tbrm",
):
    """TBRM Bellman-residual loss (verbatim from verl/tbrm/core_algos.py, commit c0deb75).

    KL is retained as a metric only; it is not part of the Bellman target.
    
    Args:
        loss_type: 'tbrm' (simplified, no ref stats) or 'reval' (uses v_s1_lse_ref)
    """
    assert log_prob.shape == ref_log_prob.shape == eos_mask.shape
    kl = masked_sum(log_prob - ref_log_prob, eos_mask, axis=-1)
    # KL is retained as a metric; it is not part of the Bellman target.
    
    if loss_type == "reval":
        # REVAL loss: uses v_s1_lse_ref but different combination
        assert v_s1_lse_ref is not None, "REVAL loss requires v_s1_lse_ref"
        target = v_s1_lse - v_s1_lse_ref
        losses = (kl_coef * target  - traj_level_rewards + kl_coef * kl) ** 2
    else:
        # TBRM loss: simplified, no ref stats
        target = v_s1_lse
        losses = (kl_coef * target  - traj_level_rewards + kl_coef * kl) ** 2
    
    return torch.mean(losses), torch.mean(kl)
def compute_policy_reval_loss(
    log_prob,
    ref_log_prob,
    traj_level_rewards,
    v_s1_lse,
    v_s1_lse_ref,
    kl_coef,
    eos_mask,
):
    """TBRM Bellman-residual loss (verbatim from verl/tbrm/core_algos.py, commit c0deb75).

    KL is retained as a metric only; it is not part of the Bellman target.
    """
    assert log_prob.shape == ref_log_prob.shape == eos_mask.shape
    kl = masked_sum(log_prob - ref_log_prob, eos_mask, axis=-1)
    # KL is retained as a metric; it is not part of the Bellman target.
    target = v_s1_lse - v_s1_lse_ref
    losses = (kl_coef * target  - traj_level_rewards + kl_coef * kl) ** 2
    return torch.mean(losses), torch.mean(kl)

def extract_v_s1_lse(model_output_logsumexp, data: TensorDict) -> torch.Tensor:
    """Per-sample v_s1_lse: logsumexp of the logits row predicting the FIRST response token.

    ``model_output_logsumexp`` is the per-token logsumexp over the vocab
    dimension (nested tensor over the full sequence). ``no_padding_2_padding``
    left-shifts by one token and slices the response region, so its first
    column is exactly the logits row predicting the first response token.
    """
    response_logsumexp = no_padding_2_padding(model_output_logsumexp, data)  # (bsz, max_response_len)
    return response_logsumexp[:, 0]


def _masked_suffix_sum(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Sum over valid tokens from position ``t`` to the end of each response row."""
    return values.masked_fill(~mask, 0.0).flip(-1).cumsum(-1).flip(-1).masked_fill(~mask, 0.0)


def _global_token_mean(loss_mat, mask, batch_num_tokens, dp_size) -> torch.Tensor:
    """Token-mean over the global mini-batch.

    FSDP averages gradients across DP ranks, so each rank scales its local token
    sum by ``dp_size / batch_num_tokens`` (``batch_num_tokens`` is the all-reduced
    count of valid tokens over the global mini-batch, same convention as
    ``agg_loss(loss_agg_mode='token-mean')``).
    """
    token_sum = masked_sum(loss_mat, mask)
    if batch_num_tokens is not None and float(batch_num_tokens) > 0:
        return token_sum / float(batch_num_tokens) * float(dp_size)
    return token_sum / mask.sum().clamp_min(1)


def compute_sao_token_advantages(
    prox_logp,
    tbrm_u_prox,
    ref_log_prob,
    ref_logsumexp,
    traj_level_scores,
    traj_level_rewards_ref,
    eos_mask,
    kl_coef,
    *,
    adv_eps=1e-8,
):
    """SAO-token per-token suffix advantages and log-partition coefficients.

    All token tensors are padded ``[bsz, max_response_len]`` and aligned with the
    response mask.  ``kl_coef`` is beta in reward units.  With ``pi_0`` /
    ``U_0`` the batch-start actor (``prox_logp`` / ``tbrm_u_prox``), ``pi_ref`` /
    ``U_ref`` the reference policy and ``B_t = traj_level_rewards_ref`` the
    frozen per-prompt ``reward_ref`` baseline (broadcast over the response)::

        S_t = sum_{j>=t} [log pi_0(a_j|s_j) - log pi_ref(a_j|s_j)]
        A_t = R - B_t - beta * [U_0(s_t) - U_ref(s_t)] - beta * S_t

    Returns a dict with:

    * ``raw_advantages``: ``A_t`` (masked, no gradient);
    * ``advantages``: ``A_t`` standardized over all valid tokens (PPO term);
    * ``sao_u_grad``: ``-beta * A_t`` (raw coefficient of ``L_U``);
    * ``suffix_log_ratio`` / ``correction`` and the standardization stats.
    """
    mask = eos_mask.bool()
    prox_logp = prox_logp.float()
    ref_logp = ref_log_prob.float()
    prox_u = tbrm_u_prox.float()
    ref_u = ref_logsumexp.float()
    beta = float(kl_coef)

    log_ratio = (prox_logp - ref_logp).masked_fill(~mask, 0.0)
    suffix_log_ratio = _masked_suffix_sum(log_ratio, mask)
    correction = (prox_u - ref_u).masked_fill(~mask, 0.0)
    rewards = traj_level_scores.float().reshape(-1, 1)
    baseline = traj_level_rewards_ref.float().reshape(-1, 1)
    raw_advantages = (rewards - baseline - beta * (correction + suffix_log_ratio)).masked_fill(~mask, 0.0)

    with torch.no_grad():
        m = mask.to(raw_advantages.dtype)
        denom = m.sum().clamp_min(1.0)
        mean = (raw_advantages * m).sum() / denom
        centered = (raw_advantages - mean).masked_fill(~mask, 0.0)
        var = (centered.square() * m).sum() / denom
        std = torch.sqrt(var + float(adv_eps))
        advantages = (centered / std).masked_fill(~mask, 0.0)
        sao_u_grad = (-beta * raw_advantages).masked_fill(~mask, 0.0)

    return {
        "advantages": advantages,
        "raw_advantages": raw_advantages,
        "sao_u_grad": sao_u_grad,
        "suffix_log_ratio": suffix_log_ratio,
        "correction": correction,
        "advantage_mean": mean,
        "advantage_std": std,
    }


def compute_policy_sao_token_loss(
    log_prob,
    log_partition,
    prox_logp,
    ref_logsumexp,
    ref_log_prob,
    advantages,
    sao_u_grad,
    eos_mask,
    *,
    eps_clip_low=0.3,
    eps_clip_high=5.0,
    dis_lower=0.3,
    dis_upper=5.0,
    rollout_log_prob=None,
    batch_num_tokens=None,
    dp_size=1,
):
    """SAO-token actor loss ``L = L_PPO + L_U`` (following the ``ppo_loss`` contract).

    ``log_prob`` = current ``log pi_theta(a_t|s_t)`` and ``log_partition`` =
    current per-token ``U_theta(s_t)`` (both differentiable).  ``prox_logp`` and
    ``ref_logsumexp`` are the detached batch-start actor and reference log
    partitions; ``advantages`` (standardized) and ``sao_u_grad = -beta * A_t``
    are prepared by the trainer::

        ratio_t = exp(log pi_theta(a_t|s_t) - prox_logp_t)
        L_PPO   = (1/M) sum_t w_t * max(-A_hat_t * ratio_t,
                                        -A_hat_t * clip(ratio_t, 1-eps_low, 1+eps_high))
        L_U     = (1/M) sum_t sg(sao_u_grad_t) * [U_theta(s_t) - U_ref(s_t)]

    The ratio is 1 at the start of the (single) full-batch update, where
    ``prox_logp == log_prob.detach()``; the clipped surrogate is kept so the
    loss matches the SAO-token PPO form.  DIS: the PPO term is weighted by the
    behavior importance weight ``w_t = pi_prox / pi_behave =
    exp(prox_logp - rollout_log_prob)`` for tokens inside ``[dis_lower, dis_upper]``
    and zeroed outside; ``L_U`` keeps every valid action.  ``M`` is the global
    number of valid action tokens (``batch_num_tokens * dp_size`` scaling matches
    verl's ``token-mean`` aggregation).  Returns ``(loss, kl, stats)``.
    """
    mask = eos_mask.bool()
    prox = prox_logp.detach().float()
    logp = log_prob.float()
    adv = advantages.detach().float()
    u_ref = ref_logsumexp.detach().float()
    coef = sao_u_grad.detach().float()

    log_ratio = (logp - prox).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - float(eps_clip_low), 1.0 + float(eps_clip_high))
    pg_unclipped = -adv * ratio
    pg_clipped = -adv * clipped_ratio
    pg_loss_mat = torch.maximum(pg_unclipped, pg_clipped)

    if rollout_log_prob is not None:
        behave_logp = rollout_log_prob.detach().float()
        behave_ratio = torch.exp((prox - behave_logp).clamp(-20.0, 20.0))
        behave_ratio = torch.where(torch.isfinite(behave_ratio), behave_ratio, torch.zeros_like(behave_ratio))
        dis_keep = (behave_ratio >= float(dis_lower)) & (behave_ratio <= float(dis_upper)) & mask
        dis_weight = torch.where(dis_keep, behave_ratio, torch.zeros_like(behave_ratio))
    else:
        dis_keep = mask
        dis_weight = mask.to(pg_loss_mat.dtype)
    pg_loss_mat = (pg_loss_mat * dis_weight).masked_fill(~mask, 0.0)

    # Log-partition correction L_U: gradient only through the current U_theta.
    value_correction = (log_partition.float() - u_ref).masked_fill(~mask, 0.0)
    partition_loss_mat = (coef * value_correction).masked_fill(~mask, 0.0)

    loss = _global_token_mean(pg_loss_mat + partition_loss_mat, mask, batch_num_tokens, dp_size)

    with torch.no_grad():
        ref_logp = ref_log_prob.detach().float()
        kl = masked_sum((logp.detach() - ref_logp).masked_fill(~mask, 0.0), mask, axis=-1).mean()
        stats = {
            "pg_loss": pg_loss_mat.detach(),
            "partition_loss": partition_loss_mat.detach(),
            "clip_mask": (pg_unclipped.detach() < pg_clipped.detach()) & mask & dis_keep,
            "dis_keep": dis_keep,
            "importance_weight": ratio.detach(),
            "dis_weight": dis_weight.detach(),
            "value_correction": value_correction.detach(),
        }
    return loss, kl, stats


def tbrm_loss(config: ActorConfig, model_output, data: TensorDict, dp_group=None, kl_coef=None):
    """TBRM loss following the ``ppo_loss`` contract.

    Returns ``(loss, metrics)``. The loss is normalized over the global
    mini-batch sample count (same convention as ``ppo_loss``'s global token
    normalization), so the gradient accumulated across micro-batches and DP
    ranks equals the gradient of the global mean.
    """
    if "logsumexp" not in model_output:
        raise RuntimeError(
            "tbrm_loss requires model_output['logsumexp']: set calculate_logsumexp=True "
            "in the batch metadata before update_actor."
        )

    log_prob = no_padding_2_padding(model_output["log_probs"], data)
    response_logsumexp = no_padding_2_padding(model_output["logsumexp"], data)  # (bsz, max_response_len)
    # [:, 0] is the first response-token log-partition, i.e. extract_v_s1_lse(...).
    v_s1_lse = response_logsumexp[:, 0]

    # global batch info for loss aggregation (same convention as ppo_loss).
    # Read BEFORE the field selection below (select drops non-tensor entries).
    dp_size = data["dp_size"]
    global_batch_size = data["global_batch_size"]
    config.global_batch_info["dp_size"] = dp_size
    config.global_batch_info["batch_num_tokens"] = data["batch_num_tokens"]
    config.global_batch_info["global_batch_size"] = global_batch_size
    config.global_batch_info["loss_scale_factor"] = config.loss_scale_factor

    if (
        dp_size > 1
        or data["batch_num_tokens"] is not None
        or global_batch_size is not None
        or config.loss_scale_factor is not None
    ):
        metric_aggregation = AggregationType.SUM
    else:
        metric_aggregation = AggregationType.MEAN

    metrics = {}

    # kl_coef arrives via batch metadata; read it before the field selection below
    # (select drops non-tensor entries).
    if kl_coef is None:
        kl_coef = tu.get_non_tensor_data(data=data, key="kl_coef", default=0.0)

    # Get loss type from config (default to 'brm' for backward compatibility)
    loss_type = getattr(config, 'tbrm_loss_type', 'brm')
    # lambda-BRM keeps the BRM structure but scales the reference-reward term:
    #   value = kl_coef * (v_s1_lse - v_s1_lse_ref) + lambda * traj_level_rewards_ref
    # Original BRM is the lambda=1.0 special case.
    #
    # 'rollout_brm' is BRM whose reference statistics are NOT precomputed with
    # the initial policy. Instead, the trainer freezes, per prompt, the reward
    # mean of the first on-policy rollout group and the actor's v_s1_lse at that
    # rollout, and persists both in the dataset:
    #   value = kl_coef * (v_s1_lse - v_s1_lse_rollout) + rollout_reward_mean
    # The anchor terms are then immutable; only v_s1_lse keeps moving with the
    # policy. The loss form is identical to BRM (lambda_ref == 1).
    lambda_brm_lambda = float(getattr(config, 'lambda_brm_lambda', 1.0))
    lambda_ref = lambda_brm_lambda if loss_type == "lambda_brm" else 1.0
    uses_ref_stats = loss_type in ("brm", "lambda_brm", "rollout_brm")

    # Optional calibration fields added by the TBRM trainer
    # (``_attach_tbrm_ref_stats``): per-prompt mean of the current rollout
    # rewards and a mask that excludes synthetic padding rows. They are absent
    # for trainers that build batches without these fields (e.g. off-policy),
    # in which case the calibration metric is simply skipped.
    calibration_fields = [
        name for name in ("rollout_reward_group_mean", "metric_mask") if name in data.keys()
    ]

    sao_token_stats = None
    if loss_type == "sao_token":
        # SAO-token: suffix advantages ``advantages`` (standardized) and
        # ``sao_u_grad = -beta * A_t`` (raw) are prepared by the trainer; the
        # batch-start actor stats come from prox_logp / tbrm_u_prox and the
        # reference per-token log-partition from ref_logsumexp.
        fields = [
            "response_mask",
            "ref_log_prob",
            "prox_logp",
            "ref_logsumexp",
            "advantages",
            "sao_u_grad",
        ]
        if "rollout_log_probs" in data.keys():
            fields.append("rollout_log_probs")
        data = data.select(*fields).to_padded_tensor()
        response_mask = data["response_mask"].to(bool)
        ref_log_prob = data["ref_log_prob"]
        rollout_log_prob = data["rollout_log_probs"] if "rollout_log_probs" in data.keys() else None
        loss, kl, sao_token_stats = compute_policy_sao_token_loss(
            log_prob=log_prob,
            log_partition=response_logsumexp,
            prox_logp=data["prox_logp"],
            ref_logsumexp=data["ref_logsumexp"],
            ref_log_prob=ref_log_prob,
            advantages=data["advantages"],
            sao_u_grad=data["sao_u_grad"],
            eos_mask=response_mask,
            eps_clip_low=float(getattr(config, "sao_token_eps_clip_low", 0.3)),
            eps_clip_high=float(getattr(config, "sao_token_eps_clip_high", 5.0)),
            dis_lower=float(getattr(config, "sao_token_dis_lower", 0.3)),
            dis_upper=float(getattr(config, "sao_token_dis_upper", 5.0)),
            rollout_log_prob=rollout_log_prob,
            batch_num_tokens=config.global_batch_info.get("batch_num_tokens"),
            dp_size=dp_size,
        )
    # For 'brm' / 'lambda_brm' loss types, use the reference-statistics path.
    elif uses_ref_stats:
        fields = [
            "response_mask",
            "ref_log_prob",
            "traj_level_scores",
            "traj_level_rewards_ref",
            "v_s1_lse_ref",
            *calibration_fields,
        ]
        data = data.select(*fields).to_padded_tensor()
        response_mask = data["response_mask"].to(bool)
        ref_log_prob = data["ref_log_prob"]
        traj_level_rewards = data["traj_level_scores"]
        traj_level_rewards_ref = data["traj_level_rewards_ref"]
        v_s1_lse_ref = data["v_s1_lse_ref"]

        loss, kl = compute_policy_brm_loss(
            log_prob=log_prob,
            ref_log_prob=ref_log_prob,
            traj_level_rewards=traj_level_rewards,
            traj_level_rewards_ref=traj_level_rewards_ref,
            v_s1_lse=v_s1_lse,
            v_s1_lse_ref=v_s1_lse_ref,
            kl_coef=kl_coef,
            eos_mask=response_mask,
            lambda_ref=lambda_ref,
        )
    else:
        # For 'tbrm' and 'reval' loss types, we still need ref_log_prob for KL metric
        fields = ["response_mask", "ref_log_prob", "traj_level_scores", *calibration_fields]
        if loss_type == "reval":
            fields.append("v_s1_lse_ref")
        data = data.select(*fields).to_padded_tensor()
        response_mask = data["response_mask"].to(bool)
        ref_log_prob = data["ref_log_prob"]
        traj_level_rewards = data["traj_level_scores"]
        v_s1_lse_ref = data["v_s1_lse_ref"] if "v_s1_lse_ref" in data.keys() else None

        loss, kl = compute_policy_tbrm_loss(
            log_prob=log_prob,
            ref_log_prob=ref_log_prob,
            traj_level_rewards=traj_level_rewards,
            v_s1_lse=v_s1_lse,
            kl_coef=kl_coef,
            eos_mask=response_mask,
            v_s1_lse_ref=v_s1_lse_ref,
            loss_type=loss_type,
        )

    # Normalize over the global mini-batch sample count: each micro-batch
    # contributes a partial sum, so the gradient accumulated across
    # micro-batches and DP ranks is the gradient of the global mean.
    # SAO-token is already normalized by the global valid-token count inside
    # compute_policy_sao_token_loss.
    if loss_type != "sao_token" and global_batch_size:
        loss = loss * (data.shape[0] * dp_size / global_batch_size)

    # NOTE: metric keys are bare — the trainer's _update_actor renames them with
    # the "actor/" prefix (rename_dict(output["metrics"], "actor/")).
    metrics["loss"] = Metric(value=loss.detach(), aggregation=metric_aggregation)
    metrics["kl"] = Metric(value=kl.detach(), aggregation=AggregationType.MEAN)
    metrics["v_s1_lse"] = Metric(value=v_s1_lse.detach().mean(), aggregation=AggregationType.MEAN)
    if uses_ref_stats:
        metrics["v_s1_lse_ref"] = Metric(value=v_s1_lse_ref.detach().mean(), aggregation=AggregationType.MEAN)
    if loss_type == "lambda_brm":
        metrics["lambda_brm_lambda"] = Metric(
            value=v_s1_lse.new_tensor(float(lambda_brm_lambda)), aggregation=AggregationType.MEAN
        )
    if sao_token_stats is not None:
        batch_num_tokens = config.global_batch_info.get("batch_num_tokens")

        def _sao_metric(mat):
            return _global_token_mean(mat, response_mask, batch_num_tokens, dp_size)

        metrics["sao_token_pg_loss"] = Metric(
            value=_sao_metric(sao_token_stats["pg_loss"]), aggregation=metric_aggregation
        )
        metrics["sao_token_partition_loss"] = Metric(
            value=_sao_metric(sao_token_stats["partition_loss"]), aggregation=metric_aggregation
        )
        metrics["sao_token_clip_frac"] = Metric(
            value=_sao_metric(sao_token_stats["clip_mask"].to(torch.float32)), aggregation=metric_aggregation
        )
        metrics["sao_token_dis_mask_ratio"] = Metric(
            value=_sao_metric((response_mask & ~sao_token_stats["dis_keep"]).to(torch.float32)),
            aggregation=metric_aggregation,
        )
        metrics["sao_token_importance_weight"] = Metric(
            value=_sao_metric(sao_token_stats["importance_weight"]), aggregation=metric_aggregation
        )
        metrics["sao_token_dis_weight"] = Metric(
            value=_sao_metric(sao_token_stats["dis_weight"]), aggregation=metric_aggregation
        )
        metrics["sao_token_value_correction"] = Metric(
            value=_sao_metric(sao_token_stats["value_correction"]), aggregation=metric_aggregation
        )

    # Calibration metric: mean squared difference between the method's
    # parameterized value and the per-prompt mean of the current rollout
    # rewards.  The parameterized value follows each loss's Bellman target:
    #   brm:         kl_coef * (v_s1_lse - v_s1_lse_ref) + traj_level_rewards_ref
    #   lambda_brm:  kl_coef * (v_s1_lse - v_s1_lse_ref) + lambda * traj_level_rewards_ref
    #   rollout_brm: kl_coef * (v_s1_lse - v_s1_lse_rollout) + rollout_reward_mean
    #                (the trainer fills traj_level_rewards_ref / v_s1_lse_ref
    #                 with the immutable first-rollout anchor)
    #   reval:       kl_coef * (v_s1_lse - v_s1_lse_ref)
    #   tbrm:        kl_coef * v_s1_lse
    if "rollout_reward_group_mean" in data.keys() and "metric_mask" in data.keys():
        with torch.no_grad():
            reward_mean = data["rollout_reward_group_mean"].to(torch.float32)
            mask = data["metric_mask"].to(torch.float32)
            v_s1_lse_f32 = v_s1_lse.detach().to(torch.float32)
            if uses_ref_stats:
                v_s1_lse_ref_f32 = v_s1_lse_ref.detach().to(torch.float32)
                param_value = (
                    kl_coef * (v_s1_lse_f32 - v_s1_lse_ref_f32)
                    + lambda_ref * traj_level_rewards_ref.to(torch.float32)
                )
            elif loss_type == "reval":
                assert v_s1_lse_ref is not None, "REVAL value metric requires v_s1_lse_ref"
                v_s1_lse_ref_f32 = v_s1_lse_ref.detach().to(torch.float32)
                param_value = kl_coef * (v_s1_lse_f32 - v_s1_lse_ref_f32)
            else:
                param_value = kl_coef * v_s1_lse_f32
            mask_sum = mask.sum().clamp_min(1.0)
            metrics["param_value_reward_mse"] = Metric(
                value=(((param_value - reward_mean) ** 2) * mask).sum() / mask_sum,
                aggregation=AggregationType.MEAN,
            )
            metrics["param_value_mean"] = Metric(
                value=(param_value * mask).sum() / mask_sum, aggregation=AggregationType.MEAN
            )
            metrics["rollout_reward_group_mean"] = Metric(
                value=(reward_mean * mask).sum() / mask_sum, aggregation=AggregationType.MEAN
            )

    metrics["log_prob"] = Metric(
        value=masked_mean(log_prob.detach(), response_mask), aggregation=AggregationType.MEAN
    )
    metrics["ref_log_prob"] = Metric(
        value=masked_mean(ref_log_prob.detach(), response_mask), aggregation=AggregationType.MEAN
    )

    return loss, metrics
