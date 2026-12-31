# Copyright 2026 Bytedance Ltd. and/or its affiliates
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

"""CPU coverage for the SAO-token actor loss (``tbrm_loss_type='sao_token'``)."""

from types import SimpleNamespace

import pytest
import torch

from verl.workers.utils.tbrm_loss import (
    compute_policy_sao_token_loss,
    compute_sao_token_advantages,
)


def test_sao_token_advantages_match_suffix_formula():
    beta = 0.2
    mask = torch.tensor([[0, 1, 1, 0, 1, 0], [1, 1, 0, 0, 0, 0]], dtype=torch.bool)
    prox_logp = torch.tensor(
        [[0.0, -2.0, -3.0, 0.0, -1.0, 0.0], [-4.0, -5.0, 0.0, 0.0, 0.0, 0.0]]
    )
    ref_logp = torch.tensor(
        [[0.0, -2.5, -4.0, 0.0, -1.25, 0.0], [-5.5, -5.5, 0.0, 0.0, 0.0, 0.0]]
    )
    prox_u = torch.tensor(
        [[0.0, 2.0, 2.5, 0.0, -1.0, 0.0], [3.0, 3.5, 0.0, 0.0, 0.0, 0.0]]
    )
    ref_u = torch.tensor(
        [[0.0, 1.0, 2.0, 0.0, -2.0, 0.0], [1.0, 2.0, 0.0, 0.0, 0.0, 0.0]]
    )
    rewards = torch.tensor([1.0, 0.0])
    baseline = torch.tensor([0.4, 0.6])

    out = compute_sao_token_advantages(
        prox_logp, prox_u, ref_logp, ref_u, rewards, baseline, mask, beta
    )

    expected_suffix = torch.zeros_like(prox_logp)
    expected_correction = torch.zeros_like(prox_logp)
    expected_raw = torch.zeros_like(prox_logp)
    for row in range(mask.shape[0]):
        valid = mask[row].nonzero(as_tuple=False).flatten().tolist()
        for idx, t in enumerate(valid):
            future = valid[idx:]
            suffix = sum(float(prox_logp[row, j] - ref_logp[row, j]) for j in future)
            correction = float(prox_u[row, t] - ref_u[row, t])
            expected_suffix[row, t] = suffix
            expected_correction[row, t] = correction
            expected_raw[row, t] = (
                float(rewards[row]) - float(baseline[row]) - beta * (correction + suffix)
            )
    torch.testing.assert_close(out["suffix_log_ratio"], expected_suffix)
    torch.testing.assert_close(out["correction"], expected_correction)
    torch.testing.assert_close(out["raw_advantages"], expected_raw)
    torch.testing.assert_close(out["sao_u_grad"], -beta * expected_raw)

    advantages = out["advantages"]
    assert torch.count_nonzero(advantages[~mask]) == 0
    values = advantages[mask]
    torch.testing.assert_close(values.mean(), torch.tensor(0.0), atol=1e-6, rtol=0)
    torch.testing.assert_close(
        values.std(unbiased=False), torch.tensor(1.0), atol=1e-4, rtol=0
    )


def test_sao_token_loss_gradients_with_dis():
    beta = 0.5
    mask = torch.tensor([[1, 1, 1, 0]], dtype=torch.bool)
    log_prob = torch.tensor([[-1.0, -2.0, -0.5, 0.0]], requires_grad=True)
    log_partition = torch.tensor([[2.0, 2.5, 1.5, 0.0]], requires_grad=True)
    prox_logp = log_prob.detach().clone()
    ref_log_prob = prox_logp - torch.tensor([[0.5, 0.25, 1.0, 0.0]])
    ref_logsumexp = torch.tensor([[1.0, 2.0, 1.0, 0.0]])
    rewards = torch.tensor([1.0])
    baseline = torch.tensor([0.3])
    adv = compute_sao_token_advantages(
        prox_logp,
        log_partition.detach(),
        ref_log_prob,
        ref_logsumexp,
        rewards,
        baseline,
        mask,
        beta,
    )

    # Behavior ratios pi_prox / pi_behave: token 0 = 0.2 (masked), token 1 = 2.0
    # (kept, weight 2), token 2 = 10.0 (masked).  prox == current => PPO ratio 1.
    behave_ratios = torch.tensor([[0.2, 2.0, 10.0, 1.0]])
    rollout_log_prob = prox_logp - torch.log(behave_ratios)

    loss, kl, stats = compute_policy_sao_token_loss(
        log_prob=log_prob,
        log_partition=log_partition,
        prox_logp=prox_logp,
        ref_logsumexp=ref_logsumexp,
        ref_log_prob=ref_log_prob,
        advantages=adv["advantages"],
        sao_u_grad=adv["sao_u_grad"],
        eos_mask=mask,
        dis_lower=0.3,
        dis_upper=5.0,
        rollout_log_prob=rollout_log_prob,
    )

    m = mask.sum()
    expected_logp_grad = torch.zeros_like(log_prob)
    # DIS keeps only token 1, weighted by the behavior importance weight 2.0.
    expected_logp_grad[0, 1] = -adv["advantages"][0, 1] * 2.0 / m
    expected_u_grad = adv["sao_u_grad"] * mask / m

    loss.backward()
    torch.testing.assert_close(log_prob.grad, expected_logp_grad)
    torch.testing.assert_close(log_partition.grad, expected_u_grad)
    assert stats["dis_keep"].tolist() == [[False, True, False, False]]
    expected_kl = ((log_prob.detach() - ref_log_prob) * mask).sum(dim=-1).mean()
    torch.testing.assert_close(kl, expected_kl)


def test_sao_token_loss_ratio_clip_branches():
    mask = torch.ones(1, 2, dtype=torch.bool)
    prox = torch.zeros(1, 2)
    # Token 0: ratio = e^2 ~= 7.39 > 1 + 5 => clipped to 6; A_hat = +1 so the
    # clipped branch (-6) wins over the unclipped one (-7.39) and carries no grad.
    # Token 1: ratio = 1, A_hat = -1 => pg = +1, grad = +1 / M.
    log_prob = torch.tensor([[2.0, 0.0]], requires_grad=True)
    log_partition = torch.zeros(1, 2, requires_grad=True)
    advantages = torch.tensor([[1.0, -1.0]])
    sao_u_grad = torch.zeros(1, 2)
    loss, _, stats = compute_policy_sao_token_loss(
        log_prob,
        log_partition,
        prox,
        torch.zeros(1, 2),
        torch.zeros(1, 2),
        advantages,
        sao_u_grad,
        mask,
        eps_clip_low=0.3,
        eps_clip_high=5.0,
    )
    torch.testing.assert_close(loss, torch.tensor((-6.0 + 1.0) / 2))
    assert stats["clip_mask"].tolist() == [[True, False]]
    loss.backward()
    torch.testing.assert_close(log_prob.grad, torch.tensor([[0.0, 0.5]]))


def test_sao_token_loss_global_token_mean_across_micro_batches():
    mask = torch.tensor(
        [[1, 1, 1], [1, 0, 0], [1, 1, 0], [1, 1, 1]], dtype=torch.bool
    )
    total_tokens = int(mask.sum())
    torch.manual_seed(0)
    log_prob = torch.randn(4, 3)
    log_partition = torch.randn(4, 3)
    prox_logp = log_prob.clone()
    ref_logsumexp = torch.randn(4, 3)
    ref_log_prob = torch.randn(4, 3)
    advantages = torch.randn(4, 3).masked_fill(~mask, 0.0)
    sao_u_grad = torch.randn(4, 3).masked_fill(~mask, 0.0)

    def _run(sl, dp_size):
        loss, _, _ = compute_policy_sao_token_loss(
            log_prob[sl],
            log_partition[sl],
            prox_logp[sl],
            ref_logsumexp[sl],
            ref_log_prob[sl],
            advantages[sl],
            sao_u_grad[sl],
            mask[sl],
            batch_num_tokens=total_tokens,
            dp_size=dp_size,
        )
        return loss

    whole = _run(slice(None), dp_size=1)
    dp_size = 2
    micro = torch.stack([_run(slice(0, 2), dp_size), _run(slice(2, 4), dp_size)])
    # FSDP averages gradients across DP ranks: mean over ranks of the per-rank
    # (micro-batch-accumulated) loss equals the global token mean.
    torch.testing.assert_close(micro.sum() / dp_size, whole, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("with_rollout_log_prob", [False, True])
def test_sao_token_loss_unit_dis_weight_when_on_policy(with_rollout_log_prob):
    mask = torch.ones(1, 3, dtype=torch.bool)
    log_prob = torch.tensor([[-1.0, -2.0, -3.0]])
    prox = log_prob.clone()
    advantages = torch.tensor([[0.5, -0.5, 0.25]])
    rollout = prox.clone() if with_rollout_log_prob else None
    loss, _, stats = compute_policy_sao_token_loss(
        log_prob,
        torch.zeros(1, 3),
        prox,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        advantages,
        torch.zeros(1, 3),
        mask,
        rollout_log_prob=rollout,
    )
    torch.testing.assert_close(stats["dis_weight"], torch.ones(1, 3))
    torch.testing.assert_close(loss, -advantages.sum() / 3)


def test_tbrm_loss_sao_token_dispatch_on_small_batch():
    """Full tbrm_loss dispatch for ``tbrm_loss_type='sao_token'`` on a CPU TensorDict."""
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu
    from verl.workers.utils.tbrm_loss import tbrm_loss

    def _nested(rows, dtype=torch.float32):
        return torch.nested.as_nested_tensor(
            [torch.tensor(row, dtype=dtype) for row in rows], layout=torch.jagged
        )

    # Two responses of length 3 and 2.  ``no_padding_2_padding`` slices the last
    # resp_len positions before the final token, so the response-position
    # log_probs / logsumexp are the entries at prompt_end-1 .. seq_end-2.
    td = TensorDict(
        {
            "prompts": _nested([[1, 2], [3, 4, 5]], torch.int64),
            "responses": _nested([[10, 11, 12], [20, 21]], torch.int64),
            "response_mask": _nested([[1, 1, 1], [1, 1]], torch.int64),
            "ref_log_prob": _nested([[-1.6, -1.65, -1.6], [-2.9, -2.9]]),
            "ref_logsumexp": _nested([[1.0, 2.0, 1.2], [1.0, 2.0]]),
            "prox_logp": _nested([[-1.1, -1.9, -0.6], [-1.4, -2.4]]),
            "advantages": _nested([[0.5, -0.5, 0.25], [-0.4, 0.4]]),
            "sao_u_grad": _nested([[-0.1, 0.1, -0.05], [0.08, -0.08]]),
            "rollout_log_probs": _nested([[-1.0, -2.0, -0.5], [-1.5, -2.5]]),
            "traj_level_scores": torch.tensor([1.0, 0.0]),
            "traj_level_rewards_ref": torch.tensor([0.4, 0.6]),
        },
        batch_size=[2],
    )
    tu.assign_non_tensor_data(td, "dp_size", 1)
    tu.assign_non_tensor_data(td, "global_batch_size", 2)
    tu.assign_non_tensor_data(td, "batch_num_tokens", 5)
    model_output = {
        "log_probs": _nested([[-9.0, -1.0, -2.0, -0.5, -9.0], [-9.0, -9.0, -1.5, -2.5, -9.0]]),
        "logsumexp": _nested([[0.0, 2.0, 2.5, 1.0, 0.0], [0.0, 0.0, 3.0, 3.5, 0.0]]),
    }
    config = SimpleNamespace(
        tbrm_loss_type="sao_token",
        loss_scale_factor=None,
        global_batch_info={},
        lambda_brm_lambda=1.0,
        sao_token_eps_clip_low=0.3,
        sao_token_eps_clip_high=5.0,
        sao_token_dis_lower=0.3,
        sao_token_dis_upper=5.0,
    )

    loss, metrics = tbrm_loss(config, model_output, td, kl_coef=0.2)

    expected, _, _ = compute_policy_sao_token_loss(
        log_prob=torch.tensor([[-1.0, -2.0, -0.5], [-1.5, -2.5, 0.0]]),
        log_partition=torch.tensor([[2.0, 2.5, 1.0], [3.0, 3.5, 0.0]]),
        prox_logp=torch.tensor([[-1.1, -1.9, -0.6], [-1.4, -2.4, 0.0]]),
        ref_logsumexp=torch.tensor([[1.0, 2.0, 1.2], [1.0, 2.0, 0.0]]),
        ref_log_prob=torch.tensor([[-1.6, -1.65, -1.6], [-2.9, -2.9, 0.0]]),
        advantages=torch.tensor([[0.5, -0.5, 0.25], [-0.4, 0.4, 0.0]]),
        sao_u_grad=torch.tensor([[-0.1, 0.1, -0.05], [0.08, -0.08, 0.0]]),
        eos_mask=torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
        rollout_log_prob=torch.tensor([[-1.0, -2.0, -0.5], [-1.5, -2.5, 0.0]]),
        batch_num_tokens=5,
        dp_size=1,
    )
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(metrics["loss"].value, expected)
    for key in ("sao_token_pg_loss", "sao_token_partition_loss", "sao_token_clip_frac", "kl"):
        assert key in metrics
