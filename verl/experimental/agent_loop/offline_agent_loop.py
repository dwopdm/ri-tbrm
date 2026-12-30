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

"""Offline agent loop: replays responses pre-sampled by the reference policy.

The TBRM offline algorithm samples ``k`` responses per prompt ONCE (see the
``ref_infer`` precompute in ``verl/trainer/ppo/v1/tbrm_trainer.py``) and persists
them to ``<train_file>.tbrm_offline_responses.pt``. Training then consumes a
fixed dataset: this agent loop maps each prompt to its stored responses (one per
``session_id``) instead of calling the rollout server, so the actor only ever
updates through the BRM loss on those trajectories.

Prompts missing from the sidecar (e.g. the validation split, which is not part
of the offline precompute) fall back to the regular single-turn generation.
"""

import logging
import os
from typing import Any

from verl.experimental.agent_loop.agent_loop import AgentLoopOutput, register
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.offline_data import build_stable_prompt_keys, encode_chat_prompt, load_offline_responses
from verl.utils.rollout_trace import rollout_trace_op

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# file path -> (mtime, key -> k response token-id lists); one load per worker process.
_OFFLINE_RESPONSES_CACHE: dict[str, tuple[float | None, dict]] = {}


def get_offline_responses(path: str) -> dict:
    """Load (and process-cache) the offline response sidecar."""
    if not path:
        return {}
    mtime = os.path.getmtime(path) if os.path.exists(path) else None
    cached = _OFFLINE_RESPONSES_CACHE.get(path)
    if cached is not None and cached[0] == mtime:
        return cached[1]
    responses = load_offline_responses(path)
    _OFFLINE_RESPONSES_CACHE[path] = (mtime, responses)
    logger.info(f"offline agent loop: loaded {len(responses)} prompts from {path}")
    return responses


@register("offline_agent")
class OfflineAgentLoop(SingleTurnAgentLoop):
    """Single-turn agent loop that replays precomputed offline responses when available."""

    def _lookup_response(self, kwargs: dict) -> list[int] | None:
        path = self.config.algorithm.get("offline_data_file", None)
        if not path:
            return None
        responses = get_offline_responses(str(path))
        raw_prompt = kwargs.get("raw_prompt")
        if raw_prompt is None or not responses:
            return None
        raw_prompt = list(raw_prompt)
        key = build_stable_prompt_keys([raw_prompt], [kwargs.get("data_source", "")])[0]
        entry = responses.get(key)
        if not entry:
            return None
        session_id = int(kwargs.get("session_id", 0))
        stored = entry[session_id % len(entry)]
        return stored.tolist() if hasattr(stored, "tolist") else list(stored)

    @rollout_trace_op
    async def run(self, sampling_params: dict[str, Any], priority: int = 0, **kwargs) -> AgentLoopOutput:
        stored_response = self._lookup_response(kwargs)
        if stored_response is None:
            # Not part of the offline dataset (e.g. validation): normal generation.
            return await super().run(sampling_params, priority=priority, **kwargs)

        response_length = self.response_length
        max_tokens = sampling_params.get("max_tokens")
        if max_tokens is not None:
            response_length = max(response_length, int(max_tokens))

        messages = list(kwargs["raw_prompt"])
        prompt_ids = encode_chat_prompt(self.tokenizer, messages)
        response_ids = stored_response[:response_length]

        output = AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=[1] * len(response_ids),
            response_logprobs=None,
            multi_modal_data=None,
            mm_processor_kwargs=None,
            num_turns=1,
            metrics={},
            extra_fields={},
        )
        output.extra_fields.update({"turn_scores": [], "tool_rewards": []})
        return output
