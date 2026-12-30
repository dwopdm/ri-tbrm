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

"""Shared helpers for the TBRM offline algorithm.

The offline algorithm decouples trajectory collection from policy optimisation:
a reference policy samples ``k`` responses per prompt ONCE, the responses are
persisted to a sidecar file, and training then replays those fixed responses
instead of generating on-policy rollouts. Both the precompute (trainer side) and
the replay (agent-loop side) must agree on the exact prompt identity and prompt
tokenization, so those live here rather than in either caller.
"""

import json
import logging
import os

import numpy as np
import torch

logger = logging.getLogger(__name__)

OFFLINE_RESPONSES_VERSION = 1
OFFLINE_RESPONSES_SUFFIX = ".tbrm_offline_responses.pt"
OFFLINE_RESPONSES_META_SUFFIX = ".meta.json"
OFFLINE_REF_LOGPROBS_KEY = "ref_logprobs"
OFFLINE_REF_LOGPROBS_COMPLETE_KEY = "ref_logprobs_complete"


def to_python(value):
    """Convert numpy scalars / 0-d arrays to plain python objects."""
    if isinstance(value, np.generic):
        return value.item()
    return value


def build_stable_prompt_keys(raw_prompts, data_sources) -> list[tuple[str, str]]:
    """Stable per-prompt identity: ``(data_source, canonical json of the chat messages)``.

    Used by both the reference precompute (dataloader batches) and the offline
    replay (agent loop) so cached responses can be matched across processes.
    """
    keys = []
    for raw_prompt, data_source in zip(raw_prompts, data_sources, strict=True):
        if isinstance(raw_prompt, np.ndarray):
            # Rows read back from parquet via pandas arrive as numpy arrays of
            # dicts; json.dumps cannot encode them (default=str would flatten
            # the whole array into one string and break key matching).
            raw_prompt = raw_prompt.tolist()
        canonical = json.dumps(to_python(raw_prompt), sort_keys=True, ensure_ascii=False, default=str)
        keys.append((str(to_python(data_source)), canonical))
    return keys


def encode_chat_prompt(tokenizer, messages) -> list[int]:
    """Chat-template tokenization returning plain token ids across transformers versions.

    transformers 4.x ``apply_chat_template(..., tokenize=True)`` returns
    ``list[int]``; transformers 5.x returns a ``BatchEncoding`` whose values are
    ``tokenizers.Encoding`` objects (token ids under ``.ids``).
    """
    encoded = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=True)
    if hasattr(encoded, "input_ids"):  # BatchEncoding
        encoded = encoded["input_ids"]
    if hasattr(encoded, "ids"):  # tokenizers.Encoding
        encoded = list(encoded.ids)
    return list(encoded)


def offline_responses_path(train_files, configured: str | None = None) -> str:
    """Resolve the offline response sidecar path (explicit override or anchored at the first train file)."""
    if configured:
        return str(configured)
    if isinstance(train_files, str):
        train_files = [train_files]
    base = train_files[0] if train_files else "train"
    return f"{base}{OFFLINE_RESPONSES_SUFFIX}"


def load_offline_responses(path: str) -> dict[tuple[str, str], list[list[int]]]:
    """Load the persisted per-prompt response lists (key -> k token-id lists)."""
    if not path or not os.path.exists(path):
        return {}
    try:
        payload = torch.load(path, weights_only=False)
        if payload.get("version") == OFFLINE_RESPONSES_VERSION:
            return payload.get("responses", {})
        logger.warning(f"offline responses sidecar {path} has unknown version; ignoring")
    except Exception as exc:
        logger.warning(f"failed to load offline responses sidecar ({exc}); ignoring")
    return {}


def offline_responses_meta_path(path: str) -> str:
    return f"{path}{OFFLINE_RESPONSES_META_SUFFIX}"


def _load_offline_responses_meta(path: str) -> dict:
    """Load the small companion metadata file ({} if absent/unreadable)."""
    if not path or not os.path.exists(path):
        return {}
    meta_path = offline_responses_meta_path(path)
    if not os.path.exists(meta_path):
        return {}
    try:
        with open(meta_path) as f:
            meta = json.load(f)
        return meta if isinstance(meta, dict) else {}
    except Exception:
        return {}


def _write_offline_responses_meta(path: str, meta: dict) -> None:
    meta_path = offline_responses_meta_path(path)
    meta_tmp = f"{meta_path}.tmp"
    with open(meta_tmp, "w") as f:
        json.dump(meta, f)
    os.replace(meta_tmp, meta_path)


def offline_responses_k(path: str) -> int | None:
    """Return the k recorded for the sidecar (None if absent/unreadable).

    Reads the small companion metadata file so callers can validate k without
    loading the (potentially multi-GB) response payload.
    """
    meta = _load_offline_responses_meta(path)
    return int(meta["k"]) if meta.get("k") is not None else None


def load_offline_ref_logprobs(path: str) -> dict[tuple[str, str], list[list[float]]]:
    """Load the persisted per-response reference log-probabilities (key -> k lists).

    Stored alongside the responses by :func:`save_offline_responses` so offline
    training can reuse the reference log-probs computed during the precompute and
    skip loading the reference policy entirely.
    """
    if not path or not os.path.exists(path):
        return {}
    try:
        payload = torch.load(path, weights_only=False)
        if payload.get("version") == OFFLINE_RESPONSES_VERSION:
            return payload.get(OFFLINE_REF_LOGPROBS_KEY, {}) or {}
        logger.warning(f"offline responses sidecar {path} has unknown version; ignoring ref logprobs")
    except Exception as exc:
        logger.warning(f"failed to load offline ref logprobs sidecar ({exc}); ignoring")
    return {}


def offline_ref_logprobs_complete(path: str) -> bool:
    """Whether the sidecar records a fully completed ref-logprob precompute."""
    return bool(_load_offline_responses_meta(path).get(OFFLINE_REF_LOGPROBS_COMPLETE_KEY, False))


def mark_offline_ref_logprobs_complete(path: str) -> None:
    """Flag the sidecar's ref-logprob cache as complete (idempotent)."""
    meta = _load_offline_responses_meta(path)
    meta[OFFLINE_REF_LOGPROBS_COMPLETE_KEY] = True
    _write_offline_responses_meta(path, meta)


def _compact_responses(responses: dict[tuple[str, str], list]) -> dict[tuple[str, str], list]:
    """Store each response as an int32 tensor so the sidecar cache stays small in memory."""
    compact = {}
    for key, entries in responses.items():
        compact[key] = [e if isinstance(e, torch.Tensor) else torch.tensor(e, dtype=torch.int32) for e in entries]
    return compact


def _compact_logprobs(logprobs: dict[tuple[str, str], list]) -> dict[tuple[str, str], list]:
    """Store each response's log-probs as a float32 tensor so the sidecar stays small in memory."""
    compact = {}
    for key, entries in logprobs.items():
        compact[key] = [e if isinstance(e, torch.Tensor) else torch.tensor(e, dtype=torch.float32) for e in entries]
    return compact


def save_offline_responses(
    path: str,
    responses: dict[tuple[str, str], list[list[int]]],
    k: int,
    ref_logprobs: dict[tuple[str, str], list[list[float]]] | None = None,
) -> None:
    """Atomically persist the per-prompt response lists (plus a tiny k metadata file).

    When ``ref_logprobs`` is given, the per-response reference log-probabilities are
    persisted alongside the token ids so offline training can skip the reference
    policy. The completion flag is left untouched (see
    :func:`mark_offline_ref_logprobs_complete`).
    """
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    payload = {"version": OFFLINE_RESPONSES_VERSION, "k": int(k), "responses": _compact_responses(responses)}
    if ref_logprobs is not None:
        payload[OFFLINE_REF_LOGPROBS_KEY] = _compact_logprobs(ref_logprobs)
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    meta = _load_offline_responses_meta(path)
    meta["version"] = OFFLINE_RESPONSES_VERSION
    meta["k"] = int(k)
    _write_offline_responses_meta(path, meta)
