# Copyright 2025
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

from __future__ import annotations

from typing import Any

import torch

from verl import DataProto
from verl.workers.reward_manager import register
from verl.workers.reward_manager.abstract import AbstractRewardManager


@register("precomputed")
class PrecomputedRewardManager(AbstractRewardManager):
    """
    Reward manager that directly returns token-level rewards from `data.batch["precomputed_rewards"]`.

    This is the correct way to use rollout-precomputed rewards in VERL, and avoids the mismatch where
    `custom_reward_function` is treated as a `compute_score(...)` callback by other reward managers.
    """

    def __init__(self, tokenizer=None, num_examine: int = 0, compute_score=None, reward_fn_key="data_source", **kwargs):
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score  # unused
        self.reward_fn_key = reward_fn_key  # unused
        self.kwargs = kwargs  # unused

    def __call__(self, data: DataProto, return_dict: bool = False) -> torch.Tensor | dict[str, Any]:
        if data.batch is None:
            reward = torch.zeros((0, 0), dtype=torch.float32)
            return {"reward_tensor": reward, "reward_extra_info": {}} if return_dict else reward

        if "precomputed_rewards" in data.batch.keys():
            reward_tensor = data.batch["precomputed_rewards"]
        else:
            # fallback: zeros aligned to responses
            reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)

        if return_dict:
            return {"reward_tensor": reward_tensor, "reward_extra_info": {}}
        return reward_tensor


