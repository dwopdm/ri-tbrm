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
TBRM trainer entry point (V1 architecture).

Selects the registered TBRM trainer (``trainer.v1.trainer_mode=tbrm``) and runs
the standard V1 pipeline: agent-loop generation + TransferQueue replay buffer +
engine workers, with the TBRM loss and the precomputed reference statistics
(see ``verl/trainer/ppo/v1/tbrm_trainer.py``).

Usage:
    python3 -m verl.trainer.main_tbrm \\
        data.train_files=$HOME/data/tbrm_math/train.parquet \\
        data.val_files=$HOME/data/tbrm_math/test.parquet \\
        actor_rollout_ref.model.path=Qwen/Qwen2.5-Math-1.5B \\
        trainer.n_gpus_per_node=8
"""

import hydra
from omegaconf import DictConfig

from verl.trainer.main_ppo import TaskRunnerV1, run_ppo
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.utils.config import validate_config
from verl.utils.device import auto_set_device


@hydra.main(config_path="config", config_name="tbrm_trainer", version_base=None)
def main(config: DictConfig):
    """Main entry point for TBRM training with Hydra configuration management.

    Args:
        config: Hydra configuration dictionary containing training parameters.
    """
    # Automatically set `config.trainer.device = npu` when running on Ascend NPU.
    auto_set_device(config)

    # validate config
    validate_config(
        config=config,
        use_reference_policy=need_reference_policy(config),
        use_critic=need_critic(config),
    )

    run_ppo(config, task_runner_class=TaskRunnerV1)


if __name__ == "__main__":
    main()
