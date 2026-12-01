"""verl SFT trainer entry point with one patch, for multi-GPU runs of Qwen3.5 in the verl 0.9.0 container.

verl initialises the model on non-zero ranks with accelerate.init_empty_weights (meta tensors) whenever
config.tie_word_embeddings is false; with transformers 5.5.3 that path fails for Qwen3.5
(TypeError: Parameter.__new__ got an unexpected keyword argument '_is_hf_initialized'). Here every rank loads the real
weights on CPU instead (19 GB of host memory per rank; FSDP then shards them as usual).

    torchrun --nproc_per_node=N train/sft_entry.py <hydra overrides as for verl.trainer.sft_trainer>
"""
import torch

import verl.utils.fsdp_utils as _fu


def _cpu_init(use_meta_tensor=True, mesh=None):  # noqa: ARG001
    return lambda: torch.device("cpu")


_fu.get_init_weight_context_manager = _cpu_init
import verl.workers.engine.fsdp.transformer_impl as _ti  # noqa: E402

if hasattr(_ti, "get_init_weight_context_manager"):
    _ti.get_init_weight_context_manager = _cpu_init

from verl.trainer.sft_trainer import main  # noqa: E402

if __name__ == "__main__":
    main()
