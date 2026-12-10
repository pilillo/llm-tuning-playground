"""LLM fine-tuning playground: SFT, DPO and GRPO with LoRA, driven by YAML configs."""

import os


def _disable_hub_kernels_on_old_gpus() -> None:
    """transformers may download pre-built "hub kernels" and then fail on GPUs they weren't built for,
    instead of falling back to PyTorch. They target compute capability 7.0+, so turn them off below that.
    Runs before transformers is imported; an explicit USE_HUB_KERNELS setting always wins."""
    if "USE_HUB_KERNELS" in os.environ:
        return
    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7:
            os.environ["USE_HUB_KERNELS"] = "NO"
    except Exception:  # never block import over this
        pass


_disable_hub_kernels_on_old_gpus()
