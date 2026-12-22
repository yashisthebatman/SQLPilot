"""Stage 1 (QLoRA SFT) and Stage 2 (execution-guided GRPO) training entry points.

Heavy dependencies (torch/transformers/peft/trl) are imported lazily inside
functions so these modules can be imported on CPU-only machines for linting
and unit tests; they are only required when a training run actually starts.
"""
