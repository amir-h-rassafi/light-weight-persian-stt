"""Phase 3: Pure PyTorch CTC training loop and batch collation."""

from persian_stt.training.trainer import TrainConfig, collate_ctc_batch, train_loop

__all__ = ["TrainConfig", "collate_ctc_batch", "train_loop"]
