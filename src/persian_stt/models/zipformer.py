"""Sherpa-ONNX backend for the compact pretrained Persian Zipformer."""

from pathlib import Path

import numpy as np
import torch


class ZipformerStream:
    def __init__(self, root: Path, num_threads: int = 4):
        import sherpa_onnx

        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(root / 'tokens.txt'),
            encoder=str(root / 'streaming/encoder.int4.onnx'),
            decoder=str(root / 'decoder.int8.onnx'),
            joiner=str(root / 'joiner.int8.onnx'),
            num_threads=num_threads,
            decoding_method='modified_beam_search',
            max_active_paths=4,
        )

    def transcribe(self, waveform: torch.Tensor, *, packet_samples: int) -> str:
        """Replay one complete clip at the benchmark's packet size."""
        state = None
        for packet in waveform.split(packet_samples):
            _, state = self.stream_step(packet, state)
        text, _ = self.finish_stream(state)
        return text

    def _decode_ready(self, state):
        while self.recognizer.is_ready(state):
            self.recognizer.decode_stream(state)
        return self.recognizer.get_result(state).strip(), state

    def stream_step(self, chunk_16k: torch.Tensor, state=None):
        if state is None:
            state = self.recognizer.create_stream()
        state.accept_waveform(16000, chunk_16k.detach().cpu().float().contiguous().numpy())
        return self._decode_ready(state)

    def finish_stream(self, state):
        state.accept_waveform(16000, np.zeros(8000, np.float32))
        state.input_finished()
        return self._decode_ready(state)
