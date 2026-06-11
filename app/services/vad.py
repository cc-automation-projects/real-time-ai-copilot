
import numpy as np
import torch

from app.core.config import settings
from app.core.logger import logger


class SileroVADProcessor:

    def __init__(self):
        logger.info("loading_silero_vad_model...")
        self.model, self.utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            trust_repo=True
        )

        (
            self.get_speech_timestamps,
            self.save_audio,
            self.read_audio,
            self.VADIterator,
            self.collect_chunks
        ) = self.utils

        self.vad_iterator = self.VADIterator(
            self.model,
            threshold=settings.vad_threshold,
            sampling_rate=settings.yandex_speechkit_sample_rate,
            min_silence_duration_ms=settings.vad_min_silence_duration_ms,
            speech_pad_ms=settings.vad_speech_pad_ms
        )
        logger.info("silero_vad_model_loaded_successfully")

    def reset(self):
        self.vad_iterator = self.VADIterator(
            self.model,
            threshold=settings.vad_threshold,
            sampling_rate=settings.yandex_speechkit_sample_rate,
            min_silence_duration_ms=settings.vad_min_silence_duration_ms,
            speech_pad_ms=settings.vad_speech_pad_ms
        )

    def process_chunk(self, audio_bytes: bytes) -> dict:
        audio_int16 = np.frombuffer(audio_bytes, dtype=np.int16)

        audio_float32 = torch.from_numpy(audio_int16.astype(np.float32) / 32768.0)

        target_length = 512
        if len(audio_float32) < target_length:
            audio_float32 = torch.nn.functional.pad(audio_float32, (0, target_length - len(audio_float32)))
        elif len(audio_float32) > target_length:
            audio_float32 = audio_float32[:target_length]

        result = self.vad_iterator(audio_float32)

        return result if result else {}

vad_processor = SileroVADProcessor()
