import time
from dataclasses import dataclass


@dataclass
class AudioChunk:
    session_id: str
    sequence_number: int
    data: bytes
    duration_ms: float
    timestamp: float = time.time()

    is_speech: bool | None = None
    energy_level: float | None = None
