import asyncio
import time
from collections import deque

from app.core.config import settings
from app.core.logger import logger
from app.core.metrics import ACTIVE_AUDIO_BUFFERS, AUDIO_CHUNKS_DROPPED_TOTAL
from app.models.audio import AudioChunk


class AudioRingBuffer:

    def __init__(self, session_id: str, max_duration_sec: float):
        self.session_id = session_id
        self.max_duration_sec = max_duration_sec

        self._buffer: deque[AudioChunk] = deque()
        self._current_duration_ms: float = 0.0
        self._sequence_counter: int = 0

        self.chunks_received: int = 0
        self.bytes_received: int = 0
        self.chunks_dropped: int = 0

        self._lock = asyncio.Lock()
        self.last_access_time: float = time.time()

        logger.info(
            "audio_buffer_created",
            session_id=session_id,
            max_duration_sec=max_duration_sec
        )

    async def append(self, data: bytes, duration_ms: float) -> AudioChunk:
        async with self._lock:
            self.last_access_time = time.time()
            self._sequence_counter += 1

            chunk = AudioChunk(
                session_id=self.session_id,
                sequence_number=self._sequence_counter,
                data=data,
                duration_ms=duration_ms
            )

            while (
                self._current_duration_ms + chunk.duration_ms > self.max_duration_sec * 1000
                and len(self._buffer) > 0
            ):
                oldest_chunk = self._buffer.popleft()
                self._current_duration_ms -= oldest_chunk.duration_ms
                self.chunks_dropped += 1

                AUDIO_CHUNKS_DROPPED_TOTAL.labels(session_id=self.session_id).inc()

                if self.chunks_dropped % 100 == 0:
                    logger.debug(
                        "buffer_overflow_managed",
                        session_id=self.session_id,
                        dropped_count=self.chunks_dropped
                    )

            self._buffer.append(chunk)
            self._current_duration_ms += chunk.duration_ms

            self.chunks_received += 1
            self.bytes_received += len(data)

            return chunk

    async def get_recent_audio(self, last_seconds: float) -> tuple[bytes, list[AudioChunk]]:
        async with self._lock:
            self.last_access_time = time.time()

            if not self._buffer:
                return b"", []

            target_ms = last_seconds * 1000
            collected_bytes = []
            collected_chunks = []
            current_ms = 0.0

            for chunk in reversed(self._buffer):
                if current_ms + chunk.duration_ms > target_ms:
                    pass

                collected_bytes.append(chunk.data)
                collected_chunks.append(chunk)
                current_ms += chunk.duration_ms

                if current_ms >= target_ms:
                    break

            collected_chunks.reverse()
            collected_bytes.reverse()

            return b"".join(collected_bytes), collected_chunks

    async def clear(self) -> None:
        async with self._lock:
            self._buffer.clear()
            self._current_duration_ms = 0.0
            logger.info("audio_buffer_cleared", session_id=self.session_id)

    def get_stats(self) -> dict:
        return {
            "session_id": self.session_id,
            "current_duration_sec": round(self._current_duration_ms / 1000, 2),
            "chunks_received": self.chunks_received,
            "bytes_received": self.bytes_received,
            "chunks_dropped": self.chunks_dropped,
            "age_seconds": round(time.time() - self.last_access_time, 2)
        }


class AudioBufferRegistry:

    def __init__(self, cleanup_interval_sec: int = 60, max_inactive_sec: int = 300):
        self._buffers: dict[str, AudioRingBuffer] = {}
        self._lock = asyncio.Lock()
        self.cleanup_interval_sec = cleanup_interval_sec
        self.max_inactive_sec = max_inactive_sec
        self._cleanup_task: asyncio.Task | None = None

    async def start_background_cleanup(self) -> None:
        if self._cleanup_task is None or self._cleanup_task.done():
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())
            logger.info("audio_buffer_cleanup_task_started")

    async def stop_background_cleanup(self) -> None:
        if self._cleanup_task and not self._cleanup_task.done():
            self._cleanup_task.cancel()
            try:
                await self._cleanup_task
            except asyncio.CancelledError:
                pass
            logger.info("audio_buffer_cleanup_task_stopped")

    async def _cleanup_loop(self) -> None:
        while True:
            try:
                await asyncio.sleep(self.cleanup_interval_sec)
                await self.cleanup_inactive()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("audio_buffer_cleanup_error", error=str(e))

    async def cleanup_inactive(self) -> int:
        now = time.time()
        to_remove = []

        async with self._lock:
            for session_id, buffer in self._buffers.items():
                if now - buffer.last_access_time > self.max_inactive_sec:
                    to_remove.append(session_id)

            for session_id in to_remove:
                await self._buffers[session_id].clear()
                del self._buffers[session_id]
                logger.warning(
                    "inactive_audio_buffer_removed",
                    session_id=session_id,
                    inactive_for_sec=round(now - self._buffers.get(session_id, type('', (), {'last_access_time': 0})()).last_access_time, 2)
                )

        if to_remove:
            logger.info("inactive_buffers_cleaned", count=len(to_remove), remaining=len(self._buffers))

        return len(to_remove)

    async def get_or_create(self, session_id: str) -> AudioRingBuffer:
        async with self._lock:
            is_new = session_id not in self._buffers
            if is_new:
                self._buffers[session_id] = AudioRingBuffer(
                    session_id=session_id,
                    max_duration_sec=settings.max_audio_buffer_seconds
                )
                ACTIVE_AUDIO_BUFFERS.set(len(self._buffers))
            return self._buffers[session_id]

    async def get(self, session_id: str) -> AudioRingBuffer | None:
        async with self._lock:
            buffer = self._buffers.get(session_id)
            if buffer:
                buffer.last_access_time = time.time()
            return buffer

    async def remove(self, session_id: str) -> None:
        async with self._lock:
            if session_id in self._buffers:
                await self._buffers[session_id].clear()
                del self._buffers[session_id]
                ACTIVE_AUDIO_BUFFERS.set(len(self._buffers))
                logger.info("audio_buffer_explicitly_removed", session_id=session_id)

    async def get_global_stats(self) -> dict:
        async with self._lock:
            total_buffers = len(self._buffers)
            total_bytes = sum(b.bytes_received for b in self._buffers.values())
            return {
                "active_buffers": total_buffers,
                "total_memory_bytes": total_bytes,
                "total_memory_mb": round(total_bytes / (1024 * 1024), 2)
            }


audio_buffer_registry = AudioBufferRegistry()
