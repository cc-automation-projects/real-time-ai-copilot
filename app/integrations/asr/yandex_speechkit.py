from collections.abc import AsyncGenerator

import grpc
from yandex.cloud.ai.stt.v3.stt_service_pb2 import (
    AudioChunk,
    RecognitionRequest,
    RecognitionSpec,
    StreamingOptions,
)
from yandex.cloud.ai.stt.v3.stt_service_pb2_grpc import SttServiceStub

from app.core.config import settings
from app.core.exceptions import ASRError
from app.core.logger import logger


class YandexSpeechKitStreamingClient:

    def __init__(self):
        self.endpoint = "api.cloud.yandex.net:443"
        self.folder_id = settings.yandex_cloud_folder_id
        self.iam_token = settings.yandex_cloud_iam_token

        self._channel: grpc.aio.Channel | None = None

    async def _get_channel(self) -> grpc.aio.Channel:
        if self._channel is None or self._channel._closed:
            credentials = grpc.ssl_channel_credentials()
            self._channel = grpc.aio.secure_channel(self.endpoint, credentials)
        return self._channel

    async def close(self):
        if self._channel and not self._channel._closed:
            await self._channel.close()
            self._channel = None

    async def stream_recognition(
        self,
        session_id: str,
        audio_chunks_generator: AsyncGenerator[bytes, None]
    ) -> AsyncGenerator[dict, None]:
        channel = await self._get_channel()
        stub = SttServiceStub(channel)

        metadata = [
            ("authorization", f"Bearer {self.iam_token}"),
            ("x-folder-id", self.folder_id),
        ]

        async def request_generator():
            yield RecognitionRequest(
                session_options=StreamingOptions(
                    recognition_spec=RecognitionSpec(
                        language_code="ru-RU",
                        profanity_filter=False,
                        partial_results=True,
                        audio_encoding=RecognitionSpec.AudioEncoding.LINEAR16_PCM,
                        sample_rate_hertz=settings.yandex_speechkit_sample_rate,
                        max_alternatives=1,
                    )
                )
            )

            async for chunk_data in audio_chunks_generator:
                yield RecognitionRequest(
                    audio_chunk=AudioChunk(data=chunk_data)
                )

        try:
            logger.info("asr_stream_started", session_id=session_id)

            responses = stub.RecognizeStreaming(request_generator(), metadata=metadata)

            async for response in responses:
                if response.HasField("chunk"):
                    chunk = response.chunk
                    alternatives = chunk.alternatives

                    if alternatives:
                        best_alt = alternatives[0]
                        yield {
                            "text": best_alt.text,
                            "final": chunk.final,
                            "confidence": best_alt.confidence,
                            "timestamp_ms": chunk.start_time_ms
                        }

                        if chunk.final:
                            logger.debug(
                                "asr_final_result",
                                session_id=session_id,
                                text=best_alt.text,
                                confidence=best_alt.confidence
                            )
                    else:
                        logger.warning("asr_empty_alternatives", session_id=session_id)

        except grpc.aio.AioRpcError as e:
            logger.error(
                "asr_grpc_error",
                session_id=session_id,
                code=e.code(),
                details=e.details(),
                exc_info=True
            )
            raise ASRError(f"Yandex SpeechKit gRPC error: {e.details()}") from e
        except Exception as e:
            logger.error("asr_unexpected_error", session_id=session_id, error=str(e), exc_info=True)
            raise ASRError(f"Unexpected ASR error: {e!s}") from e

asr_client = YandexSpeechKitStreamingClient()
