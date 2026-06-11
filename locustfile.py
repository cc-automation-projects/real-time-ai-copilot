import asyncio
import time
import wave
from locust import User, task, events
import websockets
from websockets.exceptions import ConnectionClosed

class CopilotWebSocketUser(User):
    host = "ws://localhost:8000"

    def on_start(self):
        self.call_id = f"load_test_call_{int(time.time() * 1000)}_{self.environment.runner.user_count}"
        self.operator_id = f"op_load_{self.environment.runner.user_count % 10}"
        self.audio_file_path = "tests/smoke/test_audio.wav"
        self.chunk_size = 3200
        self.is_running = True

    @task
    async def simulate_call(self):
        uri = f"{self.host}/ws/copilot?operator_id={self.operator_id}&call_id={self.call_id}&auth_token=valid_test"

        start_time = time.time()
        connection_established = False

        try:
            async with websockets.connect(uri, ping_interval=20, ping_timeout=10) as websocket:
                connection_established = True

                with wave.open(self.audio_file_path, 'rb') as wf:
                    while self.is_running:
                        data = wf.readframes(self.chunk_size // 2)
                        if not data:
                            break

                        await websocket.send(data)
                        await asyncio.sleep(0.1)

                await asyncio.sleep(2.0)

        except ConnectionClosed:
            pass
        except Exception as e:
            events.request.fire(
                request_type="WebSocket",
                name="stream_audio",
                response_time=(time.time() - start_time) * 1000,
                response_length=0,
                exception=e,
            )
        finally:
            self.is_running = False
            if connection_established:
                events.request.fire(
                    request_type="WebSocket",
                    name="call_completed",
                    response_time=(time.time() - start_time) * 1000,
                    response_length=0,
                    exception=None,
                )

    def on_stop(self):
        self.is_running = False
