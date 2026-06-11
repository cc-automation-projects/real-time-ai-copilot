import asyncio
import websockets
import wave

async def send_real_audio():
    wav_file_path = "test_audio_16k.wav"

    uri = "ws://localhost:8000/ws/copilot?operator_id=op_999&call_id=test_call_123&auth_token=valid_test"

    try:
        async with websockets.connect(uri) as websocket:
            print("Connected to Copilot WebSocket")

            with wave.open(wav_file_path, 'rb') as wf:
                chunk_size = 3200
                while True:
                    data = wf.readframes(chunk_size // 2)
                    if not data:
                        break

                    await websocket.send(data)
                    await asyncio.sleep(0.1)

            print("Finished sending audio. Waiting for server to process...")
            await asyncio.sleep(3)

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(send_real_audio())
