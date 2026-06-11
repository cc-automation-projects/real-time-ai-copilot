import asyncio
import websockets
import wave

async def test_diarization_logic():
    uri = "ws://localhost:8000/ws/copilot?operator_id=op_999&call_id=test_diar_123&auth_token=valid_test&client_phone=+79001234567"

    wav_file_path = "dialog_test.wav"

    try:
        async with websockets.connect(uri) as websocket:
            print("Connected. Sending dialog audio...")

            with wave.open(wav_file_path, 'rb') as wf:
                chunk_size = 3200
                while True:
                    data = wf.readframes(chunk_size // 2)
                    if not data:
                        break
                    await websocket.send(data)
                    await asyncio.sleep(0.1)

            print("Audio sent. Waiting for server processing...")
            await asyncio.sleep(3)

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_diarization_logic())
