import asyncio
import websockets
import os

async def simulate_call(duration_sec: int = 5):
    uri = "ws://localhost:8000/ws/copilot?operator_id=op_123&call_id=call_999&auth_token=valid_test"

    fake_audio_chunk = os.urandom(320)

    try:
        async with websockets.connect(uri) as websocket:
            print(f"Connected. Sending audio for {duration_sec} seconds...")

            chunks_per_sec = 50
            total_chunks = duration_sec * chunks_per_sec

            for i in range(total_chunks):
                await websocket.send(fake_audio_chunk)
                await asyncio.sleep(0.02)

            print("Finished sending audio. Closing connection...")

    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(simulate_call(duration_sec=5))
