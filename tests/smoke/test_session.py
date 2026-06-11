import asyncio
import websockets

async def test_session_lifecycle():
    uri = "ws://localhost:8000/ws/copilot?operator_id=op_999&call_id=call_ABC&auth_token=valid_test&client_phone=+79001234567"

    print("1. Подключение к WebSocket...")
    async with websockets.connect(uri) as websocket:
        print("   Успешно подключено. Сессия должна быть создана в Redis.")

        await websocket.send(b'\x00' * 320)
        print("   Аудио-чанк отправлен.")

        await asyncio.sleep(1)

    print("2. Соединение закрыто. Сессия должна быть удалена из Redis.")

if __name__ == "__main__":
    asyncio.run(test_session_lifecycle())
