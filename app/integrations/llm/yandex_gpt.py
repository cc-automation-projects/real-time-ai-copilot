import httpx

from app.core.config import settings


class YandexGPTClient:
    def __init__(self):
        self.api_url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
        self.model_uri = settings.yandex_gpt_model_uri

    async def complete(self, prompt: str, temperature: float = 0.1, max_tokens: int = 512) -> str:
        headers = {
            "Authorization": f"Bearer {settings.yandex_cloud_iam_token}",
            "Content-Type": "application/json"
        }
        payload = {
            "modelUri": self.model_uri,
            "completionOptions": {
                "stream": False,
                "temperature": temperature,
                "maxTokens": max_tokens
            },
            "messages": [
                {"role": "user", "text": prompt}
            ]
        }
        async with httpx.AsyncClient(timeout=settings.llm_timeout_sec) as client:
            response = await client.post(self.api_url, headers=headers, json=payload)
            response.raise_for_status()
            data = response.json()
            return data["result"]["alternatives"][0]["message"]["text"]

yandex_gpt_client = YandexGPTClient()
