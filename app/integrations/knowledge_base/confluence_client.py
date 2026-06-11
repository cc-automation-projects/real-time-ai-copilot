
from app.core.logger import logger


class ConfluenceClient:
    async def get_page_content(self, document_id: str) -> dict | None:
        logger.info("confluence_fetch_stub", document_id=document_id)
        return {
            "title": f"Document {document_id}",
            "content": "Содержимое документа из Confluence. В реальной системе здесь был бы HTML/Markdown контент страницы.",
            "url": f"https://wiki.internal/{document_id}",
            "last_updated": "2024-01-01T00:00:00Z"
        }

confluence_client = ConfluenceClient()
