class CopilotBaseError(Exception):
    def __init__(self, message: str, details: dict | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}

class WebSocketConnectionError(CopilotBaseError):
    pass

class AudioProcessingError(CopilotBaseError):
    pass

class ASRError(CopilotBaseError):
    pass

class BitrixError(CopilotBaseError):
    pass
