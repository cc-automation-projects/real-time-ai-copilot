from pydantic import BaseModel, Field


class WSConnectionParams(BaseModel):
    operator_id: str = Field(..., description="Уникальный ID оператора")
    call_id: str = Field(..., description="Уникальный ID звонка из АТС")
    auth_token: str = Field(..., description="JWT токен для валидации прав")
