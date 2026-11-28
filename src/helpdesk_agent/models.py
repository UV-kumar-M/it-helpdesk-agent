from pydantic import BaseModel, Field


class LLMRequest(BaseModel):
    prompt: str = Field(min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)


class LLMResponse(BaseModel):
    category: str
    priority: int = Field(ge=1, le=5)
    summary: str