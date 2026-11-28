from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="LLM_",
        extra="ignore",
    )

    api_key: SecretStr
    base_url: str = "https://api.groq.com/openai/v1"
    model: str = "openai/gpt-oss-120b"
    timeout_seconds: float = Field(default=10.0, gt=0)
    max_retries: int = Field(default=2, ge=0)
    retry_delay: float = Field(default=0.2, ge=0)
    max_steps: int = Field(default=6, ge=1, le=20)
    tool_timeout_seconds: float = Field(default=5.0, gt=0)
    trajectory_log_path: str = Field(default="logs/trajectories.jsonl")