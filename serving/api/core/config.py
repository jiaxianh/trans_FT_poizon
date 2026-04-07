from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    vllm_host: str = "http://localhost:8000"
    model_name: str = "translategemma-zh-ru"
    api_port: int = 8080
    log_level: str = "INFO"
    redis_url: str = ""     # Empty string disables caching
    max_new_tokens_title: int = 128
    max_new_tokens_attribute: int = 64
    max_new_tokens_description: int = 512

    class Config:
        env_file = ".env"


settings = Settings()
