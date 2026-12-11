"""Runtime settings. Credentials come exclusively from process environment."""

import os
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class MissingAPIKeyError(RuntimeError):
    """A requested remote service has no credential in this session."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PLANRAG_", extra="forbid")

    data_dir: Path = Path("data")
    libreoffice_path: Path | None = None
    ocr_model: str = "qwen-vl-ocr"
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: Literal[1024] = 1024
    # Native API, separate from OCR/compatible-mode endpoints; keys remain session-only.
    embedding_base_url: str = 'https://dashscope.aliyuncs.com/api/v1'
    embedding_batch_size: int = Field(default=10, ge=1, le=10)
    embedding_max_input_bytes: int = Field(default=8192, ge=1, le=8192)
    deepseek_model: str = "deepseek-flash"
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_reasoning_effort: Literal["low", "high", "max"] = "high"
    deepseek_timeout_seconds: float = Field(default=180, gt=0)
    deepseek_max_tokens: int = Field(default=8192, ge=1, le=393216)
    deepseek_max_retries: int = Field(default=1, ge=0, le=5)
    # Region/workspace-specific: configure when the OCR client is implemented.
    dashscope_base_url: str | None = None
    request_timeout_seconds: float = Field(default=60, gt=0)
    max_retries: int = Field(default=1, ge=0, le=5)
    ocr_max_pixels: int = Field(default=8388608, ge=3072)
    ocr_max_bytes: int = Field(default=10 * 1024 * 1024, gt=0)
    ocr_cache_enabled: bool = True
    pdf_render_dpi: int = Field(default=144, ge=72, le=300)
    pdf_merge_explicit_continuations: bool = True
    pptx_render_dpi: int = Field(default=120, ge=72, le=300)
    pptx_render_timeout_seconds: float = Field(default=120,gt=0)

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings,
                                   env_settings, dotenv_settings, file_secret_settings):
        # Deliberately exclude dotenv and secret files, even if _env_file is passed.
        return init_settings, env_settings

    def require_api_key(self, provider: Literal["deepseek", "dashscope"]) -> SecretStr:
        names = {"deepseek": "DEEPSEEK_API_KEY", "dashscope": "DASHSCOPE_API_KEY"}
        if provider not in names:
            raise ValueError("Unsupported API provider")
        name = names[provider]
        value = os.environ.get(name, "").strip()
        if not value:
            raise MissingAPIKeyError(f"请在当前终端设置 {name} 后再调用该服务。")
        return SecretStr(value)
