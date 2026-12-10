"""
Secure Backend Hugging Face Credential Resolver & Hosted Inference Client.

Handles:
- Safe token lookup from Streamlit secrets, process env, or optional local .env
- Optional dedicated Inference Endpoints for gated models (e.g. MedGemma 2 E4B)
- Modern Hugging Face Router chat completions via huggingface_hub.InferenceClient
- Explicit error classification (missing token, gated access, 410 endpoint, 429 rate limit, timeout)
- Never logs, prints, or returns raw secret values to frontend UI or reports.
"""

from __future__ import annotations

import base64
import io
import os
from typing import Any, Dict, Optional, Tuple

from PIL import Image

PLACEHOLDER_TOKENS = {
    "",
    "your_huggingface_token_here",
    "hf_your_actual_huggingface_token_here",
    "hf_your_token_placeholder",
}


def _load_optional_dotenv() -> None:
    """Loads local .env if python-dotenv is installed; never overwrites active env vars."""
    try:
        from dotenv import find_dotenv, load_dotenv

        env_file = find_dotenv(usecwd=True)
        if env_file:
            load_dotenv(env_file, override=False)
    except Exception:
        pass


def _valid_non_placeholder(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    cleaned = str(val).strip()
    if cleaned in PLACEHOLDER_TOKENS or cleaned.startswith("your_"):
        return None
    return cleaned


def get_hf_token() -> Optional[str]:
    """
    Silently resolves the backend Hugging Face token without raising if secrets.toml is absent.
    Priority: st.secrets['HF_TOKEN'] -> os.getenv('HF_TOKEN') -> HUGGINGFACEHUB_API_TOKEN -> HF_API_TOKEN.
    Ignores template placeholders so an unedited secrets template never shadows a valid env var.
    """
    _load_optional_dotenv()

    try:
        import streamlit as st

        for s_key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
            tok = _valid_non_placeholder(st.secrets.get(s_key))
            if tok:
                return tok
    except Exception:
        pass

    for env_key in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HF_API_TOKEN", "HUGGINGFACE_API_KEY"):
        tok = _valid_non_placeholder(os.getenv(env_key))
        if tok:
            return tok

    return None


def has_hf_token() -> bool:
    """Returns True when a non-placeholder Hugging Face token is configured."""
    return get_hf_token() is not None


def get_endpoint_config(env_name: str, default: str = "") -> str:
    """Reads an optional backend endpoint URL or hosted model override from st.secrets / env."""
    _load_optional_dotenv()
    val: Optional[str] = None
    try:
        import streamlit as st

        val = st.secrets.get(env_name)
    except Exception:
        val = None
    if not val:
        val = os.getenv(env_name, default)
    return str(val or "").strip()


def _classify_hf_error(exc: Exception) -> str:
    """Maps Hugging Face client / HTTP exceptions into clear, non-secret status reasons."""
    msg = str(exc)
    low = msg.lower()
    if "401" in msg or "unauthorized" in low or "invalid credentials" in low:
        return "Authentication rejected (HTTP 401): Verify your HF_TOKEN."
    if "403" in msg or "gated" in low or "forbidden" in low:
        return "Gated repository access required (HTTP 403): Accept the model terms on Hugging Face."
    if "410" in msg or "api-inference.huggingface.co" in low:
        return "Deprecated endpoint (HTTP 410): Legacy serverless API removed; router.huggingface.co or dedicated Endpoint required."
    if "429" in msg or "rate limit" in low or "quota" in low:
        return "Hugging Face provider rate limit or quota exceeded (HTTP 429)."
    if "timeout" in low or "timed out" in low:
        return "Hosted inference request timed out."
    return f"Hosted inference unavailable ({type(exc).__name__})."


def query_hosted_chat_llm(
    prompt: str,
    system_prompt: str,
    model_id: Optional[str] = None,
    max_tokens: int = 380,
    temperature: float = 0.2,
    timeout: float = 18.0,
) -> Tuple[Optional[str], Optional[str]]:
    """
    Executes chat completion via huggingface_hub.InferenceClient (router.huggingface.co)
    when online and HF_TOKEN is configured. Returns (text, error_reason).
    """
    token = get_hf_token()
    if not token:
        return None, "HF_TOKEN is not configured for hosted LLM chat inference."

    target_model = model_id or get_endpoint_config("JIVA_ASK_JIVA_ROUTER_MODEL", "Qwen/Qwen2.5-7B-Instruct")

    try:
        from huggingface_hub import InferenceClient

        client = InferenceClient(token=token, timeout=timeout)
        response = client.chat.completions.create(
            model=target_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        content = response.choices[0].message.content if response and response.choices else None
        if not content or not str(content).strip():
            return None, "Hosted LLM returned an empty response."
        return str(content).strip(), None
    except Exception as exc:
        return None, _classify_hf_error(exc)


def query_medgemma_xray_endpoint(
    pil_image: Image.Image,
    prompt_text: str,
    timeout: float = 30.0,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Queries a user-deployed dedicated Hugging Face Inference Endpoint (e.g. google/medgemma-2-E4B-it)
    configured via JIVA_MEDGEMMA_ENDPOINT_URL + HF_TOKEN.
    Note: google/medgemma-2-E4B-it has no free serverless HF Inference Provider; dedicated endpoint URL is required.
    Returns (parsed_result_dict, error_reason).
    """
    endpoint_url = get_endpoint_config("JIVA_MEDGEMMA_ENDPOINT_URL")
    if not endpoint_url:
        return None, "JIVA_MEDGEMMA_ENDPOINT_URL is not configured (MedGemma 2 E4B requires a dedicated Inference Endpoint)."

    token = get_hf_token()
    if not token:
        return None, "HF_TOKEN is not configured for dedicated MedGemma endpoint authentication."

    try:
        from huggingface_hub import InferenceClient

        buf = io.BytesIO()
        pil_image.convert("RGB").save(buf, format="PNG")
        b64_img = base64.b64encode(buf.getvalue()).decode("ascii")

        client = InferenceClient(model=endpoint_url, token=token, timeout=timeout)
        response = client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            max_tokens=450,
            temperature=0.1,
        )
        raw_text = response.choices[0].message.content if response and response.choices else ""
        if not raw_text or not str(raw_text).strip():
            return None, "Dedicated MedGemma endpoint returned an empty response."

        return {
            "raw_response": str(raw_text).strip(),
            "model_id": get_endpoint_config("JIVA_MEDGEMMA_MODEL_NAME", "google/medgemma-2-E4B-it"),
            "endpoint_configured": True,
        }, None
    except Exception as exc:
        return None, _classify_hf_error(exc)
