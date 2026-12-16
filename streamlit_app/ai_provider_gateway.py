from __future__ import annotations

from typing import Any
import requests

PROVIDERS = {
    "groq": {
        "endpoint": "https://api.groq.com/openai/v1/chat/completions",
        "default_model": "llama-3.3-70b-versatile",
        "secret_name": "GROQ_API_KEY",
    },
    "gemini": {
        "endpoint": "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        "default_model": "gemini-2.5-flash",
        "secret_name": "GEMINI_API_KEY",
    },
}
MAX_MESSAGES = 40
MAX_MESSAGE_CHARS = 12000


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages or len(messages) > MAX_MESSAGES:
        raise ValueError(f"Provide between 1 and {MAX_MESSAGES} chat messages.")
    clean=[]
    for item in messages:
        if not isinstance(item,dict) or item.get("role") not in {"system","user","assistant"}:
            raise ValueError("Chat messages must use system, user or assistant roles.")
        content=item.get("content")
        if not isinstance(content,str) or not content.strip() or len(content)>MAX_MESSAGE_CHARS:
            raise ValueError("Each chat message must contain 1–12,000 characters.")
        clean.append({"role":item["role"],"content":content.strip()})
    if not any(item["role"]=="user" for item in clean):
        raise ValueError("At least one user message is required.")
    return clean


def _extract_groq(payload: dict) -> str:
    try:
        answer=payload["choices"][0]["message"]["content"]
    except (KeyError,IndexError,TypeError) as exc:
        raise RuntimeError("Groq returned an unexpected chat-completion response.") from exc
    if not isinstance(answer,str) or not answer.strip():
        raise RuntimeError("Groq returned an empty assistant response.")
    return answer.strip()


def _extract_gemini(payload: dict) -> str:
    candidates=payload.get("candidates") if isinstance(payload,dict) else None
    if not isinstance(candidates,list) or not candidates:
        feedback=payload.get("promptFeedback",{}) if isinstance(payload,dict) else {}
        reason=feedback.get("blockReason") if isinstance(feedback,dict) else None
        raise RuntimeError(f"Gemini returned no response candidate{': '+str(reason) if reason else '.'}")
    parts=candidates[0].get("content",{}).get("parts",[])
    answer="\n".join(str(part.get("text","")) for part in parts if isinstance(part,dict) and part.get("text"))
    if not answer.strip():
        raise RuntimeError("Gemini returned an empty assistant response.")
    return answer.strip()


def generate_chat_response(provider: str, api_key: str, model: str,
                           messages: list[dict[str, Any]], temperature: float = 0.2,
                           max_output_tokens: int = 1800, timeout: int = 90) -> str:
    provider=str(provider or "").strip().lower()
    if provider not in PROVIDERS:
        raise ValueError("Provider must be groq or gemini.")
    key=str(api_key or "").strip()
    model=str(model or "").strip()
    if not key:
        raise ValueError(f"API key for {provider.title()} is required.")
    if not model or len(model)>120:
        raise ValueError("A valid model identifier is required.")
    if isinstance(temperature,bool) or not 0<=float(temperature)<=2:
        raise ValueError("Temperature must be between 0 and 2.")
    if isinstance(max_output_tokens,bool) or not 1<=int(max_output_tokens)<=8192:
        raise ValueError("Maximum output tokens must be between 1 and 8192.")
    if isinstance(timeout,bool) or not 5<=int(timeout)<=180:
        raise ValueError("Timeout must be between 5 and 180 seconds.")
    clean=_normalize_messages(messages)
    cfg=PROVIDERS[provider]
    if provider=="groq":
        response=requests.post(
            cfg["endpoint"],
            headers={"Authorization":f"Bearer {key}","Content-Type":"application/json"},
            json={"model":model,"temperature":float(temperature),"max_tokens":int(max_output_tokens),"messages":clean},
            timeout=int(timeout),
        )
    else:
        system="\n\n".join(item["content"] for item in clean if item["role"]=="system")
        contents=[{"role":"model" if item["role"]=="assistant" else "user",
                   "parts":[{"text":item["content"]}]} for item in clean if item["role"]!="system"]
        body={"contents":contents,"generationConfig":{"temperature":float(temperature),"maxOutputTokens":int(max_output_tokens)}}
        if system:
            body["systemInstruction"]={"parts":[{"text":system}]}
        response=requests.post(
            cfg["endpoint"].format(model=model),
            params={"key":key},
            headers={"Content-Type":"application/json"},
            json=body,
            timeout=int(timeout),
        )
    if response.status_code>=400:
        detail=str(getattr(response,"text",""))[:700]
        raise RuntimeError(f"{provider.title()} API error {response.status_code}: {detail}")
    try:
        payload=response.json()
    except (TypeError,ValueError) as exc:
        raise RuntimeError(f"{provider.title()} returned invalid JSON.") from exc
    if not isinstance(payload,dict):
        raise RuntimeError(f"{provider.title()} returned an invalid response object.")
    return _extract_groq(payload) if provider=="groq" else _extract_gemini(payload)
