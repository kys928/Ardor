"""Serialize an open assistant turn for both native training and inference."""

import re


DEFAULT_SYSTEM_PROMPT = "You are Ardor. Stay in-context. Be helpful. Speak naturally."
ROLE_MARKERS = ("<|system|>", "<|user|>", "<|assistant|>", "<|eot|>")
BOILERPLATE = (
    re.compile(r"^Answer directly and concretely\.\s*No disclaimers\.\s*", re.IGNORECASE),
    re.compile(r"^Answer directly and concretely\.\s*", re.IGNORECASE),
    re.compile(r"^No disclaimers\.\s*", re.IGNORECASE),
)


def strip_chat_boilerplate(text):
    text = (text or "").strip()
    for pattern in BOILERPLATE:
        text = pattern.sub("", text)
    return text.strip()


def clean_chat_text(text):
    text = text or ""
    for marker in ROLE_MARKERS:
        text = text.replace(marker, "")
    return strip_chat_boilerplate(text)


def render_chat_prompt(tokenizer, system_prompt, user_text, turns=()):
    system_prompt = (system_prompt or "").strip() or DEFAULT_SYSTEM_PROMPT
    user_text = clean_chat_text(user_text)
    if all(tokenizer.token_to_id(marker) is not None for marker in ROLE_MARKERS[1:]):
        parts = [f"<|system|>\n{system_prompt}\n<|eot|>\n"]
        for role, message in turns:
            message = clean_chat_text(message)
            if message:
                marker = "<|user|>" if role == "user" else "<|assistant|>"
                parts.append(f"{marker}\n{message}\n<|eot|>\n")
        parts.append(f"<|user|>\n{user_text}\n<|eot|>\n<|assistant|>")
        return "".join(parts)

    parts = [f"System: {system_prompt}\n\n"]
    for role, message in turns:
        message = clean_chat_text(message)
        if message:
            speaker = "User" if role == "user" else "Ardor"
            parts.append(f"{speaker}: {message}\n")
    parts.append(f"User: {user_text}\nArdor: ")
    return "".join(parts)


def encode_open_chat(tokenizer, serialized, stop_ids):
    encoding = tokenizer.encode(serialized)
    ids = encoding.ids
    # Keep explicit turn markers and BOS, and remove only postprocessor stops.
    end = len(ids)
    mask = encoding.special_tokens_mask
    while end and mask[end - 1] and ids[end - 1] in stop_ids:
        end -= 1
    return ids[:end]
