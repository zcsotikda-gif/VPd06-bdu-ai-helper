"""Консольный ИИ-ассистент через OpenAI-совместимый API (z.ai, модель GLM).

Задание урока: обычная модель через Chat Completions + думающая модель с показом
хода размышлений (reasoning). ProxyAPI (OpenAI/Claude) из РФ недоступен, поэтому
по указанию владельца используется z.ai — тот же OpenAI-совместимый протокол.

Документация z.ai (проверено 31.12.2026):
  https://docs.z.ai/guides/overview/quick-start        — base_url https://api.z.ai/api/paas/v4/
  https://docs.z.ai/guides/capabilities/thinking-mode   — reasoning_content, thinking.type
  https://docs.z.ai/guides/overview/concept-param       — thinking: enabled/disabled; reasoning_effort
  https://docs.z.ai/api-reference/llm/chat-completion   — usage.completion_tokens

Два режима:
  chat     — glm-5.2, thinking отключён (быстрый ответ без размышлений);
  thinking — glm-5.4, thinking включён (у флагмана всегда включён), ход размышлений
             приходит в поле reasoning_content, глубина задаётся reasoning_effort.

История диалога хранится между запросами и между запусками (history.json).
Запуск: python assistant.py   (нужен ZAI_API_KEY в .env)
"""

import json
import logging
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr)
log = logging.getLogger("assistant")

BASE_URL = "https://api.z.ai/api/paas/v4/"
DEFAULT_CHAT_MODEL = "glm-5.2"  # thinking можно отключить (docs: concept-param, "disabled")
DEFAULT_THINKING_MODEL = "glm-5.4"  # thinking всегда включён (docs: thinking-mode, "cannot be disabled")
DEFAULT_REASONING_EFFORT = "max"  # глубина думающего режима: low | high | max.
# Проверено живьём 31.12.2026: при low GLM-5.4 отвечает сразу и reasoning_content не возвращает
# (размышления почти не нужны); при max возвращает ход размышлений (685 симв., 249 токена ответа).
HISTORY_PATH = Path(__file__).with_name("history.json")
TIMEOUT = 120
SYSTEM_PROMPT = "Вы полезный ИИ-ассистент. Отвечайте на русском языке."


class AssistantError(Exception):
    """Ошибка с понятным текстом (ключ, сеть, ответ сервиса)."""


def load_config() -> dict:
    key = os.getenv("ZAI_API_KEY", "").strip()
    if not key:
        raise AssistantError("Ключ z.ai не найден. Создайте .env с ZAI_API_KEY (образец — .env.example).")
    return {
        "key": key,
        "base_url": os.getenv("ZAI_BASE_URL", BASE_URL).strip(),
        "chat_model": os.getenv("CHAT_MODEL", DEFAULT_CHAT_MODEL).strip(),
        "thinking_model": os.getenv("THINKING_MODEL", DEFAULT_THINKING_MODEL).strip(),
        "reasoning_effort": os.getenv("REASONING_EFFORT", DEFAULT_REASONING_EFFORT).strip(),
    }


def make_client(cfg: dict, timeout: float = TIMEOUT) -> OpenAI:
    return OpenAI(api_key=cfg["key"], base_url=cfg["base_url"], timeout=timeout, max_retries=2)


def load_history(path: Path = HISTORY_PATH) -> list[dict]:
    """История между запусками; испорченный файл — не ошибка, начинаем заново."""
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        log.warning("История %s не читается — начинаю заново", path)
        return []


def save_history(messages: list[dict], path: Path = HISTORY_PATH) -> None:
    # Системный промпт не храним — он добавляется при каждом запуске.
    path.write_text(json.dumps(messages, ensure_ascii=False, indent=2), encoding="utf-8")


def _ask(client: OpenAI, model: str, messages: list[dict], *, thinking: bool, effort: str) -> tuple[str, str, dict]:
    """Один запрос к Chat Completions -> (ответ, ход размышлений, показатели).

    reasoning_content — нестандартное поле, поэтому читаем его из сырого ответа
    через model_extra (openai SDK хранит там поля, которых нет в схеме).
    """
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        timeout=TIMEOUT,
        extra_body={"thinking": {"type": "enabled" if thinking else "disabled"}, "reasoning_effort": effort},
    )
    message = response.choices[0].message
    answer = message.content or ""
    # None = размышлений не было (thinking отключён); строка = модель вернула ход.
    # Не схлопываем в "": иначе обычный режим нельзя отличить от пустых размышлений.
    reasoning = getattr(message, "reasoning_content", None)
    if reasoning is not None and not reasoning.strip():
        reasoning = None
    usage = response.usage.model_dump() if response.usage else {}
    return answer, reasoning, usage


def _handle(exc: Exception) -> AssistantError:
    from openai import APIConnectionError, APIStatusError, APITimeoutError

    # APITimeoutError — подкласс APIConnectionError, поэтому таймаут проверяем первым.
    if isinstance(exc, APITimeoutError):
        return AssistantError(f"Превышено время ожидания ({TIMEOUT} с). Попробуйте ещё раз.")
    if isinstance(exc, APIConnectionError):
        return AssistantError("Нет соединения с API. Проверьте интернет.")
    if isinstance(exc, APIStatusError):
        return AssistantError(f"Сервис вернул ошибку {exc.status_code}: {exc.message}")
    return AssistantError(f"Неожиданная ошибка: {exc}")


def reasoning_stats(reasoning: str, usage: dict) -> str:
    """Показатели reasoning: символы хода размышлений + токены ответа из usage."""
    completion = usage.get("completion_tokens")
    prompt = usage.get("prompt_tokens")
    parts = [f"размышления: {len(reasoning)} симв."]
    if completion is not None:
        parts.append(f"токенов ответа: {completion}")
    if prompt is not None:
        parts.append(f"токенов запроса: {prompt}")
    return ", ".join(parts)


def main() -> None:
    try:
        cfg = load_config()
    except AssistantError as exc:
        raise SystemExit(str(exc))
    messages = load_history()
    log.info(
        "Запуск: %d сообщений в истории, ключ загружен, режимы: chat=%s, thinking=%s",
        len(messages), cfg["chat_model"], cfg["thinking_model"],
    )
    print("Консольный ассистент (z.ai). Команды: /exit, /clear, /mode, /history.")
    mode = "chat"
    client = make_client(cfg)
    print(f"Режим: {mode} ({cfg['chat_model']})")
    while True:
        try:
            user = input("\nВы: ").strip()
        except (EOFError, StopIteration, KeyboardInterrupt):  # StopIteration — иссяк stdin
            print("\nПока!")
            break
        if not user:
            continue
        if user.lower() in ("/exit", "exit", "выход"):
            break
        if user == "/clear":
            messages = []
            save_history(messages)
            print("История очищена.")
            continue
        if user == "/history":
            for m in messages[-10:]:
                print(f"  [{m['role']}] {m['content'][:80]}")
            continue
        if user == "/mode":
            mode = "thinking" if mode == "chat" else "chat"
            print(f"Режим: {mode} ({cfg['thinking_model'] if mode == 'thinking' else cfg['chat_model']})")
            continue
        messages.append({"role": "user", "content": user})
        started = time.time()
        try:
            thinking = mode == "thinking"
            answer, reasoning, usage = _ask(
                client,
                cfg["thinking_model"] if thinking else cfg["chat_model"],
                [{"role": "system", "content": SYSTEM_PROMPT}] + messages,
                thinking=thinking,
                effort=cfg["reasoning_effort"],
            )
        except Exception as exc:  # SDK бросает разные исключения — переводим в понятный текст
            messages.pop()
            print(f"Ошибка: {_handle(exc)}")
            continue
        messages.append({"role": "assistant", "content": answer})
        save_history(messages)
        elapsed = time.time() - started
        if thinking:
            stats = reasoning_stats(reasoning or "", usage)
            if reasoning:
                print(f"\n[размышления · {stats}]")
                print(reasoning.strip())
            else:
                print(f"\n[размышления · {stats}] модель не вернула ход размышлений в этом ответе")
        print(f"\nАссистент: {answer}")
        print(f"({elapsed:.1f} с)")


if __name__ == "__main__":
    main()
