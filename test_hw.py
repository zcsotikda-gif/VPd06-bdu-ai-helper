"""Проверки без сети и без ключа: клиент подменён заглушкой.

Схема ответа соответствует документации z.ai:
  reasoning_content в сообщении (docs: guides/capabilities/thinking-mode),
  usage.completion_tokens (docs: api-reference/llm/chat-completion).
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import openai
import assistant as a
from assistant import AssistantError


class FakeClient:
    """Как OpenAI(...).chat.completions.create — но без сети.

    Ведёт себя как реальный API z.ai: если thinking отключён, reasoning_content
    в сообщении отсутствует (None); если включён — приходит в сообщении.
    """

    def __init__(self, reply="Ответ", reasoning=None, exc=None, usage=None):
        self._reply, self._reasoning, self._exc = reply, reasoning, exc
        self._usage = usage if usage is not None else {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        self.calls = []
        self.chat = self
        self.completions = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._exc:
            raise self._exc
        thinking_on = kwargs["extra_body"]["thinking"]["type"] == "enabled"
        message = mock.MagicMock(content=self._reply)
        if thinking_on and self._reasoning is not None:
            message.reasoning_content = self._reasoning
        else:
            del message.reasoning_content  # как у реального ответа без размышлений
        return mock.MagicMock(choices=[mock.MagicMock(message=message)], usage=mock.MagicMock(model_dump=lambda: self._usage))


class ConfigTests(unittest.TestCase):
    def test_no_key(self):
        with mock.patch.dict(os.environ, {"ZAI_API_KEY": ""}):
            with self.assertRaisesRegex(AssistantError, "не найден"):
                a.load_config()

    def test_key_and_defaults(self):
        with mock.patch.dict(os.environ, {"ZAI_API_KEY": "k"}):
            cfg = a.load_config()
        self.assertEqual(cfg["base_url"], "https://api.z.ai/api/paas/v4/")
        self.assertEqual(cfg["chat_model"], "glm-5.2")
        self.assertEqual(cfg["thinking_model"], "glm-5.4")

    def test_client_uses_base_url(self):
        cfg = {"key": "k", "base_url": "https://api.z.ai/api/paas/v4/", "chat_model": "m", "thinking_model": "t", "reasoning_effort": "low"}
        with mock.patch("assistant.OpenAI") as o:
            a.make_client(cfg)
        self.assertEqual(o.call_args.kwargs["base_url"], "https://api.z.ai/api/paas/v4/")
        self.assertEqual(o.call_args.kwargs["api_key"], "k")


class HistoryTests(unittest.TestCase):
    def test_roundtrip_and_broken(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = a.Path(tmp) / "h.json"
            self.assertEqual(a.load_history(path), [])
            a.save_history([{"role": "user", "content": "привет"}], path)
            self.assertEqual(a.load_history(path)[0]["content"], "привет")
            path.write_text("{bad", encoding="utf-8")
            self.assertEqual(a.load_history(path), [])


class CallTests(unittest.TestCase):
    def test_chat_once_disables_thinking(self):
        c = FakeClient(reply="Привет!")
        answer, reasoning, usage = a._ask(c, "m", [{"role": "user", "content": "hi"}], thinking=False, effort="low")
        self.assertEqual(answer, "Привет!")
        self.assertIsNone(reasoning)
        body = c.calls[0]["extra_body"]
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(c.calls[0]["model"], "m")

    def test_thinking_once_enables_and_returns_reasoning(self):
        c = FakeClient(reply="Ответ", reasoning="думаю…", usage={"completion_tokens": 77})
        answer, reasoning, usage = a._ask(c, "t", [{"role": "user", "content": "hi"}], thinking=True, effort="low")
        self.assertEqual((answer, reasoning), ("Ответ", "думаю…"))
        self.assertEqual(usage["completion_tokens"], 77)
        self.assertEqual(c.calls[0]["extra_body"]["thinking"], {"type": "enabled"})
        self.assertEqual(c.calls[0]["extra_body"]["reasoning_effort"], "low")

    def test_reasoning_stats(self):
        s = a.reasoning_stats("abc", {"completion_tokens": 5, "prompt_tokens": 2})
        self.assertIn("3 симв.", s)
        self.assertIn("5", s)

    def test_errors_translated(self):
        req = mock.MagicMock()
        for exc, text in (
            (openai.APIStatusError("bad", response=mock.MagicMock(status_code=401), body=None), "401"),
            (openai.APIStatusError("bad", response=mock.MagicMock(status_code=429), body=mock.MagicMock()), "429"),
            (openai.APIConnectionError(request=req), "Нет соединения"),
            (openai.APITimeoutError(request=req), "время ожидания"),
        ):
            with self.subTest(text=text):
                self.assertIn(text, str(a._handle(exc)))


class MainTests(unittest.TestCase):
    def run_main(self, inputs, client=None, **patches):
        out = []
        fake = client or FakeClient()
        with mock.patch("builtins.input", side_effect=inputs), mock.patch(
            "builtins.print", side_effect=lambda *x, **k: out.append(" ".join(map(str, x)))
        ):
            with mock.patch.object(a, "load_history", return_value=[]), mock.patch.object(a, "save_history"), mock.patch.object(
                a, "make_client", return_value=fake
            ):
                a.main()
        return "\n".join(out)

    def test_exit_command(self):
        with mock.patch.dict(os.environ, {"ZAI_API_KEY": "k"}):
            self.assertIn("Консольный ассистент", self.run_main(["/exit"]))  # /exit выходит тихо

    def test_no_key(self):
        with mock.patch.dict(os.environ, {"ZAI_API_KEY": ""}):
            with self.assertRaises(SystemExit):
                a.main()

    def test_chat_and_thinking(self):
        env = {"ZAI_API_KEY": "k"}
        client = FakeClient(reply="Ответ", reasoning="Хм")
        # Ответ зависит от режима, как у реального API: thinking disabled -> без размышлений
        orig_create = client.create

        def create(**kw):
            thinking_on = kw["extra_body"]["thinking"]["type"] == "enabled"
            client._reply = "Думающий-ответ" if thinking_on else "Чат-ответ"
            client._reasoning = "Хм" if thinking_on else None
            return orig_create(**kw)

        client.create = create
        with mock.patch.dict(os.environ, env):
            out = self.run_main(["привет", "/mode", "вопрос", "/exit"], client=client)
        self.assertIn("Чат-ответ", out)
        self.assertNotIn("[размышления", out.split("Режим: thinking")[0])  # обычный режим — без блока размышлений
        self.assertIn("[размышления", out)
        self.assertIn("Хм", out)
        self.assertIn("Думающий-ответ", out)

    def test_api_error_no_crash(self):
        bad = FakeClient(exc=openai.APIStatusError("x", response=mock.MagicMock(status_code=401), body=None))
        with mock.patch.dict(os.environ, {"ZAI_API_KEY": "k"}):
            out = self.run_main(["привет", "/exit"], client=bad)
        self.assertIn("401", out)


if __name__ == "__main__":
    unittest.main()
