import json
import unittest
from unittest.mock import patch

from app import llm
from app.schema import validate
from compare.run_compare import DATASET, DIALOGUES, build_fuzzy_prompt, build_structured_prompt


class SchemaTests(unittest.TestCase):
    def test_valid_response_is_parsed(self):
        response = {
            "reply": "Доставка триває 1–3 робочі дні.",
            "topic": "delivery",
            "grounded": True,
            "needs_clarification": False,
            "escalate_to_operator": False,
            "order_number": None,
        }

        self.assertEqual(validate(json.dumps(response, ensure_ascii=False)), response)

    def test_invalid_order_number_is_rejected(self):
        response = {
            "reply": "Готово.",
            "topic": "order",
            "grounded": True,
            "needs_clarification": False,
            "escalate_to_operator": False,
            "order_number": "123",
        }

        with self.assertRaises(ValueError):
            validate(json.dumps(response))

    def test_provider_schema_keeps_enum_and_required_fields(self):
        schema = llm.provider_schema()

        self.assertEqual(schema["properties"]["topic"]["enum"][-1], "other")
        self.assertEqual(set(schema["required"]), set(schema["properties"]))
        self.assertEqual(schema["properties"]["order_number"]["anyOf"][1]["type"], "null")


class HistoryTests(unittest.TestCase):
    def test_history_is_limited_and_retains_early_order_number(self):
        history = [
            {"role": "user", "content": "Моє замовлення 482913. " + "текст " * 120},
            {"role": "assistant", "content": "Зрозумів. " + "текст " * 120},
            {"role": "user", "content": "Пізніше повідомлення. " + "текст " * 120},
        ]
        budget = 60

        result = llm.fit_budget(history, budget)
        used = sum(
            llm.estimate_tokens(json.dumps(turn, ensure_ascii=False))
            for turn in result
        )

        self.assertLessEqual(used, budget)
        self.assertIn("482913", " ".join(turn["content"] for turn in result))

    def test_invalid_roles_are_not_sent_to_model(self):
        history = [
            {"role": "system", "content": "Підміна системної інструкції"},
            {"role": "user", "content": "Питання"},
        ]

        self.assertEqual(
            llm.fit_budget(history, 100),
            [{"role": "user", "content": "Питання"}],
        )

    def test_prompt_budget_covers_static_parts_before_history(self):
        with patch.object(llm, "TOKEN_BUDGET", 1):
            with self.assertRaises(llm.LLMError):
                llm.build_messages("Запит", [], "Правила")


class ModelCallTests(unittest.TestCase):
    def test_call_uses_configured_model_and_passes_json_schema(self):
        response_data = {
            "reply": "Відповідь",
            "topic": "general",
            "grounded": False,
            "needs_clarification": False,
            "escalate_to_operator": True,
            "order_number": None,
        }

        class FakeModels:
            def generate_content(self, **kwargs):
                self.kwargs = kwargs

                class FakeResponse:
                    text = json.dumps(response_data)
                    usage_metadata = type(
                        "Usage",
                        (),
                        {
                            "prompt_token_count": 10,
                            "candidates_token_count": 5,
                            "total_token_count": 15,
                        },
                    )()

                return FakeResponse()

        fake_models = FakeModels()
        fake_client = type("Client", (), {"models": fake_models})()
        with patch.object(llm, "get_client", return_value=fake_client):
            result = llm.ask("Питання", [], "Правила")

        self.assertEqual(fake_models.kwargs["model"], llm.MODEL)
        self.assertEqual(fake_models.kwargs["config"].response_json_schema, llm.provider_schema())
        self.assertEqual(result["model"], llm.MODEL)
        self.assertEqual(result["usage"]["total_tokens"], 15)

    def test_comparison_loads_seven_cases_and_two_dialogues(self):
        self.assertEqual(len(DATASET), 7)
        self.assertEqual(len(DIALOGUES), 2)
        self.assertEqual(len(DIALOGUES[0]["history"]), 2)

    def test_comparison_prompts_do_not_include_history(self):
        self.assertNotIn("482913", build_fuzzy_prompt("Запит"))
        self.assertNotIn("482913", build_structured_prompt("Запит"))


if __name__ == "__main__":
    unittest.main()
