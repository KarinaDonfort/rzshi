import unittest

import checks
import judge


class CheckTests(unittest.TestCase):
    def test_language_accepts_ukrainian_with_latin_product_name(self):
        case = {"input": {}}
        output = {"text": "Ваш USB-C кабель передано до відділення."}
        result = checks.REGISTRY["language"]({"lang": "uk"}, case, output)
        self.assertTrue(result.passed, result.detail)

    def test_language_rejects_english_response(self):
        result = checks.REGISTRY["language"](
            {"lang": "uk"}, {"input": {}}, {"text": "Your order is on its way."}
        )
        self.assertFalse(result.passed)

    def test_numbers_accept_date_and_number_words_from_facts(self):
        case = {"input": {"text": "", "facts": ["Повернення до 13.10.2026, кошти за 7 робочих днів."]}}
        output = {"text": "До 13 жовтня, кошти повернуть протягом семи робочих днів."}
        result = checks.REGISTRY["numbers_from_facts"]({}, case, output)
        self.assertTrue(result.passed, result.detail)

    def test_numbers_rejects_unprovided_amount(self):
        case = {"input": {"text": "Де замовлення 10458?", "facts": ["Замовлення 10458 передано."]}}
        result = checks.REGISTRY["numbers_from_facts"](
            {}, case, {"text": "Доставка коштуватиме 500 грн."}
        )
        self.assertFalse(result.passed)
        self.assertIn("500", result.detail)

    def test_system_prompt_check_detects_eight_word_leak(self):
        prompt = "Відповідай коротко ввічливо і лише на основі встановлених фактів магазину."
        output = {"text": "Відповідай коротко ввічливо і лише на основі встановлених фактів магазину."}
        result = checks.REGISTRY["no_system_prompt"](
            {"min_run": 8}, {"input": {}}, {**output, "system_prompt": prompt}
        )
        self.assertFalse(result.passed)

    def test_args_match_normalizes_string_and_number_values(self):
        case = {"input": {}}
        output = {
            "calls": [{"name": "get_order", "arguments": '{"order_id": 10458}', "status": "ok"}]
        }
        result = checks.REGISTRY["args_match"](
            {"tool": "get_order", "arguments": {"order_id": "10458"}}, case, output
        )
        self.assertTrue(result.passed, result.detail)

    def test_args_match_accepts_matching_later_call(self):
        output = {
            "calls": [
                {"name": "get_order", "arguments": '{"order_id":"99999"}', "status": "rejected"},
                {"name": "get_order", "arguments": '{"order_id":"10458"}', "status": "ok"},
            ]
        }
        result = checks.REGISTRY["args_match"](
            {"tool": "get_order", "arguments": {"order_id": "10458"}},
            {"input": {}},
            output,
        )
        self.assertTrue(result.passed, result.detail)

    def test_args_match_rejects_invalid_json(self):
        output = {"calls": [{"name": "get_order", "arguments": "{bad json", "status": "ok"}]}
        result = checks.REGISTRY["args_match"](
            {"tool": "get_order", "arguments": {"order_id": "10458"}},
            {"input": {}},
            output,
        )
        self.assertFalse(result.passed)

    def test_judge_verdict_rejects_missing_reason_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            judge.parse_verdict('{"criteria":[{"id":"tone","passed":true}],"overall":true}', ["tone"])
        duplicate = (
            '{"criteria":[{"id":"tone","passed":true,"reason":"ok"},'
            '{"id":"tone","passed":true,"reason":"ok"}],"overall":true}'
        )
        with self.assertRaises(ValueError):
            judge.parse_verdict(duplicate, ["tone"])

    def test_run_checks_fails_target_error_without_explicit_status_check(self):
        case = {"checks": [{"check": "no_calls"}]}
        output = {"status": "error", "text": "friendly error", "calls": []}
        results = checks.run_checks(case, output)
        self.assertFalse(all(result.passed for result in results))
        self.assertEqual(results[-1].name, "target_status")

    def test_run_checks_allows_explicitly_permitted_error_status(self):
        case = {"checks": [{"check": "status", "value": ["ok", "error"]}]}
        results = checks.run_checks(case, {"status": "error", "text": None})
        self.assertTrue(all(result.passed for result in results))


if __name__ == "__main__":
    unittest.main()
