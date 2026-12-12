import json
import unittest

from corrective_rag import CorrectiveRAG, Passage
from corrective_rag.pipeline import NO_ANSWER, SCHEMA

A, B, C = Passage("a", "Warranty: 2 years."), Passage("b", "Cake recipe."), Passage("c", "Batteries: 6 months.")


class Script:
    """Grades from a table and records the prompts."""

    def __init__(self, verdicts, rounds, answer="2 years [1]."):
        self.verdicts, self.rounds, self.answer, self.prompts = verdicts, list(rounds), answer, []

    def data(self, system, prompt, schema):
        self.prompts.append(prompt)
        lines = prompt.split("Passages to grade:\n")[1].splitlines()
        passages = [json.loads(line) for line in lines if line.startswith("{")]
        grades = [{"number": p["number"], "reason": "r", "verdict": self.verdicts[p["source"]]}
                  for p in passages if p["source"] in self.verdicts]
        missing, query = self.rounds.pop(0)
        return {"grades": grades, "missing": missing, "query": query}

    def text(self, system, prompt):
        self.prompts.append(prompt)
        return self.answer


def searcher(**table):
    return lambda query, limit: table.get(query.replace(" ", "_"), [])[:limit]


class Ask(unittest.TestCase):
    def test_irrelevant_passages_are_left_out(self):
        model = Script({"a": "relevant", "b": "irrelevant"}, [("", "")])
        result = CorrectiveRAG(searcher(q=[B, A]), model).ask("q")
        self.assertEqual((result.status, result.cited, result.queries), ("answered", [A], ["q"]))
        self.assertNotIn("Cake", model.prompts[-1])

    def test_searches_again_for_what_is_missing(self):
        model = Script({"a": "partial", "c": "relevant"}, [("batteries", "battery life"), ("", "")], "x [1][2]")
        result = CorrectiveRAG(searcher(q=[A], battery_life=[A, C]), model).ask("q")
        self.assertEqual((result.status, result.queries), ("answered", ["q", "battery life"]))
        self.assertEqual(result.cited, [C, A])  # relevant before partial
        self.assertEqual([g.passage for g in result.grades], [A, C])  # A is graded once
        self.assertIn('"number": 2, "source": "c"', model.prompts[1])

    def test_nothing_useful_means_no_answer_call(self):
        model = Script({"b": "irrelevant"}, [("all", "more"), ("all", "more")])
        result = CorrectiveRAG(searcher(q=[B]), model).ask("q")
        self.assertEqual((result.status, result.text, result.queries), ("no_answer", NO_ANSWER, ["q", "more"]))
        self.assertEqual(len(model.prompts), 2)

    def test_fallback_is_used_once_and_graded(self):
        model = Script({"a": "relevant", "b": "irrelevant"}, [("all", ""), ("", "")])
        result = CorrectiveRAG(searcher(q=[B]), model, fallback=searcher(q=[A])).ask("q")
        self.assertEqual((result.status, result.cited), ("answered", [A]))

    def test_search_limit_and_partial(self):
        model = Script({"a": "relevant"}, [("x", "1"), ("x", "2")])
        result = CorrectiveRAG(searcher(q=[A]), model, max_searches=2).ask("q")
        self.assertEqual((result.status, result.missing, result.queries), ("partial", "x", ["q", "1"]))

    def test_bad_model_output(self):
        # "a" gets no grade, and the answer cites a passage that doesn't exist
        model = Script({"c": "relevant"}, [("", "")], "6 months [1][7]")
        result = CorrectiveRAG(searcher(q=[A, C]), model).ask("q")
        self.assertEqual([g.verdict for g in result.grades], ["irrelevant", "relevant"])
        self.assertEqual((result.cited, result.bad_citations), ([C], [7]))

    def test_settings(self):
        for settings in ({"limit": 0}, {"max_searches": 0}):
            with self.assertRaises(ValueError):
                CorrectiveRAG(searcher(), Script({}, []), **settings)
        self.assertEqual(SCHEMA["required"], ["grades", "missing", "query"])


if __name__ == "__main__":
    unittest.main()
