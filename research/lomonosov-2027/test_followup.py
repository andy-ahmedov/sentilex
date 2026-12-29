"""Small independent fixtures for the paired single-pair trial."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from followup import PROMPTS, predict, read, select
import pilot


def sentence(no, lemma, category):
    text = f"Это достаточно длинная тестовая фраза с номером {no}."
    return dict(number=no, text=text, markers=[
        dict(start=0, end=3, text="Это", lemma=lemma, categories=[category])])


class PairedTest(unittest.TestCase):
    def test_select(self):
        sentences = [sentence(i, lemma, k) for i, (lemma, k) in enumerate(
            [("a", 0), ("b", 1), ("c", 1), ("b", 0), ("d", 0), ("d", 0), ("e", 1)], 1)]
        original = dict(no=2, text=sentences[1]["text"], candidates=[[0, 3, "Это", "y"]], idx=0)
        data = select(sentences, [original], ("x", "y"), 1)
        self.assertEqual({row["lemma"] for row in data}, {"d", "e"})
        self.assertEqual({row["candidates"][0][-1] for row in data}, {"x", "y"})
        self.assertEqual(data, select(sentences, [original], ("x", "y"), 1))
        with self.assertRaises(ValueError):
            select(sentences, [original], ("x", "y"), 2)

    @patch("pilot.request")
    def test_only_instruction_changes(self, request):
        row = dict(no=8, text="Мир, мир!", idx=1, candidates=[
            [0, 3, "Мир", "Радость"], [5, 8, "мир", "Доверие"]])
        original = pilot.payload(row, [1])
        request.return_value = {"choices": [{"finish_reason": "stop",
                                             "message": {"content": '{"p1":"Нет"}'}}]}
        for instruction in PROMPTS.values():
            out, = predict((1, "key"), [row], instruction)
            self.assertEqual((out["no"], out["idx"], out["label"]), (8, 1, "Нет"))
            body = request.call_args.args[-1]
            self.assertEqual(body["messages"][0]["content"], instruction)
            body["messages"][0]["content"] = pilot.SYSTEM
            self.assertEqual(body, original)

    def test_run_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = [dict(no=i, idx=0) for i in range(48)]
            answers = [dict(no=i, idx=0, label="Нет") for i in range(48)]
            files = {"pilot.json": pilot.DATA_SHA}
            for model in pilot.MODEL_FILES:
                (root / model).mkdir()
                for version in PROMPTS:
                    p = root / model / f"dev-{version}.json"
                    p.write_bytes(pilot.json_bytes(answers))
                    files[str(p.relative_to(root))] = pilot.sha(p)
            for name, payload in (("dev.json", data), ("instructions.json", PROMPTS)):
                (root / name).write_bytes(pilot.json_bytes(payload))
                files[name] = pilot.sha(root / name)
            with self.assertRaises(FileNotFoundError):
                read(root, "dev")
            info = dict(files=files, models=pilot.MODEL_FILES)
            (root / "complete.json").write_text(json.dumps(info), encoding="utf-8")
            self.assertEqual(len(read(root, "dev")[1]), 4)
            path = root / "9b/dev-v2.json"
            path.write_bytes(pilot.json_bytes(answers[:-1]))
            with self.assertRaisesRegex(ValueError, "Changed file"):
                read(root, "dev")
            files["9b/dev-v2.json"] = pilot.sha(path)
            (root / "complete.json").write_text(json.dumps(info), encoding="utf-8")
            with self.assertRaises(ValueError):
                read(root, "dev")


if __name__ == "__main__":
    unittest.main()
