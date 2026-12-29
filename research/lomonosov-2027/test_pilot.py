"""Small synthetic fixtures. No local corpus, weights or human answers required."""
from pathlib import Path
import tempfile
import unittest

import openpyxl

from compare import changes, read_decisions, read_form, review, score
from pilot import decode, jobs, payload

ROWS = [
    dict(no=14, text="Мир, мир!", idx=1, candidates=[
        [0, 3, "Мир", "Радость"], [5, 8, "мир", "Доверие"], [5, 8, "мир", "Радость"]]),
    dict(no=19, text="Ах!", idx=0, candidates=[[0, 2, "Ах", "Удивление"]]),
]


class PilotTest(unittest.TestCase):
    def test_positions(self):
        group = payload(ROWS[0], [0, 1, 2])["messages"][1]["content"]
        self.assertIn("【1: Мир】, 【2: мир】!", group)
        self.assertIn("2. мир — Радость", group)
        self.assertIn("Мир, 【1: мир】!", payload(ROWS[0], [1])["messages"][1]["content"])
        self.assertEqual([idx for _, idx in jobs(ROWS, "target")], [[1], [0]])
        self.assertEqual(len(list(jobs(ROWS, "single"))), 4)

    def test_decode(self):
        def answer(content, end="stop"):
            return decode(dict(choices=[dict(message=dict(content=content), finish_reason=end)]), 2)
        good = '{"p2":"Неясно","p1":"Да"}'
        self.assertEqual(answer(good), ["Да", "Неясно"])
        with self.assertRaises(ValueError):
            answer(good, "length")
        for bad in ['{"p1":"Да"}', '{"p1":"Да","p1":"Да","p2":"Нет"}',
                    '{"p1":"Да","p2":"Нет","p3":"Да"}', '{"p1":"Да","p2":"?"}']:
            with self.assertRaises(ValueError):
                answer(bad)

    def test_shuffled_form(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "form.xlsx"
            book = openpyxl.Workbook()
            sheet = book.active
            sheet.title = "Разметка"
            sheet["A1"] = "Бланк A / 2"
            sheet["A4"] = "№"
            sheet.append([19, "【Ах】!", "Удивление", "Да"])
            sheet.append([14, "Мир, 【мир】!", "Доверие", "Неясно"])
            book.save(file)
            self.assertEqual(read_form(file, "A", ROWS), {14: "Неясно", 19: "Да"})
            with self.assertRaises(ValueError):
                read_form(file, "B", ROWS)
            for cell, value in [("A6", 19), ("B6", "【Мир】, мир!"), ("C6", "Страх"),
                                ("D6", None), ("D6", '=1'), ("D6", "Может быть")]:
                old = sheet[cell].value
                sheet[cell] = value
                book.save(file)
                with self.assertRaises(ValueError):
                    read_form(file, "A", ROWS)
                sheet[cell] = old

    def test_dispute(self):
        a, b = {14: "Нет", 19: "Да"}, {14: "Да", 19: "Да"}
        self.assertEqual(review(a, a)[1], a)
        report, gold = review(a, b)
        self.assertEqual(report["disputes"], [14])
        self.assertIsNone(gold)
        self.assertEqual(review(a, b, {"14": "Неясно"})[1], {14: "Неясно", 19: "Да"})
        for invalid in [{}, {"14": "?"}, {"14": "Да", "19": "Нет"}]:
            with self.assertRaises(ValueError):
                review(a, b, invalid)

    def test_agreement(self):
        a = {1: "Нет", 2: "Да", 3: "Нет", 4: "Неясно"}
        b = {1: "Да", 2: "Да", 3: "Неясно", 4: "Неясно"}
        stats, _ = review(a, b)
        self.assertAlmostEqual(stats["kappa"], 1 / 3)
        self.assertEqual(stats["opposite"], 1)
        self.assertEqual(stats["both_unclear"], 1)
        self.assertIsNone(review({1: "Да"}, {1: "Да"})[0]["kappa"])

    def test_consensus(self):
        a, b = {14: "Нет", 19: "Да"}, {14: "Да", 19: "Да"}
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "decisions.xlsx"
            book = openpyxl.Workbook()
            sheet = book.active
            sheet.title = "Согласование"
            sheet["A4"] = "№"
            sheet.append([14, "Мир, [мир]!", "Доверие", "Нет", "Да", "Неясно"])
            book.save(file)
            data = read_decisions(file, ROWS, a, b)
            self.assertEqual(review(a, b, data)[1], {14: "Неясно", 19: "Да"})
            sheet.title = "Разметка"
            book.save(file)
            with self.assertRaises(ValueError):
                read_decisions(file, ROWS, a, b)
            sheet["F4"] = "Общий ответ"
            book.save(file)
            self.assertEqual(read_decisions(file, ROWS, a, b), data)
            for col, value in [("A", 18), ("B", "【Мир】, мир!"), ("D", "Да"),
                               ("F", None), ("F", "=1")]:
                cell = sheet[col + "5"]
                original, cell.value = cell.value, value
                book.save(file)
                with self.assertRaises(ValueError):
                    read_decisions(file, ROWS, a, b)
                cell.value = original
            sheet.append([c.value for c in sheet[5]])
            book.save(file)
            with self.assertRaises(ValueError):
                read_decisions(file, ROWS, a, b)
            file = file.with_suffix(".json")
            file.write_text('{"14": "Нет"}', encoding="utf-8")
            self.assertEqual(read_decisions(file, ROWS, a, b), {"14": "Нет"})

    def test_keep_unclear(self):
        gold = {1: "Нет", 2: "Да", 3: "Неясно", 4: "Да"}
        model = {1: "Нет", 2: "Неясно", 3: "Нет", 4: "Нет"}
        self.assertEqual(changes(gold, model), {"labels": 3, "actions": 2})
        self.assertEqual(score(gold, model), dict(clear=3, excluded=1, exact=1,
                        unclear_model=1, correct_actions=2, removed_false=1, lost_true=1))
        self.assertEqual(score({1: "Неясно"}, {1: "Да"})["clear"], 0)


if __name__ == "__main__":
    unittest.main()
