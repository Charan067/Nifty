import ast
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class SourceIntegrityTests(unittest.TestCase):
    def test_all_python_files_parse(self):
        for path in ROOT.rglob("*.py"):
            if "__pycache__" in path.parts:
                continue
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_index_sizes(self):
        namespace = {}
        exec((ROOT / "config.py").read_text(encoding="utf-8"), namespace)
        self.assertEqual(len(namespace["NIFTY_50"]), 50)
        self.assertEqual(len(namespace["SENSEX_30"]), 30)
        self.assertEqual(namespace["INDEX_CONSTITUENTS_LAST_VERIFIED"], "2026-08-20")

    def test_old_fake_charge_and_recurrence_values_are_gone(self):
        config = (ROOT / "config.py").read_text(encoding="utf-8")
        self.assertNotIn("0.0625 / 100", config)
        self.assertNotIn("recurrence_days", config)

    def test_guest_custom_id_is_not_exposed(self):
        app = (ROOT / "app.py").read_text(encoding="utf-8")
        self.assertNotIn("custom_trader_id_input", app)


if __name__ == "__main__":
    unittest.main()
