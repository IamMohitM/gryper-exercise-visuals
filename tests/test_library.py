"""Repository checks that run with the Python standard library."""
import ast
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from engine.paths import LIBRARY, ROOT, exercises, read
from engine.brand import validate, prepare
from library_tools import INDEX, authored_files, check_model, generate, validate_exercise
from visuals import resolve


class LibraryTests(unittest.TestCase):
    def test_exercise_data(self):
        paths = exercises()
        self.assertTrue(paths)
        self.assertEqual(len(paths), len(list((ROOT / "exercises").glob("ev*"))))
        for key, path in paths.items():
            with self.subTest(key=key):
                data = validate_exercise(path)
                self.assertEqual(key, data["assetId"])
                self.assertEqual([key], resolve([data["slug"]], paths))
                self.assertEqual([key], resolve([str(int(key[2:]))], paths))
                self.assertTrue(data["muscleKeys"]["primary"])
                for step in data["learn"]:
                    self.assertIn(step["view"], ("diag", "front", "rear", "side"))
                    self.assertTrue(step["cue"] and step["title"])
                tree = ast.parse(path.with_name("build.py").read_text())
                self.assertIn("build", [n.name for n in tree.body if isinstance(n, ast.FunctionDef)])

    def test_brand_files(self):
        brands = {p.parent.name: validate(p.parent) for p in (ROOT / "brands").glob("*/brand.json")}
        neutral = brands["neutral"]
        self.assertFalse(any(neutral["show"].values()))
        for key in ("mark", "wordmark", "wallLogo"):
            self.assertIsNone(neutral[key])
        self.assertTrue(all(brands["example"]["show"].values()))
        self.assertEqual("NORTHLINE", brands["example"]["wordmark"])
        with self.assertRaises(ValueError):
            prepare("example", LIBRARY, False)

    def test_index(self):
        self.assertEqual(read(INDEX), generate())

    def test_models(self):
        for path in LIBRARY.rglob("*.glb"):
            check_model(path)

    def test_line_limits(self):
        for path in authored_files():
            self.assertLess(len(path.read_text().splitlines()), 400, path)

    def test_no_local_details(self):
        """No home folders or private IDs. List more words, one per line, in a file named by VISUALS_EXCLUDED_WORDS."""
        pattern = r"/[Uu]sers/[^/]+/|[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}"
        if filename := os.environ.get("VISUALS_EXCLUDED_WORDS"):
            words = [re.escape(w.strip()) for w in Path(filename).read_text().splitlines() if w.strip()]
            pattern += r"|(?<![a-z0-9])(?:" + "|".join(words) + r")(?![a-z0-9])"
        for path in [*authored_files(), INDEX, *(ROOT / "sources").glob("ev*/*/checks.json")]:
            self.assertIsNone(re.search(pattern, path.read_text(), re.I), path)

    def test_reject_out_of_range(self):
        sample = next(iter(exercises().values()))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / sample.parent.name
            folder.mkdir()
            (folder / "build.py").touch()
            data = read(sample)
            data["learn"][0]["end"] = data["frames"] + 1
            path = folder / "exercise.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Invalid frame"):
                validate_exercise(path)
