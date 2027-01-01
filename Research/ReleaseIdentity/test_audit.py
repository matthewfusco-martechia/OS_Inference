import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).parent
m = runpy.run_path(str(HERE / "audit.py"))
data = json.loads((HERE / "observed.json").read_bytes())
objects = m["ordered_objects"]()
revisions = m["REVISIONS"]
confirm = m["confirm"]


class ManifestTests(unittest.TestCase):
    def test_record(self):
        result = confirm(objects, revisions, data)
        self.assertEqual(result["matched_objects"], 20)
        self.assertEqual(result["different_project_objects"], 19)
        self.assertFalse(result["launch_allowed"] or result["physical_inventory_rechecked"])

    def test_all_neighbors(self):
        for i in range(19):
            copy = objects[:]
            copy[i:i+2] = copy[i:i+2][::-1]
            with self.assertRaises(ValueError):
                confirm(copy, revisions, data)

    def test_intact_name_different_object(self):
        for i, (name, value) in enumerate(objects):
            wrong = objects[:]
            wrong[i] = (name, '0'*64)
            self.assertNotEqual(wrong[i][1], value)
            self.assertRaises(ValueError, confirm, wrong, revisions, data)

    def test_project_role(self):
        other = json.loads((m['EVIDENCE']/'fit-8192-01/data/plan.json').read_bytes())['build']['release']
        alternatives = [(key, other[key]) for key, _ in objects]
        self.assertEqual(len(alternatives), 20)
        self.assertRaises(ValueError, confirm, alternatives, revisions, data)

    def test_incomplete_or_duplicate(self):
        for rows in (objects[:-1], objects + objects[:1], objects[:19] + objects[:1]):
            self.assertRaises(ValueError, confirm, rows, revisions, data)

    def test_each_revision(self):
        for key in revisions:
            bad = dict(revisions)
            bad[key] = '0'*40
            self.assertRaises(ValueError, confirm, objects, bad, data)
            bad.pop(key)
            self.assertRaises(ValueError, confirm, objects, bad, data)

    def test_not_a_build_or_run(self):
        for key, value in [('launch_allowed', True), ('forced_completed', 1),
                           ('current_binary_verified', True), ('natural_completed', 1),
                           ('same_root_exit', 0), ('separate_audit_exit', False),
                           ('verified_shared_owners', 11), ('ordered', 'f'*64),
                           ('tokenizer_verified', True), ('same_root_check', 'passed')]:
            self.assertRaises(ValueError, confirm, objects, revisions, dict(data, **{key: value}))

    def test_incomplete_kit(self):
        self.assertRaises(ValueError, m['inspect_kit'], HERE.resolve())
