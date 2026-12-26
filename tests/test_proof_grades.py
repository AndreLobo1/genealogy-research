"""Check the warning for a Probable grade that rests on one index or derivative source. All records are fictional."""
import unittest

from scripts import evidence_audit as audit


def warnings(status, *artifacts):
    rows = {f"A-{n}": dict(artifact_id=f"A-{n}", independence_group=group, originality=originality, status=note)
            for n, (group, originality, note) in enumerate(artifacts, 1)}
    found = audit.support_warnings("C-1", status, list(rows), [], rows)
    return [w for w in found if "one index or derivative source" in w]


class TestWeakProbable(unittest.TestCase):
    def test_one_index_or_derivative_source_warns(self):
        for originality in ("index", "derivative", "Derivative"):
            with self.subTest(originality=originality):
                self.assertEqual(len(warnings("probable", ("X", originality, "verified"))), 1)
        self.assertEqual(len(warnings("probable", ("X", "index", "verified"), ("X", "derivative", "verified"))), 1)

    def test_a_lead_does_not_hide_the_weak_source(self):
        self.assertEqual(len(warnings("probable", ("X", "index", "verified"), ("Y", "original", "lead-only"))), 1)

    def test_stronger_support_or_a_lower_grade_is_quiet(self):
        for originality in ("original", "image-of-original", "official-extract", "transcription"):
            with self.subTest(originality=originality):
                self.assertEqual(warnings("probable", ("X", originality, "verified")), [])
        self.assertEqual(warnings("probable", ("X", "index", "verified"), ("Y", "derivative", "verified")), [])
        self.assertEqual(warnings("probable", ("X", "index", "verified"), ("X", "image-of-original", "verified")), [])
        self.assertEqual(warnings("possible", ("X", "index", "verified")), [])
        self.assertEqual(warnings("probable", ("X", "index", "lead-only")), [])


if __name__ == "__main__":
    unittest.main()
