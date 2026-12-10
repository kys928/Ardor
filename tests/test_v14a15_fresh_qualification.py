"""Fresh qualification is a separate evaluation, not training data."""
import copy
import unittest
from collections import Counter
from Erratum.v14a15_fresh_qualification import build_panel, assess_blind_grades, GATES
from Erratum.v14a14_signal_dataset import build_pairs, digest

class FreshQualificationContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = build_panel()

    def test_exact_cardinality_and_nonempty_requirements(self):
        self.assertEqual(len(self.panel),42)
        self.assertEqual(len({r["id"] for r in self.panel}),42)
        self.assertEqual(Counter(r["semantic_family"] for r in self.panel if r["panel"]=="target"),
                         {k:4 for k in ("definition_mechanism","exploding_gradients","norm_threshold","optimizer_stability","backprop_stability","learning_rate_comparison","false_premise_correction")})
        self.assertEqual(set(Counter(r["route"] for r in self.panel if r["panel"]=="broad").values()),{2})
        self.assertTrue(all(r["required_facts"] and r["chosen"] and r["prompt"].endswith("\n-") for r in self.panel))
        self.assertEqual(digest(self.panel),digest(build_panel()))

    def make_inputs(self):
        old={r["id"]:("adequate" if r["panel"]=="broad" else "inadequate") for r in self.panel}
        new={r["id"]:"adequate" for r in self.panel}
        grades={"parent":old,"candidate":new}
        metrics={"parent":{"high_repetition_count":4,"reference_boundary_eos":.96},
                 "candidate":{"high_repetition_count":0,"reference_boundary_eos":.9}}
        return grades,metrics

    def test_pass_requires_all_scientific_gates(self):
        grades,metrics=self.make_inputs()
        report=assess_blind_grades(self.panel,grades,metrics)
        self.assertTrue(report["all_pass"])
        self.assertFalse(report["checkpoint_promotion_performed"])

    def test_broad_route_regression_blocks_candidate(self):
        grades,metrics=self.make_inputs()
        victim=next(r for r in self.panel if r["panel"]=="broad")
        grades["candidate"][victim["id"]]="inadequate"
        result=assess_blind_grades(self.panel,grades,metrics)
        self.assertFalse(result["all_pass"])
        self.assertFalse(result["checks"]["broad_route_no_regression"])

    def test_eos_repetition_and_invalid_metrics_block(self):
        for key,value in (("reference_boundary_eos",.79),("reference_boundary_eos",float("nan")),
                          ("high_repetition_count",3),("high_repetition_count",-1)):
            with self.subTest(key=key,value=value):
                grades,metrics=self.make_inputs()
                metrics["candidate"][key]=value
                self.assertFalse(assess_blind_grades(self.panel,grades,metrics)["all_pass"])

    def test_missing_weak_family_and_incomplete_verdicts_block(self):
        grades,metrics=self.make_inputs()
        for row in self.panel:
            if row["semantic_family"]=="backprop_stability":
                grades["candidate"][row["id"]]="uncertain"
        self.assertFalse(assess_blind_grades(self.panel,grades,metrics)["checks"]["all_weak_families_improve"])
        del grades["candidate"][self.panel[0]["id"]]
        with self.assertRaises(ValueError):
            assess_blind_grades(self.panel,grades,metrics)

if __name__=="__main__":
    unittest.main()
