"""CPU contract tests for the v14a15 signal-integrity repair.

Real pinned dataset, actual shared EOS batching/loss, and a tiny CPU model;
no canonical checkpoint, RunPod allocation, or model-quality claims.
"""
from __future__ import annotations
from collections import Counter
import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from Erratum.v14a14_controlled_eos_train import PIN, preflight, verify_single_user_review
from Erratum.v14a14_signal_dataset import build_pairs
from Erratum.v14a15_exact_exposure import (
    BATCH_ROWS, FAMILY_COUNTS, PASSES, ROWS, UPDATES, ExactExposureSampler,
    build_schedule, schedule_digest,
)


class ExactExposureContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.control, cls.causal, cls.holdout, cls.pins = preflight()

    def test_exact_two_passes_on_actual_reviewed_corpus(self):
        schedule = build_schedule(self.causal, 1729)
        self.assertEqual(len(schedule), 160)
        ids = {r["id"] for r in self.causal}
        for p in range(PASSES):
            self.assertEqual(Counter(schedule[p*ROWS:(p+1)*ROWS]), Counter(ids))
        self.assertEqual(Counter(schedule), Counter({i:2 for i in ids}))
        by_id = {r["id"]:r["semantic_family"] for r in self.causal}
        self.assertEqual(Counter(by_id[i] for i in schedule),
                         Counter({k:v*2 for k,v in FAMILY_COUNTS.items()}))
        for start in range(0, len(schedule), 10):
            self.assertEqual(Counter(by_id[i] for i in schedule[start:start+10]),
                             Counter({k:v//8 for k,v in FAMILY_COUNTS.items()}))

    def test_determinism_independent_of_row_order_and_chosen_text(self):
        expected = build_schedule(self.causal, 1729)
        self.assertEqual(expected, build_schedule(list(reversed(self.causal)), 1729))
        self.assertEqual(expected, build_schedule(self.control, 1729))
        self.assertNotEqual(expected, build_schedule(self.causal, 1730))

    def test_sampler_delivers_frozen_targets_without_recycling(self):
        sampler = ExactExposureSampler(self.causal, 1729)
        original = {r["id"]:r for r in self.causal}
        observed = []
        for _ in range(UPDATES):
            batch = sampler.next_batch(BATCH_ROWS)
            self.assertEqual(len(batch), BATCH_ROWS)
            self.assertTrue(all(original[r["id"]] == r for r in batch))
            observed.extend(r["id"] for r in batch)
        self.assertEqual(observed, build_schedule(self.causal, 1729))
        with self.assertRaises(RuntimeError):
            sampler.next_batch(4)
        with self.assertRaises(ValueError):
            ExactExposureSampler(self.causal, 1729).next_batch(3)

    def test_fail_closed_for_invalid_corpora(self):
        with self.assertRaises(ValueError):
            build_schedule(self.causal[:-1], 1729)
        duplicate = list(self.causal)
        duplicate[0] = duplicate[1]
        with self.assertRaises(ValueError):
            build_schedule(duplicate, 1729)
        invalid = copy.deepcopy(self.causal)
        invalid[0]["semantic_family"] = "wrong"
        with self.assertRaises(ValueError):
            build_schedule(invalid, 1729)

    def test_review_and_split_pins_unchanged(self):
        self.assertEqual(self.pins, PIN)
        self.assertEqual(len(self.holdout), 28)
        self.assertTrue({r["id"] for r in self.causal}.isdisjoint(
            {r["id"] for r in self.holdout}))
        _, _, data = build_pairs()
        review = verify_single_user_review(self.causal, data["manifest"])
        self.assertEqual(review["first_user_approved"], 80)
        self.assertEqual(review["independent_second_review"], "NOT_PERFORMED")

    def test_legacy_replays_observed_v14a14_schedule(self):
        from Erratum.ardor_v14a6_learning_dynamics_probe import TargetPulseSampler
        sampler = TargetPulseSampler(self.causal, seed=1729)
        ids = [r["id"] for _ in range(40) for r in sampler.next_batch(4)]
        self.assertEqual(schedule_digest(ids),
                         "0e516d6b9adc132b7b0310cb9a756e80f78d51bbc624224a6ba34daa016a019b")
        self.assertEqual(Counter(Counter(ids).values()), {1:28,2:24,3:28})


class SignalTraceContract(unittest.TestCase):
    def test_same_loss_and_gradient_with_diagnostic_trace(self):
        import torch
        from Erratum.ardor_v14a10_eos_supervision_ablation import (
            eos_supervised_batch, eos_continuation_ce
        )

        class TokenizerStub:
            def encode(self, text, add_special_tokens=False):
                self.assert_no_specials(add_special_tokens)
                return SimpleNamespace(ids=[int(x) for x in text.split()])
            @staticmethod
            def assert_no_specials(add):
                if add:
                    raise RuntimeError("Unexpected implicit special tokens")

        class TinyLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = torch.nn.Embedding(16, 8)
                self.out = torch.nn.Linear(8, 16)
            def forward(self, x):
                return self.out(self.emb(x))

        tok = TokenizerStub()
        rows = [
            {"id":"a","prompt":"8 9","chosen":"10 11", "route":"gradient_clipping",
             "source":"behavior","semantic_family":"definition_mechanism"},
            {"id":"b","prompt":"8 12 9","chosen":"13", "route":"gradient_clipping",
             "source":"behavior","semantic_family":"norm_threshold"},
        ]
        x,y,m = eos_supervised_batch(rows,tok,max_len=16,pad_id=0,eos_id=3,
                                     device=torch.device("cpu"))
        self.assertEqual(y.tolist(), [[-100,10,11,3],[-100,-100,13,3]])
        self.assertEqual(x.tolist(), [[8,9,10,11],[8,12,9,13]])
        self.assertEqual(m["eos_labels"], 2)
        torch.manual_seed(928)
        a = TinyLM()
        b = copy.deepcopy(a)
        la, sa = eos_continuation_ce(a,tok,rows,torch.device("cpu"),max_len=16,pad_id=0)
        lb, sb = eos_continuation_ce(b,tok,rows,torch.device("cpu"),max_len=16,pad_id=0,
                                    trace_signal=True)
        self.assertTrue(torch.equal(la,lb))
        la.backward()
        lb.backward()
        for pa,pb in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(pa.grad,pb.grad))
        self.assertEqual({k:v for k,v in sb.items() if k!="signal_trace"},sa)
        trace=sb["signal_trace"]
        self.assertEqual(trace["answer_token_counts"],[2,1])
        for k in ("first_token_mean_probability","own_target_eos_mean_probability"):
            self.assertGreater(trace[k],0)
            self.assertLessEqual(trace[k],1)

    def test_generation_trace_records_budget_without_changing_score(self):
        import torch
        from Erratum.v14a4_diagnostics import evaluate_clean_family

        class Model:
            def eval(self): return self

        class History:
            @staticmethod
            def enc(tok,prompt): return [8,9]
            @staticmethod
            def generate(model,tok,prompt,device,args,special):
                ids=[8,9] if prompt.startswith("Stop") else [8]*args.max_gen_tokens
                return {"text":"Gradient clipping reduces excessive gradients before the optimizer step.",
                        "token_ids":ids,"empty":False,"first_special":False,
                        "word_count":10,"repetition_rate":0.0}
            @staticmethod
            def sem_check(route,text):
                return {"failures":[],"model_loop":{"has_model_loop":False}}

        rows=[{"id":i,"route":"gradient_clipping","semantic_family":"definition_mechanism",
               "question_class":"normal","prompt_style":"test","prompt":p}
              for i,p in [("a","Stop"),("b","Continue")]]
        opts=SimpleNamespace(max_gen_tokens=4,min_eval_words=3)
        plain=evaluate_clean_family(Model(),None,rows,torch.device("cpu"),History(),opts,{},name="x")
        trace=evaluate_clean_family(Model(),None,rows,torch.device("cpu"),History(),opts,{},name="x",
                                    trace_generation=True)
        self.assertEqual(trace["outputs"][0]["generation_trace"]["stop_reason"],"natural_eos_or_eot")
        self.assertEqual(trace["outputs"][1]["generation_trace"]["stop_reason"],"generation_budget_exhausted")
        for r in trace["outputs"]:
            r.pop("generation_trace")
        self.assertEqual(plain,trace)


if __name__ == "__main__":
    unittest.main()
