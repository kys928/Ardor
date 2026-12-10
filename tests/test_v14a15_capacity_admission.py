"""Catalog admission contract; synthetic read-only data, no allocation."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from runpod_v14a15_capacity_admission import candidates, APPROVED

def gpu(gid, stock="HIGH", price=.72, dc="EU-RO-1", memory=80, secure=True):
    return {"id":gid,"memory":memory,"secure":secure,"price":{"secure":price},
            "availability":"HIGH","dataCenters":[{"id":dc,"availability":stock}]}

class AdmissionTests(unittest.TestCase):
    def test_only_local_approved_stock_and_price(self):
        rows=[gpu(APPROVED[0],stock="NONE"),gpu(APPROVED[1],dc="OTHER"),
              gpu(APPROVED[2],price=1.21),gpu(APPROVED[3],stock="LOW"),
              gpu(APPROVED[4],stock="HIGH"),gpu("unapproved")]
        ids,audit=candidates({"gpus":rows},set(APPROVED),"EU-RO-1",1.2)
        self.assertEqual(ids,[APPROVED[4],APPROVED[3]])
        self.assertEqual(len(audit),5)
    def test_fail_closed_missing_price_memory_or_permission(self):
        rows=[gpu(APPROVED[0],price=None),gpu(APPROVED[1],memory=16),
              gpu(APPROVED[2],secure=False),gpu(APPROVED[3],price=float("nan")),
              gpu(APPROVED[4])]
        ids,_=candidates({"gpus":rows},set(APPROVED[:-1]),"EU-RO-1",1.2)
        self.assertEqual(ids,[])
    def test_unknown_catalog_rejected(self):
        with self.assertRaises(RuntimeError):
            candidates({},set(APPROVED),"EU-RO-1",1.2)
