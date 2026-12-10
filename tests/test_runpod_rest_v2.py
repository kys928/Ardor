"""REST v2 migration tests. No network, no credentials, no GPU allocation."""
import copy
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import runpod_control as c
from urllib.error import URLError

PAYLOAD = {
    "name": "ardor-repair", "computeType": "GPU", "cloudType": "SECURE",
    "gpuTypeIds": ["gpu-a", "gpu-b"], "gpuTypePriority": "availability",
    "gpuCount": 1, "dataCenterIds": ["EU-RO-1"], "dataCenterPriority": "availability",
    "networkVolumeId": "volume123", "volumeMountPath": "/workspace",
    "containerDiskInGb": 50, "dockerEntrypoint": ["/bin/bash", "-lc"],
    "dockerStartCmd": ["cd /opt/Ardor && python -c \"print('hello world')\""],
    "ports": [], "env": {"ARDOR_JOB_B64": "dummy"},
    "interruptible": False, "imageName": "ghcr.io/example/image:sha-test",
}
class V2MigrationTests(unittest.TestCase):
    def test_exact_wire_format_and_argv(self):
        body = c.v2_pod_body(PAYLOAD, "gpu-a")
        self.assertEqual(body, {
            "name": "ardor-repair", "gpu": {"id": "gpu-a", "count": 1},
            "cloud": "SECURE", "disk": 50, "dataCenterIds": ["EU-RO-1"],
            "mounts": {"network": [{"volumeId":"volume123", "path":"/workspace"}]},
            "entrypoint": PAYLOAD["dockerEntrypoint"], "cmd": PAYLOAD["dockerStartCmd"],
            "ports": [], "env": PAYLOAD["env"], "image": PAYLOAD["imageName"],
        })
        self.assertEqual(c.RUNPOD_REST, "https://api.runpod.io/v2")
    def test_fail_closed_on_lost_constraints(self):
        for key,value in (("interruptible",True), ("volumeMountPath","/other"),
                          ("gpuCount",2), ("unexpected",True)):
            with self.subTest(key=key):
                p=copy.deepcopy(PAYLOAD); p[key]=value
                with self.assertRaises(ValueError): c.v2_pod_body(p,"gpu-a")
        with self.assertRaises(ValueError): c.v2_pod_body(PAYLOAD,"unapproved")
    def test_pagination_and_pinned_volume(self):
        with patch.object(c,"runpod_request",side_effect=[
            {"id":"volume123","dataCenter":"EU-RO-1"},
            {"pods":[{"id":"a"}],"pagination":{"hasNextPage":True,"nextCursor":"next"}},
            {"pods":[{"id":"b"}],"pagination":{"hasNextPage":False}}
        ]) as req:
            self.assertEqual(c.verify_volume_and_list_pods(PAYLOAD),[{"id":"a"},{"id":"b"}])
            self.assertIn("cursor=next",req.call_args.args[1])
        with patch.object(c,"runpod_request",return_value={"id":"volume123","dataCenter":"wrong"}):
            with self.assertRaises(RuntimeError): c.verify_volume_and_list_pods(PAYLOAD)
    def test_explicit_capacity_fallback_only(self):
        no_stock=c.RunPodAPIError("POST","/pods",400,"There are no longer any instances available")
        with patch.object(c,"verify_volume_and_list_pods",return_value=[]), \
             patch.object(c,"runpod_request",side_effect=[no_stock,{"id":"pod-b"}]) as req:
            self.assertEqual(c.create_v2_pod(PAYLOAD),{"id":"pod-b"})
            self.assertEqual([x.args[2]["gpu"]["id"] for x in req.call_args_list],["gpu-a","gpu-b"])
    def test_unknown_create_outcome_never_retried(self):
        for err in (URLError("timeout"), c.RunPodAPIError("POST","/pods",422,"invalid body"),
                    c.RunPodAPIError("POST","/pods",500,"unknown")):
            with patch.object(c,"verify_volume_and_list_pods",return_value=[]), \
                 patch.object(c,"runpod_request",side_effect=err) as req:
                with self.assertRaises(type(err)): c.create_v2_pod(PAYLOAD)
                self.assertEqual(req.call_count,1)
    def test_duplicate_prevents_post(self):
        with patch.object(c,"verify_volume_and_list_pods",return_value=[{"name":"ardor-repair","status":"RUNNING"}]), \
             patch.object(c,"runpod_request") as req:
            with self.assertRaises(RuntimeError): c.create_v2_pod(PAYLOAD)
            req.assert_not_called()
    def test_v2_price_and_teardown(self):
        self.assertEqual(c.pod_cost({"cost":0.72}),0.72)
        for v in (None,0,-1,float("nan"),float("inf"),True,"bogus"):
            self.assertIsNone(c.pod_cost({"cost":v}))
        with patch.object(c,"runpod_request",side_effect=[None,{"status":"TERMINATED"}]) as req:
            self.assertEqual(c.delete_pod("pod-b"),"termination_verified")
            self.assertEqual([x.args[:2] for x in req.call_args_list],[("DELETE","/pods/pod-b"),("GET","/pods/pod-b")])

if __name__=="__main__":
    unittest.main()
