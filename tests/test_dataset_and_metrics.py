import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from easydict import EasyDict
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dataset.pretrain_dataset import LANG_TO_ID as PRETRAIN_LANG_TO_ID  # noqa: E402
from misc.caption_dataset import pre_caption  # noqa: E402
from misc.eval import metric_eval, save_query_artifact  # noqa: E402
from scripts.prepare_dataset import process_icfg_pedes, process_rstp_reid  # noqa: E402
from tools.offline_code_switch import (  # noqa: E402
    TranslationCache,
    build_target_langs,
    normalize_language_code,
)


class DatasetAndMetricsTest(unittest.TestCase):
    def test_prepare_dataset_converters_and_cli(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            icfg_src = tmp / "ICFG-PEDES.json"
            rstp_src = tmp / "data_captions.json"
            out_root = tmp / "converted"

            icfg_records = [
                {"id": 1, "file_path": "train/0001.jpg", "captions": ["a man in blue"], "split": "train", "extra": 9},
                {"id": 2, "file_path": "test/0002.jpg", "captions": ["a woman in red"], "split": "test", "extra": 4},
                {"id": 3, "file_path": "val/0003.jpg", "captions": ["a person walking"], "split": "val"},
            ]
            rstp_records = [
                {"id": 10, "img_path": "0010_c1.jpg", "captions": ["tall man with bag"], "split": "train"},
                {"id": 11, "img_path": "0011_c2.jpg", "captions": ["woman in coat"], "split": "val"},
                {"id": 12, "img_path": "0012_c3.jpg", "captions": ["boy in green shirt"], "split": "test"},
            ]
            icfg_src.write_text(json.dumps(icfg_records), encoding="utf-8")
            rstp_src.write_text(json.dumps(rstp_records), encoding="utf-8")

            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "prepare_dataset.py"),
                    "--dataset",
                    "both",
                    "--icfg-json",
                    str(icfg_src),
                    "--rstp-json",
                    str(rstp_src),
                    "--output-root",
                    str(out_root),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            icfg_train = json.loads((out_root / "ICFG-PEDES" / "train_reid_en.json").read_text(encoding="utf-8"))
            icfg_test = json.loads((out_root / "ICFG-PEDES" / "test_reid_en.json").read_text(encoding="utf-8"))
            self.assertEqual(len(icfg_train), 1)
            self.assertEqual(len(icfg_test), 2)
            self.assertNotIn("extra", icfg_train[0])

            rstp_train = json.loads((out_root / "RSTPReid" / "train_reid_en.json").read_text(encoding="utf-8"))
            rstp_test = json.loads((out_root / "RSTPReid" / "test_reid_en.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rstp_train), 1)
            self.assertEqual(len(rstp_test), 1)
            self.assertEqual(rstp_train[0]["file_path"], "0010_c1.jpg")
            self.assertEqual(rstp_test[0]["file_path"], "0012_c3.jpg")

            with self.assertRaises(FileNotFoundError):
                process_icfg_pedes(str(tmp / "missing_icfg.json"), str(out_root / "ICFG-PEDES"))
            with self.assertRaises(FileNotFoundError):
                process_rstp_reid(str(tmp / "missing_rstp.json"), str(out_root / "RSTPReid"))

    def test_caption_cleaning_and_multilingual_helpers(self):
        raw = '  A Woman!! Wearing  ("Purple") Shirt;   Black Shoes.\n'
        self.assertEqual(pre_caption(raw, max_words=4), "a woman wearing purple")

        self.assertEqual(PRETRAIN_LANG_TO_ID, {"en": 0, "zh": 1, "de": 2, "fr": 3})
        self.assertEqual(normalize_language_code("ch"), "zh")
        self.assertEqual(normalize_language_code("ZH"), "zh")
        self.assertEqual(build_target_langs("en"), ["de", "fr", "zh"])
        self.assertEqual(build_target_langs("ch"), ["de", "en", "fr"])

    def test_translation_cache_persistence_and_eviction(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_file = Path(tmpdir) / "nested" / "cache.json"
            cache = TranslationCache(str(cache_file), max_size=10)
            for idx in range(12):
                key = cache.make_key(f"word_{idx}", "en", "fr")
                cache.set(key, f"mot_{idx}")
            cache.save_cache()

            self.assertTrue(cache_file.is_file())
            reloaded = TranslationCache(str(cache_file), max_size=10)
            self.assertEqual(reloaded.get(reloaded.make_key("word_11", "en", "fr")), "mot_11")
            self.assertLessEqual(len(reloaded.cache), 11)

    def test_metric_eval_and_query_artifact_export(self):
        scores_t2i = torch.tensor(
            [
                [0.95, 0.20, 0.10],
                [0.10, 0.85, 0.30],
                [0.25, 0.30, 0.90],
            ],
            dtype=torch.float32,
        )
        img2person = torch.tensor([101, 102, 103], dtype=torch.long)
        txt2person = torch.tensor([101, 102, 103], dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = EasyDict({"device": "cpu", "model": {"saved_path": str(tmpdir)}})
            metrics = metric_eval(scores_t2i.numpy(), img2person, txt2person, cfg)
            self.assertAlmostEqual(metrics["r1"], 100.0)
            self.assertAlmostEqual(metrics["r5"], 100.0)
            self.assertAlmostEqual(metrics["r10"], 100.0)
            self.assertAlmostEqual(metrics["mAP"], 100.0)

            csv_path = save_query_artifact(
                scores_t2i.numpy(),
                img2person,
                txt2person,
                cfg,
                method="ViSeLA",
                seed=1,
                language="en",
            )
            self.assertTrue(os.path.isfile(csv_path))
            with open(csv_path, "r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 3)
            self.assertTrue(all(r["hit@1"] == "1" for r in rows))


if __name__ == "__main__":
    unittest.main()
