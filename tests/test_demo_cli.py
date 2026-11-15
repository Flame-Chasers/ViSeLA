import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.demo_retrieval import (  # noqa: E402
    DEFAULT_GALLERY_DIR,
    DEFAULT_QUERIES_FILE,
    DeterministicHashTokenizer,
    load_gallery,
    load_queries,
    main as demo_main,
    parse_query_spec,
)


class DemoCLITest(unittest.TestCase):
    def test_query_parsing_and_hash_tokenizer(self):
        self.assertEqual(parse_query_spec("zh:穿紫色上衣的女人"), ("zh", "穿紫色上衣的女人"))
        self.assertEqual(parse_query_spec("A man in a black coat"), ("en", "A man in a black coat"))

        tok = DeterministicHashTokenizer(vocab_size=1024)
        ids_a, mask_a, strs_a = tok.tokenize_with_ids("A 步行者 wearing Blanc shoes", max_length=12)
        ids_b, mask_b, _ = tok.tokenize_with_ids("A 步行者 wearing Blanc shoes", max_length=12)
        self.assertEqual(ids_a, ids_b)
        self.assertEqual(mask_a, mask_b)
        self.assertEqual(len(ids_a), 12)
        self.assertIn("步行", "".join(strs_a))

    def test_bundled_demo_gallery_and_queries_manifest(self):
        self.assertTrue(DEFAULT_GALLERY_DIR.is_dir())
        self.assertTrue(DEFAULT_QUERIES_FILE.is_file())
        gallery_json = DEFAULT_GALLERY_DIR / "gallery.json"
        self.assertTrue(gallery_json.is_file())

        manifest = json.loads(gallery_json.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), 6)
        for item in manifest:
            img_path = DEFAULT_GALLERY_DIR / item["file_path"]
            self.assertTrue(img_path.is_file(), f"Missing bundled gallery photo: {img_path}")
            with Image.open(img_path) as im:
                w, h = im.size
                self.assertGreaterEqual(w, 32)
                self.assertGreaterEqual(h, 64)

        queries = load_queries()
        self.assertEqual([lang for lang, _ in queries], ["en", "zh", "fr", "de", "cs"])

    def test_demo_cli_dry_run_default_and_custom_gallery(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out_json = tmp / "demo_out.json"

            env = dict(os.environ)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "demo_retrieval.py"),
                    "--dry-run",
                    "--top-k",
                    "3",
                    "--output-json",
                    str(out_json),
                ],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("ViSeLA Multilingual Text-Based Person Retrieval Demo", proc.stdout)
            self.assertIn("examples/demo_gallery/cuhk_", proc.stdout)
            self.assertNotIn("synthetic://", proc.stdout)
            self.assertIn("[ZH]", proc.stdout)
            self.assertIn("[CS]", proc.stdout)
            self.assertIn("CPU pipeline smoke test (compact randomly initialized model)", proc.stdout)
            self.assertNotIn("Semantic Probes", proc.stdout)
            self.assertNotIn("Probe Attention", proc.stdout)

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["mode"], "dry_run")
            self.assertEqual(payload["gallery_size"], 6)
            self.assertEqual(len(payload["results"]), 5)
            for res in payload["results"]:
                self.assertEqual(len(res["matches"]), 3)
                self.assertNotIn("semantic_probes", res)
                self.assertNotIn("vi_a_probe_attention", res)
                for match in res["matches"]:
                    self.assertTrue(match["image"].startswith("examples/demo_gallery/cuhk_"))
                    self.assertIsNotNone(match["person_id"])

            # Verify fallback gallery only triggers when bundled directory is absent in dry_run
            fb_tensor, fb_recs = load_gallery(
                image_res=224,
                dry_run=True,
                default_gallery_dir=tmp / "missing_gallery_dir",
            )
            self.assertEqual(tuple(fb_tensor.shape), (6, 3, 224, 224))
            self.assertTrue(fb_recs[0]["image"].startswith("fallback://"))

            # Custom image directory + queries file + --smoke-test alias + --no-rerank
            img_dir = tmp / "imgs"
            img_dir.mkdir()
            for idx, rgb in enumerate([(200, 40, 40), (40, 180, 60), (50, 80, 210)]):
                Image.new("RGB", (96, 192), color=rgb).save(img_dir / f"person_{idx}.png")

            q_file = tmp / "queries.txt"
            q_file.write_text(
                "en:A person in a red jacket\nfr:Une personne en veste verte\n",
                encoding="utf-8",
            )
            custom_json = tmp / "custom_out.json"
            rc = demo_main(
                [
                    "--smoke-test",
                    "--image-dir",
                    str(img_dir),
                    "--queries-file",
                    str(q_file),
                    "--no-rerank",
                    "--top-k",
                    "2",
                    "--output-json",
                    str(custom_json),
                ]
            )
            self.assertEqual(rc, 0)
            custom_payload = json.loads(custom_json.read_text(encoding="utf-8"))
            self.assertFalse(custom_payload["rerank"])
            self.assertEqual(custom_payload["gallery_size"], 3)
            self.assertEqual(len(custom_payload["results"]), 2)
            self.assertIsNone(custom_payload["results"][0]["matches"][0]["itm_score"])

            # Verify --gallery-json loader as well
            gal_json = tmp / "gallery.json"
            gal_json.write_text(
                json.dumps(
                    [
                        {"id": 7, "file_path": "person_0.png"},
                        {"id": 8, "file_path": "person_1.png"},
                    ]
                ),
                encoding="utf-8",
            )
            loaded_queries = load_queries(queries_file=str(q_file))
            self.assertEqual(len(loaded_queries), 2)
            tensor_gal, recs = load_gallery(
                image_res=224,
                gallery_json=str(gal_json),
                image_root=str(img_dir),
            )
            self.assertEqual(tuple(tensor_gal.shape), (2, 3, 224, 224))
            self.assertEqual(recs[0]["person_id"], 7)


if __name__ == "__main__":
    unittest.main()
