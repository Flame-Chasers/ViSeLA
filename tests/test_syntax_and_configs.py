import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from misc.utils import parse_config  # noqa: E402
from utils import update_config as pretrain_update_config  # noqa: E402


class SyntaxAndConfigsTest(unittest.TestCase):
    def test_all_python_sources_compile_cleanly(self):
        py_files = sorted(
            p
            for p in REPO_ROOT.rglob("*.py")
            if ".git" not in p.parts and "__pycache__" not in p.parts
        )
        self.assertGreaterEqual(len(py_files), 25)
        for py_file in py_files:
            source = py_file.read_text(encoding="utf-8")
            compile(source, str(py_file), "exec")

    def test_beit2_vision_json_config_and_citation_metadata(self):
        cfg_path = REPO_ROOT / "config" / "config_beit2_base.json"
        self.assertTrue(cfg_path.is_file())
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(data["patch_size"], 16)
        self.assertEqual(data["vision_width"], 768)

        cff_path = REPO_ROOT / "CITATION.cff"
        self.assertTrue(cff_path.is_file())
        cff = yaml.safe_load(cff_path.read_text(encoding="utf-8"))
        self.assertEqual(cff["license"], "MIT")
        self.assertEqual(cff["doi"], "10.1145/3767308.3836472")
        self.assertEqual(len(cff["authors"]), 7)

    def test_downstream_example_configs(self):
        downstream_files = [
            ("visela_cuhk_pedes.yaml", 4, 77),
            ("visela_icfg_pedes.yaml", 4, 77),
            ("visela_ufinebench.yaml", 8, 168),
            ("visela_rstpreid.yaml", 4, 77),
        ]
        for filename, expected_experts, expected_text_len in downstream_files:
            cfg_path = REPO_ROOT / "config" / "examples" / filename
            self.assertTrue(cfg_path.is_file(), f"Missing example config: {filename}")
            cfg = parse_config(str(cfg_path))
            self.assertEqual(cfg.num_of_experts, expected_experts)
            self.assertEqual(cfg.refiner.num_query, expected_experts)
            self.assertEqual(cfg.experiment.text_length, expected_text_len)
            self.assertEqual(cfg.moe.type, "semantic")
            self.assertEqual(cfg.expert_blocks, [11])
            self.assertTrue(cfg.use_beit_v2)

    def test_pretrain_multipedes_config(self):
        cfg_path = REPO_ROOT / "config" / "examples" / "pretrain_multipedes.yaml"
        self.assertTrue(cfg_path.is_file())
        cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        self.assertEqual(cfg["model_type"], "XVLMPretrain")
        self.assertEqual(cfg["train_dataset_size"], 10000000)
        self.assertEqual(cfg["num_of_experts"], 4)
        self.assertEqual(cfg["refiner"]["num_query"], 4)
        self.assertEqual(cfg["moe"]["type"], "semantic")
        self.assertEqual(cfg["schedular"]["epochs"], 2)

        updated = pretrain_update_config(cfg, "schedular.epochs:3;routing_temp:0.9")
        self.assertEqual(updated["schedular"]["epochs"], 3)
        self.assertAlmostEqual(float(updated["routing_temp"]), 0.9)

    def test_parse_config_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            parse_config(str(REPO_ROOT / "config" / "examples" / "nonexistent.yaml"))

    def test_cli_entrypoints_help(self):
        env = dict(os.environ)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        python_entrypoints = [
            "main.py",
            "Pretrain.py",
            "eval.py",
            "scripts/prepare_dataset.py",
            "tools/offline_code_switch.py",
            "tools/demo_retrieval.py",
        ]
        for rel_path in python_entrypoints:
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / rel_path), "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(
                proc.returncode,
                0,
                msg=f"{rel_path} --help failed (rc={proc.returncode}):\n{proc.stderr}",
            )
            self.assertIn("usage:", proc.stdout.lower())

        shell_scripts = [
            "scripts/generate_multilingual_cs.sh",
            "scripts/generate_ufine_cs.sh",
        ]
        for rel_sh in shell_scripts:
            proc = subprocess.run(
                ["bash", str(REPO_ROOT / rel_sh), "--help"],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{rel_sh} --help failed:\n{proc.stderr}")
            self.assertIn("usage:", proc.stdout.lower())


if __name__ == "__main__":
    unittest.main()
