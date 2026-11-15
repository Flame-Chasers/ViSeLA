from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

from easydict import EasyDict
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import Pretrain  # noqa: E402
from misc.eval import cclm_test, get_refiner_attn  # noqa: E402
from models.model_pretrain import XVLMPretrain  # noqa: E402
from models.model_retrieval import ViSeLA  # noqa: E402
from models.queries import (  # noqa: E402
    Refiner,
    RefinerConfig,
    attention_diversity_loss,
    query_feature_diversity_loss,
)
from models.xbert import (  # noqa: E402
    BertConfig,
    BertForMaskedLM,
    BertIntermediate,
    BertLayer,
    BertOutput,
)
from models.xroberta import RobertaConfig  # noqa: E402
from models.xvlm import expand_moe_experts_if_needed  # noqa: E402
from utils.torch_io import load_torch_checkpoint  # noqa: E402


class _TinyEvalDataset(Dataset):
    def __init__(self, num_images: int = 4, image_res: int = 224):
        self.images = torch.randn(num_images, 3, image_res, image_res)
        self.image = [f"img_{i}.jpg" for i in range(num_images)]
        self.text = [
            "a man in a blue striped shirt",
            "一个穿蓝色条纹上衣的男人",
            "un homme en chemise bleue",
            "ein mann im blauen hemd",
        ][:num_images]
        self.img2person = torch.arange(num_images, dtype=torch.long)
        self.txt2person = torch.arange(len(self.text), dtype=torch.long)

    def __len__(self):
        return self.images.size(0)

    def __getitem__(self, index):
        return self.images[index]


class _TinyBatchEncoding:
    def __init__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        self.input_ids = input_ids
        self.attention_mask = attention_mask

    def to(self, device):
        self.input_ids = self.input_ids.to(device)
        self.attention_mask = self.attention_mask.to(device)
        return self


class _TinyTokenizer:
    def __call__(self, texts, padding="max_length", truncation=True, max_length=32, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        bsz = len(texts)
        ids = torch.ones((bsz, max_length), dtype=torch.long)
        atts = torch.zeros((bsz, max_length), dtype=torch.long)
        for i, txt in enumerate(texts):
            tok_len = min(max_length, max(3, len(txt.split()) + 2))
            ids[i, 0] = 0
            for j in range(1, tok_len - 1):
                ids[i, j] = 4 + ((i * 7 + j * 13) % 200)
            ids[i, tok_len - 1] = 2
            atts[i, :tok_len] = 1
        return _TinyBatchEncoding(input_ids=ids, attention_mask=atts)

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return [f"tok_{int(tok_id)}" for tok_id in ids]


def _compact_visela_config() -> EasyDict:
    return EasyDict(
        {
            "device": "cpu",
            "experiment": {"input_resolution": [224, 224], "text_length": 24},
            "data": {"test_batch_size": 2},
            "refiner": {
                "enable": True,
                "enable_sdm": False,
                "num_query": 4,
                "num_hidden_layers": 1,
                "hidden_size": 768,
                "sim_type": "lsp_max",
                "lambda_feat_div": 0.05,
                "lambda_attn_div": 0.05,
                "diversity_mode": "soft",
                "feat_threshold": 0.6,
                "attn_threshold": 0.01,
            },
            "model": {"resume": "", "embed_dim": 256, "temp": 0.07, "k_test": 256},
            "itm": {"weight": 4.0, "use_mask": False},
            "mim": {"weight": 0.0, "use_mim": False, "mask_ratio": 0.5},
            "mlm": {"is_mlm": True, "mask_prob": 0.4, "max_masks": 6},
            "sdm": {"use_sdm": False},
            "id": {"use_id": False},
            "expert_blocks": [1],
            "num_of_experts": 4,
            "routing_temp": 1.0,
            "moe_threshold": 0.7,
            "moe_use_soft": True,
            "moe": {
                "type": "semantic",
                "top_k": 2,
                "lang_expert_map": {"en": 0, "zh": 1, "de": 2, "fr": 3},
            },
            "vision_config": str(REPO_ROOT / "config" / "config_beit2_base.json"),
            "use_clip_vit": False,
            "use_beit_v2": True,
            "vision_num_hidden_layers": 2,
            "image_res": 224,
            "patch_size": 16,
            "text_encoder": "cpu-unit-test",
            "text_num_hidden_layers": 4,
            "text_fusion_start_at": 2,
        }
    )


def _compact_roberta_config() -> RobertaConfig:
    return RobertaConfig(
        vocab_size=512,
        hidden_size=768,
        num_hidden_layers=4,
        num_attention_heads=12,
        intermediate_size=1024,
        max_position_embeddings=64,
        type_vocab_size=1,
        pad_token_id=1,
    )


class ModelAndMoECPUTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_refiner_similarity_modes_and_diversity_losses(self):
        img_emb = torch.randn(3, 10, 64)
        txt_emb = torch.randn(3, 8, 64)
        txt_atts = torch.tensor(
            [
                [1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1],
            ],
            dtype=torch.long,
        )
        idx = torch.tensor([1, 2, 3], dtype=torch.long)

        for sim_type in ("avg", "max", "min", "lsp_max", "lsp_min"):
            cfg = RefinerConfig(num_query=4, hidden_size=64, sim_type=sim_type, diversity_mode="soft")
            refiner = Refiner(cfg)
            loss, aux = refiner(img_emb, txt_emb, txt_atts, idx, temp=0.07, return_aux=True)
            self.assertTrue(torch.isfinite(loss).item(), f"Non-finite loss for sim_type={sim_type}")
            self.assertEqual(tuple(aux["image_attrs"].shape), (3, 4, 64))
            self.assertEqual(tuple(aux["text_attn"].shape), (3, 4, 8))

            unmasked_attn = refiner.get_attn(txt_emb)
            self.assertEqual(tuple(unmasked_attn.shape), (3, 4, 8))

            # Masked padding positions should receive zero attention probability
            self.assertTrue(torch.allclose(aux["text_attn"][0, :, 6:], torch.zeros(4, 2), atol=1e-6))
            row_sums = aux["text_attn"].sum(dim=-1)
            self.assertTrue(torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5))

            feat_div_soft = query_feature_diversity_loss(aux["text_attrs"], mode="soft", threshold=0.1)
            feat_div_hard = query_feature_diversity_loss(aux["text_attrs"], mode="hard")
            attn_div_soft = attention_diversity_loss(
                aux["text_attn"], attention_mask=txt_atts, mode="soft", threshold=0.01
            )
            attn_div_hard = attention_diversity_loss(aux["text_attn"], attention_mask=txt_atts, mode="hard")
            for div_val in (feat_div_soft, feat_div_hard, attn_div_soft, attn_div_hard):
                self.assertTrue(torch.isfinite(div_val).item())

    def test_moe_routing_variants_and_mlm_lang_forwarding(self):
        base_cfg = SimpleNamespace(
            hidden_size=32,
            intermediate_size=64,
            hidden_act="gelu",
            hidden_dropout_prob=0.0,
            layer_norm_eps=1e-12,
        )

        # 1. Semantic MoE (soft and hard routing)
        for use_soft in (True, False):
            layer = BertLayer.__new__(BertLayer)
            nn.Module.__init__(layer)
            layer.num_experts = 4
            layer.routing_temp = 1.0
            layer.moe_type = "semantic"
            layer.intermediate = nn.ModuleList([BertIntermediate(base_cfg) for _ in range(4)])
            layer.output = nn.ModuleList([BertOutput(base_cfg, drop_path_rate=0.0) for _ in range(4)])

            hidden = torch.randn(3, 6, 32)
            raw_attn = torch.rand(3, 4, 6)
            attn = raw_attn / raw_attn.sum(dim=-1, keepdim=True)
            out = layer.semantic_moe_forward(hidden, attn, threshold=0.7, use_soft=use_soft)
            self.assertEqual(tuple(out.shape), (3, 6, 32))
            self.assertTrue(torch.isfinite(out).all().item())

        # 2. Standard top-k linear MoE
        std_layer = BertLayer.__new__(BertLayer)
        nn.Module.__init__(std_layer)
        std_layer.num_experts = 4
        std_layer.moe_type = "standard"
        std_layer.moe_top_k = 2
        std_layer.gate = nn.Linear(32, 4)
        std_layer.intermediate = nn.ModuleList([BertIntermediate(base_cfg) for _ in range(4)])
        std_layer.output = nn.ModuleList([BertOutput(base_cfg, drop_path_rate=0.0) for _ in range(4)])
        std_out = std_layer.standard_moe_forward(torch.randn(3, 6, 32))
        self.assertEqual(tuple(std_out.shape), (3, 6, 32))

        # 3. Language-ID MoE + BertForMaskedLM lang_ids propagation
        lang_layer = BertLayer.__new__(BertLayer)
        nn.Module.__init__(lang_layer)
        lang_layer.num_experts = 4
        lang_layer.moe_type = "language"
        lang_layer.intermediate = nn.ModuleList([BertIntermediate(base_cfg) for _ in range(4)])
        lang_layer.output = nn.ModuleList([BertOutput(base_cfg, drop_path_rate=0.0) for _ in range(4)])
        lang_hidden = torch.randn(4, 5, 32)
        lang_ids = torch.tensor([0, 1, 2, 3], dtype=torch.long)
        lang_out = lang_layer.language_moe_forward(lang_hidden, lang_ids)
        self.assertEqual(tuple(lang_out.shape), (4, 5, 32))

        mlm_cfg = BertConfig(
            vocab_size=128,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=4,
            intermediate_size=64,
            max_position_embeddings=32,
        )
        mlm_cfg.fusion_layer = 1
        mlm_cfg.encoder_width = 32
        mlm_cfg.text_drop_path_rate = 0.0
        mlm_cfg.cross_drop_path_rate = 0.0
        mlm_cfg.expert_blocks = [0]
        mlm_cfg.num_of_experts = 4
        mlm_cfg.routing_temp = 1.0
        mlm_cfg.moe_threshold = 0.7
        mlm_cfg.moe_use_soft = True
        mlm_cfg.moe_type = "language"
        mlm_cfg.moe_top_k = 2

        mlm_model = BertForMaskedLM(config=mlm_cfg)
        input_ids = torch.randint(4, 120, (4, 6))
        attn_mask = torch.ones((4, 6), dtype=torch.long)
        enc_hidden = torch.randn(4, 5, 32)
        enc_atts = torch.ones((4, 5), dtype=torch.long)
        masked_pos = torch.tensor([[1, 2], [2, 3], [1, 4], [2, 5]], dtype=torch.long)
        masked_ids = torch.randint(4, 120, (4, 2))
        mlm_out = mlm_model(
            input_ids,
            attention_mask=attn_mask,
            encoder_hidden_states=enc_hidden,
            encoder_attention_mask=enc_atts,
            return_dict=True,
            labels=masked_ids,
            masked_pos=masked_pos,
            lang_ids=lang_ids,
        )
        self.assertTrue(torch.isfinite(mlm_out.loss).item())

    def test_expand_moe_experts_helper_handles_all_checkpoint_layouts(self):
        single_ffn = {
            "text_encoder.bert.encoder.layer.11.intermediate.dense.weight": torch.ones(4, 4),
            "text_encoder.bert.encoder.layer.11.output.LayerNorm.weight": torch.ones(4),
            "vision_proj.weight": torch.ones(2, 4),
        }
        expanded = expand_moe_experts_if_needed(single_ffn, expert_blocks=[11], num_of_experts=4, has_bert_prefix=True)
        for j in range(4):
            self.assertIn(f"text_encoder.bert.encoder.layer.11.intermediate.{j}.dense.weight", expanded)
            self.assertIn(f"text_encoder.bert.encoder.layer.11.output.{j}.LayerNorm.weight", expanded)
        self.assertIn("vision_proj.weight", expanded)

        # Already-expanded 4-expert state_dict (as in visela_pretrain_ham_luperson_refiner_ep1.th)
        already_expanded = dict(expanded)
        re_expanded = expand_moe_experts_if_needed(
            already_expanded, expert_blocks=[11], num_of_experts=4, has_bert_prefix=True
        )
        self.assertEqual(set(re_expanded.keys()), set(already_expanded.keys()))
        self.assertFalse(any(".0.0." in k for k in re_expanded.keys()))

        # No-MoE ablation (expert_blocks=[]) preserves full state_dict
        preserved = expand_moe_experts_if_needed(single_ffn, expert_blocks=[], num_of_experts=0, has_bert_prefix=True)
        self.assertEqual(set(preserved.keys()), set(single_ffn.keys()))

    def test_compact_visela_forward_checkpoint_loading_and_eval(self):
        cfg = _compact_visela_config()
        text_cfg = _compact_roberta_config()
        model = ViSeLA(config=cfg, config_text=text_cfg)
        model.train()

        images = torch.randn(3, 3, 224, 224)
        text_ids = torch.randint(4, 400, (3, 12))
        text_atts = torch.ones((3, 12), dtype=torch.long)
        text_ids_masked = text_ids.clone()
        masked_pos = torch.tensor([[1, 2], [2, 3], [3, 4]], dtype=torch.long)
        masked_ids = torch.randint(4, 400, (3, 2))
        idx = torch.tensor([10, 20, 30], dtype=torch.long)
        lang_ids = torch.tensor([0, 1, 3], dtype=torch.long)

        losses = model(
            images,
            text_ids,
            text_atts,
            text_ids_masked=text_ids_masked,
            masked_pos=masked_pos,
            masked_ids=masked_ids,
            idx=idx,
            lang_ids=lang_ids,
        )
        for key in ("loss_itc", "loss_itm", "loss_mlm", "loss_aux"):
            self.assertIn(key, losses)
            self.assertTrue(torch.isfinite(losses[key]).item(), f"Non-finite {key}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            ft_ckpt = tmp / "finetune_router.pth"
            pt_ckpt = tmp / "pretrain_refiner.th"
            torch.save({"state_dict": model.state_dict(), "config": cfg}, ft_ckpt)
            torch.save({"model": model.state_dict(), "config": cfg}, pt_ckpt)

            loaded_raw = load_torch_checkpoint(str(ft_ckpt), map_location="cpu")
            self.assertIsInstance(loaded_raw["config"], EasyDict)

            cfg.model.resume = str(ft_ckpt)
            model.load_finetune(cfg, is_eval=True)
            cfg.model.resume = str(pt_ckpt)
            model.load_finetune(cfg, is_eval=True)

        model.eval()
        with torch.no_grad():
            english, _ = model.get_text_embeds(text_ids, text_atts, lang_ids=torch.zeros(3, dtype=torch.long))
            french, _ = model.get_text_embeds(text_ids, text_atts, lang_ids=torch.full((3,), 3, dtype=torch.long))
        torch.testing.assert_close(english, french, rtol=0, atol=0)

        # Non-distributed cclm_test when gallery size (4) < config.model.k_test (256)
        dataset = _TinyEvalDataset(num_images=4, image_res=224)
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        tiny_tok = _TinyTokenizer()
        scores = cclm_test(model, loader, tiny_tok, cfg)
        self.assertEqual(scores.shape, (4, 4))

        tokens, txt_attn, pid = get_refiner_attn(model, loader, tiny_tok, cfg, text_index=0)
        self.assertEqual(len(tokens), cfg.experiment.text_length)
        self.assertEqual(txt_attn.shape, (4, cfg.experiment.text_length))
        self.assertEqual(pid, 0)

    def test_compact_pretrain_model_and_batch_unpacking(self):
        cfg = dict(_compact_visela_config())
        cfg["loss_refine_weight"] = 1.0
        text_cfg = _compact_roberta_config()
        model = XVLMPretrain(
            config=cfg,
            load_vision_params=False,
            load_text_params=False,
            pretraining=False,
            config_text=text_cfg,
        )

        images = torch.randn(2, 3, 224, 224)
        text_ids = torch.randint(4, 300, (2, 10))
        text_atts = torch.ones((2, 10), dtype=torch.long)
        text_ids_masked = text_ids.clone()
        masked_pos = torch.tensor([[1, 2], [2, 3]], dtype=torch.long)
        masked_ids = torch.randint(4, 300, (2, 2))
        idx = torch.tensor([0, 1], dtype=torch.long)
        lang_ids = torch.tensor([1, 2], dtype=torch.long)

        class _NoOpContext:
            def __enter__(self):
                return None

            def __exit__(self, exc_type, exc_val, exc_tb):
                return False

        accel = SimpleNamespace(autocast_context=lambda: _NoOpContext())

        # 8-item batch (with lang_ids, as emitted by ImageTextJsonDataset.collate_fn)
        batch_8 = (images, text_ids, text_atts, text_ids_masked, masked_pos, masked_ids, idx, lang_ids)
        loss_8 = Pretrain.run_image_iter(
            model, batch_8, None, accel, None, torch.device("cpu"), cfg, ret_match_loss=True, return_loss_only=True
        )
        self.assertIn("loss_refine", loss_8)
        self.assertTrue(torch.isfinite(loss_8["loss_itc"]).item())

        # 7-item legacy batch (without lang_ids)
        batch_7 = (images, text_ids, text_atts, text_ids_masked, masked_pos, masked_ids, idx)
        loss_7 = Pretrain.run_image_iter(
            model, batch_7, None, accel, None, torch.device("cpu"), cfg, ret_match_loss=False, return_loss_only=True
        )
        self.assertEqual(float(loss_7["loss_itm"].item()), 0.0)


if __name__ == "__main__":
    unittest.main()
