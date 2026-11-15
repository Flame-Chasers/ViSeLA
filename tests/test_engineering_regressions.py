import contextlib
import csv
import importlib.util
import io
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader
from easydict import EasyDict

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import main as training
from misc.caption_dataset import ps_train_dataset
from misc.data import build_eval_transform, build_pedes_data
from misc.eval import cclm_test, get_refiner_attn, metric_eval, save_query_artifact
from misc.utils import init_distributed_mode
from models.beit2 import interpolate_pos_embed
from models.xbert import BertLayer
from tools.demo_retrieval import load_checkpoint_model_and_config, load_gallery, load_inference_state_dict, load_queries
from tools.offline_code_switch import CodeSwitchAugmentor, augment_records
from utils.checkpointer import Checkpointer


class AddExpert(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, intermediate, residual):
        return residual + self.value


def language_layer():
    layer = BertLayer.__new__(BertLayer)
    nn.Module.__init__(layer)
    layer.num_experts = 4
    layer.intermediate = nn.ModuleList([nn.Identity() for _ in range(4)])
    layer.output = nn.ModuleList([AddExpert(i) for i in range(4)])
    return layer


class EngineeringRegressionTest(unittest.TestCase):
    def test_hand_calculated_ap_and_no_gallery_positive(self):
        # Positives at ranks 2 and 4: AP = (1/2 + 2/4)/2 = 1/2.
        scores = [[4., 3., 2., 1.], [4., 3., 2., 1.]]
        images = torch.tensor([0, 1, 2, 1])
        texts = torch.tensor([1, 99])
        with tempfile.TemporaryDirectory() as directory:
            cfg = EasyDict(device='cpu', model={'saved_path': directory})
            result = metric_eval(scores, images, texts, cfg)
            self.assertEqual(result['r1'], 0.)
            self.assertEqual(result['r5'], 50.)
            self.assertEqual(result['mAP'], 25.)
            first = save_query_artifact(scores, images, texts, cfg, 'ViSeLA', 1, 'en', identifier='epoch 1')
            second = save_query_artifact(scores, images, texts, cfg, 'ViSeLA', 1, 'en', identifier='epoch 2')
            self.assertNotEqual(first, second)
            with open(first, newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(row['AP']) for row in rows], [.5, 0.])

    def test_demo_rejects_empty_corrupt_and_partial_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'checkpoint.pth'
            for state in ({}, {'model': {}}, {'state_dict': {'bad': 'not a tensor'}}):
                torch.save(state, file)
                with patch('tools.demo_retrieval.ViSeLA') as constructor:
                    with self.assertRaisesRegex(ValueError, 'nonempty tensor'):
                        load_checkpoint_model_and_config(str(file))
                    constructor.assert_not_called()
            torch.save({'model': {'unrelated.weight': torch.ones(2)}}, file)
            with patch('tools.demo_retrieval.ViSeLA') as constructor:
                with self.assertRaisesRegex(ValueError, 'missing core modules'):
                    load_checkpoint_model_and_config(str(file))
                constructor.assert_not_called()
            file.write_bytes(b'broken checkpoint')
            with self.assertRaisesRegex(ValueError, 'Invalid ViSeLA checkpoint'):
                load_checkpoint_model_and_config(str(file))
        model = nn.Module()
        for name in ('vision_encoder', 'text_encoder', 'vision_proj', 'text_proj', 'itm_head'):
            setattr(model, name, nn.Linear(2, 2))
        state = model.state_dict()
        with self.assertRaisesRegex(ValueError, 'vision_encoder: 0/2'):
            load_inference_state_dict(model, {})
        with self.assertRaisesRegex(ValueError, 'Missing parameters'):
            load_inference_state_dict(model, {'vision_encoder.weight': state['vision_encoder.weight']})
        damaged = {**state, 'itm_head.weight': torch.zeros(3, 2)}
        with self.assertRaisesRegex(ValueError, 'shape mismatches'):
            load_inference_state_dict(model, damaged)
        with self.assertRaisesRegex(ValueError, 'unexpected parameters'):
            load_inference_state_dict(model, {**state, 'mystery.weight': torch.ones(1)})
        load_inference_state_dict(model, {**state, 'classifier.weight': torch.ones(7, 2)})

    def test_demo_input_validation_and_shared_imagenet_transform(self):
        from tools.demo_retrieval import main as demo_main, build_eval_transform as demo_transform
        self.assertIs(demo_transform, build_eval_transform)
        image = Image.new('RGB', (10, 20), (255, 0, 0))
        actual = demo_transform((12, 16))(image)
        expected = torch.tensor([(1-.485)/.229, -.456/.224, -.406/.225])
        torch.testing.assert_close(actual[:, 0, 0], expected)
        for argument in ('--batch-size', '--top-k', '--max-gallery'):
            with patch('tools.demo_retrieval.build_dry_run_model_and_config') as constructor:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    demo_main(['--dry-run', argument, '0'])
                constructor.assert_not_called()
        with tempfile.TemporaryDirectory() as directory:
            empty = Path(directory) / 'empty.json'
            empty.write_text('[]')
            with self.assertRaisesRegex(ValueError, 'Queries'):
                load_queries(queries_file=str(empty))
            with self.assertRaisesRegex(ValueError, 'Queries'):
                load_queries(cli_queries=['en: '])
            with patch('tools.demo_retrieval.build_dry_run_model_and_config') as constructor:
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    demo_main(['--dry-run', '--gallery-json', str(empty)])
                constructor.assert_not_called()
            with self.assertRaisesRegex(ValueError, 'Gallery'):
                load_gallery(224, gallery_json=str(empty))

    def test_evaluation_routes_languages_to_distinct_experts(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.layer = language_layer()
                self.itm_head = nn.Linear(2, 2, bias=False)
                self.itm_head.weight.data.copy_(torch.tensor([[0., 0.], [1., 0.]]))
                self.refiner = SimpleNamespace(get_attn=lambda features: features[:, :1, :])
                self.ids = []

            def get_text_embeds(self, ids, atts, lang_ids=None):
                self.ids.append(lang_ids.clone())
                return self.layer.language_moe_forward(torch.ones(*ids.shape, 2), lang_ids), None

            def get_vision_embeds(self, image):
                return torch.ones(image.shape[0], 2, 2), None, None

            def get_features(self, text_embeds=None, image_embeds=None):
                return (text_embeds if text_embeds is not None else image_embeds).mean(1)

            def get_cross_embeds(self, image_embeds, image_atts, text_embeds, text_atts):
                return text_embeds

        class Tokens:
            input_ids = torch.ones(1, 3, dtype=torch.long)
            attention_mask = torch.ones(1, 3, dtype=torch.long)

            def to(self, device):
                return self

        class Tokenizer:
            def __call__(self, *args, **kwargs):
                return Tokens()

            def convert_ids_to_tokens(self, ids):
                return ['a', 'b', 'c']

        class Dataset:
            text = ['same query']
            image = ['a.jpg']
            txt2person = torch.tensor([1])
            language = 'en'

            def __len__(self):
                return 1

            def __getitem__(self, index):
                return torch.ones(3, 2, 2)

        dataset = Dataset()
        loader = DataLoader(dataset, batch_size=1)
        cfg = EasyDict(device='cpu', data={'test_batch_size': 1},
                       experiment={'text_length': 3}, model={'k_test': 1})
        model = Model()
        english = cclm_test(model, loader, Tokenizer(), cfg)
        dataset.language = 'fr'
        french = cclm_test(model, loader, Tokenizer(), cfg)
        self.assertEqual(english.item(), 1.)
        self.assertEqual(french.item(), 4.)
        get_refiner_attn(model, loader, Tokenizer(), cfg)
        self.assertEqual([ids.item() for ids in model.ids], [0, 3, 3])
        with self.assertRaisesRegex(ValueError, 'requires lang_ids'):
            language_layer().language_moe_forward(torch.ones(1, 3, 2), None)
        with self.assertRaisesRegex(ValueError, 'expert indices'):
            language_layer().language_moe_forward(torch.ones(1, 3, 2), torch.tensor([9]))

    def test_single_device_batch_transfer_and_training_loop(self):
        batch = tuple(torch.ones(1, 2) for _ in range(8))
        moved = training.move_batch_to_device(batch + (None,), 'meta')
        self.assertTrue(all(value.device.type == 'meta' for value in moved[:-1]))
        self.assertIsNone(moved[-1])

        class Model(nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(()))
                self.refiner = None
                self.called = False

            def forward(self, image, ids, atts, **kwargs):
                torch.testing.assert_close(image, torch.full_like(image, 2))
                self.called = True
                return {'loss_itc': self.weight.square()}

        model = Model()
        loader = [batch]
        loader_dataset = SimpleNamespace(person2text={1: []})

        class Loader(list):
            dataset = loader_dataset
            batch_size = 1

        cfg = EasyDict(device='cpu', refiner={}, mlm={'is_mlm': True},
                       schedule={'epoch': 1}, text_encoder='unused', log={'print_period': 10},
                       misc={'seed': 0})
        optimizer = torch.optim.SGD([{'params': model.parameters(), 'ratio': 1.}], lr=.1)
        with patch.object(training, 'build_pedes_data', return_value={'train_loader': Loader(loader)}), \
             patch('models.model_retrieval.ViSeLA', return_value=model), \
             patch.object(training, 'sync_loaded_model_from_rank0'), \
             patch.object(training, 'build_tokenizer'), \
             patch.object(training, 'cosine_scheduler', return_value=[.1]), \
             patch.object(training, 'build_optimizer', return_value=optimizer), \
             patch.object(training, 'evaluate_model'), patch.object(training, 'save_checkpoint'), \
             patch.object(training, 'is_using_distributed', return_value=False), \
             patch.object(training.torch.cuda, 'is_available', return_value=False), \
             patch.object(training, 'move_batch_to_device', side_effect=lambda batch, device: tuple(x+1 for x in batch)) as transfer:
            training.run(cfg)
        transfer.assert_called_once_with(batch, 'cpu')
        self.assertTrue(model.called)

    def test_eval_only_uses_test_annotations_without_training_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'test_reid_fr.json').write_text(json.dumps([
                {'id': 1, 'file_path': 'person.jpg', 'captions': ['une personne']}]))
            cfg = EasyDict(anno_dir=directory, image_dir=directory, id={'use_id': False},
                           experiment={'input_resolution': [8, 8], 'text_length': 8},
                           data={'languages': ['fr']}, device='cpu', text_encoder='unused')
            data = build_pedes_data(cfg, include_train=False)
            self.assertIsNone(data['train_loader'])
            self.assertEqual(data['test_loaders']['fr'].dataset.language, 'fr')
            model = nn.Linear(1, 1)
            with patch('models.model_retrieval.ViSeLA', return_value=model) as constructor, \
                 patch.object(training, 'sync_loaded_model_from_rank0'), \
                 patch.object(training, 'build_tokenizer'), patch.object(training, 'evaluate_model') as evaluate:
                training.run_eval_only(cfg)
            self.assertEqual(constructor.call_args.kwargs['num_classes'], 0)
            evaluate.assert_called_once()

    def test_distributed_cuda_device_uses_local_rank(self):
        cfg = EasyDict(device='cuda', distributed={'backend': 'nccl', 'url': 'env://'})
        with patch.dict(os.environ, {'RANK': '5', 'WORLD_SIZE': '8', 'LOCAL_RANK': '1'}), \
             patch('misc.utils.is_using_distributed', return_value=True), \
             patch('torch.distributed.init_process_group'), patch('misc.utils.get_rank', return_value=5), \
             patch('misc.utils.used_for_printing'), patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.set_device') as set_device:
            init_distributed_mode(cfg)
        set_device.assert_called_once_with('cuda:1')

    def test_resume_restores_same_model_optimizer_and_scheduler(self):
        with tempfile.TemporaryDirectory() as directory:
            model = nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
            model(torch.ones(1, 2)).sum().backward()
            optimizer.step()
            scheduler.step()
            expected = {key: value.clone() for key, value in model.state_dict().items()}
            checkpointer = Checkpointer(directory)
            checkpointer.save_checkpoint(2, {'model': model.state_dict()},
                                         {'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict()})
            for parameter in model.parameters():
                parameter.data.zero_()
            restored_optimizer = torch.optim.AdamW(model.parameters(), lr=.5)
            restored_scheduler = torch.optim.lr_scheduler.StepLR(restored_optimizer, step_size=1)
            self.assertEqual(checkpointer.restore_checkpoint(model, restored_optimizer, restored_scheduler), 3)
            for key, value in expected.items():
                torch.testing.assert_close(model.state_dict()[key], value)
            self.assertEqual(restored_scheduler.state_dict(), scheduler.state_dict())
            self.assertEqual(restored_optimizer.param_groups[0]['lr'], optimizer.param_groups[0]['lr'])
            self.assertTrue(restored_optimizer.state)
            # Legacy training states store optimizer fields at the top level.
            torch.save({**optimizer.state_dict(), 'epoch': 2}, Path(directory, 'training_state_latest.th'))
            self.assertEqual(checkpointer.restore_checkpoint(model, restored_optimizer), 3)
            torch.save({'optimizer': optimizer.state_dict()}, Path(directory, 'training_state_latest.th'))
            with self.assertRaisesRegex(ValueError, 'requires epoch'):
                checkpointer.restore_checkpoint(model, restored_optimizer)
            torch.save({'optimizer': optimizer.state_dict(), 'epoch': 2}, Path(directory, 'training_state_latest.th'))
            Path(directory, 'model_state_epoch_2.th').unlink()
            with self.assertRaisesRegex(FileNotFoundError, 'model checkpoint'):
                checkpointer.restore_checkpoint(model, restored_optimizer)
            torch.save({'epoch': 2}, Path(directory, 'training_state_latest.th'))
            with self.assertRaisesRegex(ValueError, 'optimizer'):
                checkpointer.restore_checkpoint(model, restored_optimizer)

    def test_code_switch_resume_preserves_captions_and_multiple_images(self):
        data = [{'id': 7, 'file_path': './first.jpg', 'captions': ['first one', 'first two']},
                {'id': 7, 'file_path': 'second.jpg', 'captions': ['second one']}]

        class Augmentor:
            def __init__(self, interrupt=False):
                self.interrupt = interrupt
                self.calls = []

            def augment(self, caption, languages):
                if self.interrupt and len(self.calls) == 1:
                    raise KeyboardInterrupt()
                self.calls.append(caption)
                return caption + ' switched'

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'output.json'
            progress = Path(str(output) + '.progress.jsonl')
            progress.write_text('{"id": "7"}\n')
            first = Augmentor(interrupt=True)
            with self.assertRaises(KeyboardInterrupt):
                augment_records(data, output, first, ['fr'], 1)
            self.assertIn('first one switched', progress.read_text())
            # An interrupted final JSON write is recoverable from the result journal.
            output.write_text('[')
            with progress.open('a') as stream:
                stream.write('{"key":')
            resumed = Augmentor()
            result = augment_records(data, output, resumed, ['fr'], 1)
            self.assertEqual(resumed.calls, ['first two', 'second one'])
            self.assertEqual(result[0]['captions_cs'], [['first one switched'], ['first two switched']])
            self.assertEqual(result[1]['captions_cs'], [['second one switched']])
            repeated = Augmentor()
            self.assertEqual(augment_records(data, output, repeated, ['fr'], 1), result)
            self.assertEqual(repeated.calls, [])
            self.assertEqual(json.loads(output.read_text()), result)

    def test_code_switch_dataset_keys_include_image_and_caption_index(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = [{'id': 7, 'file_path': 'first.jpg', 'captions': ['first']},
                    {'id': 7, 'file_path': './second.jpg', 'captions': ['second']}]
            for name in ['first', 'second']:
                Image.new('RGB', (8, 8)).save(root / (name + '.jpg'))
            (root / 'train_reid_en.json').write_text(json.dumps(data))
            variants = [{**item, 'captions_cs': [[item['captions'][0] + ' switched']]} for item in data]
            (root / 'train_reid_en_cs.json').write_text(json.dumps(variants))
            cfg = EasyDict(anno_dir=directory, image_dir=directory, text_encoder='unused',
                           data={'languages': ['en'], 'use_code_switch': True, 'code_switch_dir': directory,
                                 'code_switch_prob': 1.},
                           mlm={'is_mlm': False, 'mask_prob': .1, 'max_masks': 2, 'skipgram_prb': 0., 'skipgram_size': 1},
                           experiment={'text_length': 8})
            tokenizer = SimpleNamespace(cls_token='<s>', sep_token='</s>', pad_token_id=1, mask_token_id=2)
            with patch('misc.caption_dataset.build_tokenizer', return_value=tokenizer), \
                 patch('misc.caption_dataset.TextMaskingGenerator'), \
                 patch.object(ps_train_dataset, 'preprocess', side_effect=lambda caption, *args: (caption, 'mask')):
                dataset = ps_train_dataset(cfg, lambda image: torch.ones(3, 8, 8), 'train')
                self.assertEqual(dataset[0][1], 'first switched')
                self.assertEqual(dataset[1][1], 'second switched')
            cfg.data.languages = ['fr']
            with self.assertWarnsRegex(RuntimeWarning, 'not found'), \
                 patch('misc.caption_dataset.build_tokenizer', side_effect=RuntimeError('stop after warning')):
                with self.assertRaisesRegex(RuntimeError, 'stop after warning'):
                    ps_train_dataset(cfg, None, 'train')

    def test_translation_failures_are_counted_and_logged(self):
        augmentor = CodeSwitchAugmentor.__new__(CodeSwitchAugmentor)
        augmentor.translation_failures = 0
        augmentor.cache = SimpleNamespace(make_key=lambda *args: 'key', get=lambda key: None)
        augmentor.tokenizer = SimpleNamespace()
        with self.assertLogs('tools.offline_code_switch', level='WARNING') as messages:
            result = augmentor._translate_word('coat', 'en', 'fr')
        self.assertEqual(result, 'coat')
        self.assertEqual(augmentor.translation_failures, 1)
        self.assertIn('Translation failed', messages.output[0])

    def test_max_consecutive_applies_to_final_selected_positions(self):
        augmentor = CodeSwitchAugmentor.__new__(CodeSwitchAugmentor)
        augmentor.source_lang = 'en'
        augmentor._should_replace = lambda token: True
        doc = [SimpleNamespace(i=i, text=f'word{i}', lemma_='word') for i in range(20)]
        for maximum in (1, 2, 3):
            augmentor.max_consecutive = maximum
            for seed in range(30):
                random.seed(seed)
                selected = {index for index, word in augmentor._select_candidates(doc, 1.)}
                self.assertTrue(selected)
                for start in range(20 - maximum):
                    self.assertFalse(set(range(start, start + maximum + 1)) <= selected)

    def test_beit_position_bias_interpolation_preserves_cubic_grid_values(self):
        class Vision:
            patch_embed = SimpleNamespace(patch_shape=(4, 4))

            def state_dict(self):
                return {'blocks.0.attn.relative_position_bias_table': torch.zeros(52, 2)}

        # Compare against the legacy FITPACK regular-grid interpolation path.
        from scipy.interpolate import bisplev, dfitpack
        rng = np.random.default_rng(17)
        source = rng.normal(size=(5, 5))
        checkpoint = {'blocks.0.attn.relative_position_bias_table': torch.cat([
            torch.tensor(np.stack([source, source * 2], axis=-1).reshape(25, 2), dtype=torch.float32),
            torch.tensor([[91., 92.], [93., 94.], [95., 96.]])])}
        original = checkpoint['blocks.0.attn.relative_position_bias_table'].clone()
        interpolate_pos_embed(Vision(), checkpoint)
        result = checkpoint['blocks.0.attn.relative_position_bias_table']
        self.assertEqual(tuple(result.shape), (52, 2))
        torch.testing.assert_close(result[-3:], original[-3:])
        # Reconstruct the geometric grid used by BEiT and the old interp2d FITPACK call.
        left, right = 1.01, 1.5
        while right-left > 1e-6:
            q = (left+right)/2
            if (1-q**2)/(1-q) > 3:
                right = q
            else:
                left = q
        grid = np.array([-1-q, -1., 0., 1., 1+q])
        xnew = np.arange(-3., 4.)
        for head in range(2):
            z = original[:-3, head].numpy().reshape(5, 5)
            with self.assertWarns(DeprecationWarning):
                nx, tx, ny, ty, c, fp, ier = dfitpack.regrid_smth(grid, grid, z.T.ravel(), None, None, None, None, kx=3, ky=3, s=0.)
            expected = np.asarray(bisplev(xnew, xnew, (tx[:nx], ty[:ny], c[:(nx-4)*(ny-4)], 3, 3))).T
            np.testing.assert_allclose(result[:-3, head].numpy().reshape(7, 7), expected, rtol=1e-6, atol=1e-6)

    def test_multipedes_parquet_cli_help_and_required_arguments(self):
        command = [sys.executable, '-B', 'scripts/convert_multipedes_parquet.py']
        help_result = subprocess.run(command + ['--help'], cwd=REPO_ROOT, text=True,
                                     capture_output=True, timeout=30)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        for argument in ('--parquet-dir', '--image-root', '--output-dir'):
            self.assertIn(argument, help_result.stdout)
        missing_arguments = subprocess.run(command, cwd=REPO_ROOT, text=True,
                                           capture_output=True, timeout=30)
        self.assertEqual(missing_arguments.returncode, 2)
        self.assertIn('required', missing_arguments.stderr)
        for argument in ('--parquet-dir', '--image-root', '--output-dir'):
            self.assertIn(argument, missing_arguments.stderr)

    @unittest.skipUnless(importlib.util.find_spec("pyarrow") is not None,
                         "pyarrow is required for Parquet conversion test")
    def test_multipedes_parquet_cli_to_pretrain_jsonl(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from dataset.pretrain_dataset import ImageTextJsonDataset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shards = root / 'parquet' / 'tbprdataset' / 'output_v2' / 'final_dataset_aligned'
            images = root / 'images'
            images.mkdir()
            Image.new('RGB', (8, 8)).save(images / 'one.jpg')
            for lang, caption in [('DE', 'eine Person'), ('FR', 'une personne'), ('ZH', '一个人')]:
                folder = shards / lang
                folder.mkdir(parents=True)
                pq.write_table(pa.Table.from_pylist([
                    {'image_id': 'one.jpg', 'caption_idx': 0, 'source_caption': 'a person',
                     'translated_caption': caption, 'target_lang': lang},
                    {'image_id': 'one.jpg', 'caption_idx': 1, 'source_caption': '',
                     'translated_caption': ' ' if lang == 'FR' else None, 'target_lang': lang},
                ]), folder / 'shard_0000.parquet')
            output = root / 'jsonl'
            process = subprocess.run([sys.executable, '-B', 'scripts/convert_multipedes_parquet.py',
                                      '--parquet-dir', str(root / 'parquet'), '--image-root', str(images),
                                      '--output-dir', str(output)], cwd=REPO_ROOT, text=True,
                                     capture_output=True, timeout=30)
            self.assertEqual(process.returncode, 0, process.stderr)
            self.assertIn('6 rows', process.stdout)
            self.assertIn('1 JSONL records, 4 image-text pairs', process.stdout)
            records = [json.loads(line) for line in (output / 'multipedes_00000.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), 1)
            self.assertEqual(set(records[0]['caption']), {'en', 'zh', 'fr', 'de'})
            self.assertTrue(Path(records[0]['binary']).is_file())
            dataset = ImageTextJsonDataset.__new__(ImageTextJsonDataset)
            dataset.language_chosen = None
            for lang in ['en', 'zh', 'fr', 'de']:
                dataset.language_chosen = lang
                text, actual_lang = dataset.get_caption(records[0]['caption'])
                self.assertEqual(actual_lang, lang)
                self.assertEqual(text, records[0]['caption'][lang])
