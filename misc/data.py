import json
import os
import random

import numpy as np
import torch
from PIL import Image
from PIL import ImageFilter
from torch.utils.data import DataLoader
from torchvision import transforms

from misc.caption_dataset import ps_train_dataset, ps_eval_dataset
from misc.utils import is_using_distributed


def pil_loader(path):
    # open path as file to avoid ResourceWarning (https://github.com/python-pillow/Pillow/issues/835)
    with open(path, 'rb') as f:
        img = Image.open(f)
        return img.convert('RGB')


class cuhkpedes_eval(torch.utils.data.Dataset):
    def __init__(self, ann_file, transform, image_root):
        with open(ann_file, 'r', encoding='utf-8') as f:
            self.ann = json.load(f)
        self.transform = transform
        self.image_root = image_root

        self.text = []
        self.image = []
        self.txt2img = {}
        self.img2txt = {}
        self.pid2txt, self.pid2img = {}, {}
        self.txt_ids, self.img_ids = [], []

        txt_id = 0
        for img_id, ann in enumerate(self.ann):
            self.image.append(ann['image'])
            if ann['image_id'] not in self.pid2txt.keys():
                self.pid2txt[ann['image_id']] = []
                self.pid2img[ann['image_id']] = []
            self.pid2img[ann['image_id']].append(img_id)
            self.img_ids.append(ann['image_id'])
            for i, caption in enumerate(ann['caption']):
                self.text.append(caption)
                self.pid2txt[ann['image_id']].append(txt_id)
                self.txt_ids.append(ann['image_id'])
                txt_id += 1

        for tid in range(len(self.text)):
            self.txt2img[tid] = self.pid2img[self.txt_ids[tid]]
        for iid in range(len(self.image)):
            self.img2txt[iid] = self.pid2txt[self.img_ids[iid]]

    def __len__(self):
        return len(self.image)

    def __getitem__(self, index):
        image_path = os.path.join(self.image_root, self.ann[index]['image'])
        image = Image.open(image_path)
        image = self.transform(image)

        return image, index


def build_eval_transform(size):
    if isinstance(size, int):
        size = (size, size)
    return transforms.Compose([
        transforms.Resize(size, interpolation=transforms.InterpolationMode.BICUBIC, antialias=True),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def build_pedes_data(config, *, include_train=True):
    size = config.experiment.input_resolution
    text_length = config.experiment.text_length
    if isinstance(size, int):
        size = (size, size)

    val_transform = build_eval_transform(size)

    train_loader = None
    train_sampler = None
    if include_train:
        rand_from = [
            transforms.ColorJitter(.1, .1, .1, 0),
            transforms.RandomRotation(15),
            transforms.RandomResizedCrop(size, (0.9, 1.0), antialias=True),
            transforms.RandomGrayscale(),
            transforms.RandomHorizontalFlip(),
            transforms.RandomErasing(scale=(0.10, 0.20)),
        ]
        train_dataset = ps_train_dataset(config, Choose(rand_from, size), split='train', max_words=text_length)
        if is_using_distributed():
            train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset)
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=config.data.batch_size,
            shuffle=train_sampler is None,
            num_workers=config.data.num_workers,
            pin_memory=True,
            sampler=train_sampler,
            drop_last=True,
            collate_fn=train_dataset.collate_fn,
        )
    lan_list = config.data.languages
    test_loaders = {}
    for lan in lan_list:
        test_dataset = ps_eval_dataset(config, val_transform, split='test', max_words=text_length, lan=lan)
        test_loader = DataLoader(
            dataset=test_dataset,
            batch_size=32,
            shuffle=False,
            sampler=None,
            drop_last=False,
        )
        test_loaders[lan] = test_loader

    return {
        'train_loader': train_loader,
        'train_sampler': train_sampler,
        'test_loaders': test_loaders,
    }


normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


class Choose:
    def __init__(self, rand_from, size):
        self.choose_from = rand_from
        self.size = size

    def __call__(self, image):
        aug_choice = np.random.choice(self.choose_from, 2)
        return transforms.Compose([
            transforms.Resize(self.size),
            transforms.ToTensor(),
            *aug_choice,
            normalize
        ])(image)
