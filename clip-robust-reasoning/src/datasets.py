"""
数据集加载器
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
from typing import List, Tuple, Optional
import json


class CIFAR100Dataset:
    """CIFAR-100 数据集包装器"""

    def __init__(self, root: str = "data/cifar100", train: bool = False, transform=None):
        self.dataset = datasets.CIFAR100(
            root=root,
            train=train,
            download=True,
            transform=transform
        )
        self.classes = self.dataset.classes

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def get_dataloader(self, batch_size: int = 32, shuffle: bool = False, num_workers: int = 4):
        return DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )


class OxfordPetsDataset:
    """Oxford-IIIT Pets 数据集包装器"""

    def __init__(self, root: str = "data/oxford-pets", split: str = "test", transform=None):
        self.dataset = datasets.OxfordIIITPet(
            root=root,
            split=split,
            download=True,
            transform=transform
        )
        self.classes = self.dataset.classes

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        return self.dataset[idx]

    def get_dataloader(self, batch_size: int = 32, shuffle: bool = False, num_workers: int = 4):
        return DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True
        )


class OKVQADataset:
    """OK-VQA 数据集（简化版本用于演示）"""

    def __init__(self, root: str = "data/okvqa", split: str = "val"):
        self.root = root
        self.split = split
        self.data = self._load_data()

    def _load_data(self):
        """加载 OK-VQA 数据"""
        data_file = os.path.join(self.root, f"{self.split}_sample.json")

        if not os.path.exists(data_file):
            # 创建示例数据
            sample_data = self._create_sample_data()
            os.makedirs(self.root, exist_ok=True)
            with open(data_file, 'w') as f:
                json.dump(sample_data, f, indent=2)
            return sample_data

        with open(data_file, 'r') as f:
            return json.load(f)

    def _create_sample_data(self):
        """创建示例 VQA 数据"""
        return [
            {
                "question_id": 1,
                "image_id": "sample_001",
                "question": "What animal is in the image?",
                "answers": ["cat", "kitten", "feline"],
                "image_path": "data/okvqa/images/sample_001.jpg"
            },
            {
                "question_id": 2,
                "image_id": "sample_002",
                "question": "What color is the car?",
                "answers": ["red", "crimson"],
                "image_path": "data/okvqa/images/sample_002.jpg"
            },
            {
                "question_id": 3,
                "image_id": "sample_003",
                "question": "Where is this photo taken?",
                "answers": ["beach", "seaside", "ocean"],
                "image_path": "data/okvqa/images/sample_003.jpg"
            },
        ]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


def get_dataset(dataset_name: str, root: str = "data", split: str = "test", transform=None):
    """
    统一的数据集获取接口

    Args:
        dataset_name: 数据集名称 (cifar100, pets, okvqa)
        root: 数据根目录
        split: 数据集划分
        transform: 数据变换

    Returns:
        dataset: 数据集对象
    """
    dataset_name = dataset_name.lower()

    if dataset_name == "cifar100":
        return CIFAR100Dataset(
            root=os.path.join(root, "cifar100"),
            train=(split == "train"),
            transform=transform
        )
    elif dataset_name == "pets":
        return OxfordPetsDataset(
            root=os.path.join(root, "oxford-pets"),
            split=split,
            transform=transform
        )
    elif dataset_name == "okvqa":
        return OKVQADataset(
            root=os.path.join(root, "okvqa"),
            split=split
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")


def get_classnames(dataset_name: str):
    """
    获取数据集类别名称

    Args:
        dataset_name: 数据集名称

    Returns:
        classnames: 类别名称列表
    """
    if dataset_name == "cifar100":
        dataset = datasets.CIFAR100(root="data/cifar100", train=False, download=True)
        return dataset.classes
    elif dataset_name == "pets":
        dataset = datasets.OxfordIIITPet(root="data/oxford-pets", split="test", download=True)
        return dataset.classes
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
