import os
import json
from PIL import Image

import numpy as np
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import register

@register('image-folder')
class ImageFolder(Dataset):

    def __init__(self, root_path, split_file=None, split_key=None, first_k=None,
                 repeat=1):
        self.repeat = repeat

        if split_file is None:
            filenames = sorted(os.listdir(root_path))
        else:
            with open(split_file, 'r') as f:
                filenames = json.load(f)[split_key]
        if first_k is not None:
            filenames = filenames[:first_k]

        self.files = []
        for filename in filenames:
            file = os.path.join(root_path, filename)
            self.files.append(transforms.ToTensor()(
                Image.open(file).convert('RGB')))

    def __len__(self):
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        x = self.files[idx % len(self.files)]
        return x


if __name__ == '__main__':
    dataset = ImageFolder(root_path='ab/')
    print(f"Dataset length: {len(dataset)}")
    sample = dataset[0]
    print(f"Shape of the returned image: {sample.shape}")
    print(f"Dtype of image: {sample.dtype}")