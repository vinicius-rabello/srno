import torch
import numpy as np
from torch.utils.data import Dataset
import os

from datasets import register

@register('sr-tiny')
class SRTinyDataset(Dataset):
    def __init__(self, root_path, downsample_factor=4, repeat=1):
        # Load HR data from .npy files
        hr_files = [f for f in sorted(os.listdir(root_path)) if f.endswith('.npy')]
        self.hr_files = [np.load(os.path.join(root_path, file)).astype(np.float32) for file in hr_files]
        self.hr_data = np.concatenate(self.hr_files, axis=0)[:,:,:,2:4]

        # Downscale and Upscale HR data to create LR data
        self.downsample_factor = downsample_factor
        N, H, W, C = self.hr_data.shape
        f = self.downsample_factor
        if H % f != 0 or W % f != 0:
            raise ValueError(f"HR dimensions ({H}, {W}) must be divisible by downsample_factor ({f}) squared.")
        
        # First Downscale
        reshaped_hr = self.hr_data.reshape(N, H//f, f, W//f, f, C)
        self.hr_data = reshaped_hr.mean(axis=(2, 4))

    def __len__(self):
        return self.hr_data.shape[0]
    
    def __getitem__(self, idx):
        hr_img = self.hr_data[idx]  # (H, W, C)
        hr_tensor = torch.tensor(hr_img, dtype=torch.float32)
        hr_tensor = hr_tensor.permute(2, 0, 1)  # (C, H, W)

        # Normalize to [0, 1] if data is in [0, 255] range
        if hr_tensor.max() > 1.0:
            hr_tensor = hr_tensor / 255.0

        return hr_tensor
    
if __name__ == "__main__":
    import matplotlib.pyplot as plt
    dataset = SRTinyDataset(root_path='data/train', downsample_factor=4)
    print(f"Dataset length: {len(dataset)}")

    # Get the first item (index 0)
    hr_sample = dataset[0]

    # Print the shapes
    print(f"Shape of the returned High-Resolution (HR) image: {hr_sample.shape}")
        
    # Optional: Check data types
    print(f"Dtype of HR image: {hr_sample.dtype}")
    plt.imsave('hr_u.png', hr_sample.numpy()[0])
    plt.imsave('hr_v.png', hr_sample.numpy()[1])