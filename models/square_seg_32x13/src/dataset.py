from pathlib import Path

import numpy as np
from PIL import Image

try:
    from torch.utils.data import Dataset
except ImportError:  
    class Dataset: 
        pass


def _open_grayscale(path, image_height=None, image_width=None, is_mask=False):
    image = Image.open(path).convert("L")
    if image_height is not None and image_width is not None and image.size != (image_width, image_height):
        resample = Image.Resampling.NEAREST if is_mask else Image.Resampling.BILINEAR
        image = image.resize((image_width, image_height), resample)
    return image


def load_image_array(path, image_height=None, image_width=None):
    image = _open_grayscale(path, image_height=image_height, image_width=image_width, is_mask=False)
    return np.asarray(image, dtype=np.float32) / 255.0


def load_mask_array(path, image_height=None, image_width=None):
    image = _open_grayscale(path, image_height=image_height, image_width=image_width, is_mask=True)
    return (np.asarray(image, dtype=np.uint8) > 127).astype(np.float32)


def find_image_files(root, pattern="*_image.tif"):
    root = Path(root)
    images = sorted(root.rglob(pattern))
    if not images:
        raise FileNotFoundError(f"No images matching '{pattern}' found under {root}")
    return images


class SquareSegDataset(Dataset):
    def __init__(self, root, image_height=128, image_width=128, augment=False):
        self.root = Path(root)
        self.image_height = image_height
        self.image_width = image_width
        self.augment = augment
        self.image_files = find_image_files(self.root)
        self.label_files = []

        for image_path in self.image_files:
            label_path = image_path.with_name(image_path.name.replace("_image.tif", "_label.tif"))
            self.label_files.append(label_path)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, index):
        import torch

        image = load_image_array(
            self.image_files[index],
            image_height=self.image_height,
            image_width=self.image_width,
        )
        mask = load_mask_array(
            self.label_files[index],
            image_height=self.image_height,
            image_width=self.image_width,
        )

        if self.augment and torch.rand(1).item() > 0.5:
            image = np.flip(image, axis=1).copy()
            mask = np.flip(mask, axis=1).copy()

        image_tensor = torch.from_numpy(image).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)
        return image_tensor, mask_tensor
