import os
import glob
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def load_bgr_uint8(path: str) -> np.ndarray:
    img = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    return img[:, :, ::-1].copy()  # RGB -> BGR to match NPU spec


class DIV2KTrainDataset(Dataset):
    """
    DIV2K 2x training dataset with random 128x128 LR tile crops (256x256 HR)
    and dihedral (flip + rot90) augmentations.
    Preloads images into RAM for fast GPU-saturated training.
    """

    def __init__(
        self,
        root: str,
        lr_patch: int = 128,
        scale: int = 2,
        repeat: int = 20,
        cache_ram: bool = True,
    ):
        super().__init__()
        self.lr_patch = lr_patch
        self.scale = scale
        self.repeat = repeat
        self.cache_ram = cache_ram

        hr_dir = os.path.join(root, "DIV2K_train_HR")
        lr_dir = os.path.join(root, "DIV2K_train_LR_bicubic", f"X{scale}")
        hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        if not hr_paths:
            raise FileNotFoundError(f"No PNGs found in {hr_dir}")

        self.pairs = []
        for hp in hr_paths:
            stem = os.path.splitext(os.path.basename(hp))[0]
            lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
            if not os.path.exists(lp):
                raise FileNotFoundError(f"Missing LR image: {lp}")
            self.pairs.append((lp, hp))

        self.cache = None
        if cache_ram:
            self.cache = [(load_bgr_uint8(lp), load_bgr_uint8(hp)) for lp, hp in self.pairs]

    def __len__(self) -> int:
        return len(self.pairs) * self.repeat

    def __getitem__(self, idx: int):
        i = idx % len(self.pairs)
        if self.cache is not None:
            lr, hr = self.cache[i]
        else:
            lp, hp = self.pairs[i]
            lr, hr = load_bgr_uint8(lp), load_bgr_uint8(hp)

        lh, lw, _ = lr.shape
        ps = self.lr_patch
        y = random.randint(0, lh - ps)
        x = random.randint(0, lw - ps)
        lr_crop = lr[y : y + ps, x : x + ps]
        hr_crop = hr[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]

        # Random flip & 90-deg rotation
        if random.random() < 0.5:
            lr_crop = lr_crop[:, ::-1]
            hr_crop = hr_crop[:, ::-1]
        if random.random() < 0.5:
            lr_crop = lr_crop[::-1, :]
            hr_crop = hr_crop[::-1, :]
        if random.random() < 0.5:
            lr_crop = np.transpose(lr_crop, (1, 0, 2))
            hr_crop = np.transpose(hr_crop, (1, 0, 2))

        lr_t = torch.from_numpy(np.ascontiguousarray(lr_crop)).permute(2, 0, 1).float().div_(255.0)
        hr_t = torch.from_numpy(np.ascontiguousarray(hr_crop)).permute(2, 0, 1).float().div_(255.0)
        return lr_t, hr_t


class DIV2KValidDataset(Dataset):
    def __init__(self, root: str, scale: int = 2):
        super().__init__()
        hr_dir = os.path.join(root, "DIV2K_valid_HR")
        lr_dir = os.path.join(root, "DIV2K_valid_LR_bicubic", f"X{scale}")
        hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        if not hr_paths:
            raise FileNotFoundError(f"No PNGs found in {hr_dir}")
        self.pairs = []
        for hp in hr_paths:
            stem = os.path.splitext(os.path.basename(hp))[0]
            lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
            self.pairs.append((lp, hp, stem))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        lp, hp, stem = self.pairs[idx]
        lr = load_bgr_uint8(lp)
        hr = load_bgr_uint8(hp)
        # Ensure exact 2x alignment
        lh, lw, _ = lr.shape
        hr = hr[: lh * 2, : lw * 2]
        lr_t = torch.from_numpy(lr).permute(2, 0, 1).float().div_(255.0)
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).float().div_(255.0)
        return lr_t, hr_t, stem


class DF2KTrainDataset(Dataset):
    """
    Combined DF2K (DIV2K 800 + Flickr2K 2,650 = 3,450 images) training dataset.
    Supports dynamic lr_patch size (for progressive patch training 64 -> 128)
    and exact antialiased PIL BICUBIC 2x LR generation for HR-only Flickr2K images.
    """

    def __init__(
        self,
        div2k_root: str,
        flickr2k_root: str,
        lr_patch: int = 128,
        scale: int = 2,
        repeat: int = 6,
    ):
        super().__init__()
        self.lr_patch = lr_patch
        self.scale = scale
        self.repeat = repeat

        self.items = []
        # 1. DIV2K (paired LR + HR)
        hr_dir = os.path.join(div2k_root, "DIV2K_train_HR")
        lr_dir = os.path.join(div2k_root, "DIV2K_train_LR_bicubic", f"X{scale}")
        for hp in sorted(glob.glob(os.path.join(hr_dir, "*.png"))):
            stem = os.path.splitext(os.path.basename(hp))[0]
            lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
            if os.path.exists(lp):
                self.items.append((lp, hp))

        # 2. Flickr2K (HR images -> crop HR then exact PIL BICUBIC 2x downsample on-the-fly)
        f_pngs = sorted(glob.glob(os.path.join(flickr2k_root, "**", "*.png"), recursive=True))
        for hp in f_pngs:
            # Avoid picking up any LR subfolder if present
            if "LR" in os.path.basename(os.path.dirname(hp)).upper():
                continue
            self.items.append((None, hp))

        if not self.items:
            raise FileNotFoundError(f"No DF2K images found in {div2k_root} / {flickr2k_root}")
        print(f"[DF2K] Loaded {len(self.items)} training images (DIV2K + Flickr2K)", flush=True)

    def set_lr_patch(self, lr_patch: int):
        self.lr_patch = lr_patch

    def __len__(self) -> int:
        return len(self.items) * self.repeat

    def __getitem__(self, idx: int):
        lp, hp = self.items[idx % len(self.items)]
        ps = self.lr_patch
        hr_ps = ps * self.scale

        if lp is not None:
            lr = load_bgr_uint8(lp)
            hr = load_bgr_uint8(hp)
            lh, lw, _ = lr.shape
            y = random.randint(0, lh - ps)
            x = random.randint(0, lw - ps)
            lr_crop = lr[y : y + ps, x : x + ps]
            hr_crop = hr[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]
        else:
            pil_hr = Image.open(hp).convert("RGB")
            w, h = pil_hr.size
            if h < hr_ps or w < hr_ps:
                pil_hr = pil_hr.resize((max(w, hr_ps), max(h, hr_ps)), Image.BICUBIC)
                w, h = pil_hr.size
            # Crop with 8px margin so bicubic kernel has exact context
            margin = 8
            if h >= hr_ps + 2 * margin and w >= hr_ps + 2 * margin:
                y = random.randint(margin, h - hr_ps - margin)
                x = random.randint(margin, w - hr_ps - margin)
                sub_hr = pil_hr.crop((x - margin, y - margin, x + hr_ps + margin, y + hr_ps + margin))
                sub_lr = sub_hr.resize((ps + margin, ps + margin), Image.BICUBIC)
                m_lr = margin // self.scale
                lr_rgb = np.array(sub_lr.crop((m_lr, m_lr, m_lr + ps, m_lr + ps)), dtype=np.uint8)
                hr_rgb = np.array(pil_hr.crop((x, y, x + hr_ps, y + hr_ps)), dtype=np.uint8)
            else:
                y = random.randint(0, h - hr_ps)
                x = random.randint(0, w - hr_ps)
                hr_pil_c = pil_hr.crop((x, y, x + hr_ps, y + hr_ps))
                lr_rgb = np.array(hr_pil_c.resize((ps, ps), Image.BICUBIC), dtype=np.uint8)
                hr_rgb = np.array(hr_pil_c, dtype=np.uint8)
            lr_crop = lr_rgb[:, :, ::-1].copy()
            hr_crop = hr_rgb[:, :, ::-1].copy()

        # Random flip & 90-deg rotation
        if random.random() < 0.5:
            lr_crop = lr_crop[:, ::-1]
            hr_crop = hr_crop[:, ::-1]
        if random.random() < 0.5:
            lr_crop = lr_crop[::-1, :]
            hr_crop = hr_crop[::-1, :]
        if random.random() < 0.5:
            lr_crop = np.transpose(lr_crop, (1, 0, 2))
            hr_crop = np.transpose(hr_crop, (1, 0, 2))

        lr_t = torch.from_numpy(np.ascontiguousarray(lr_crop)).permute(2, 0, 1).float().div_(255.0)
        hr_t = torch.from_numpy(np.ascontiguousarray(hr_crop)).permute(2, 0, 1).float().div_(255.0)
        return lr_t, hr_t
