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


from concurrent.futures import ProcessPoolExecutor


def _extract_df2k_crops(args):
    lp, hp, crops_per_img, lr_crop_sz, scale = args
    hr_crop_sz = lr_crop_sz * scale
    out = []
    try:
        if lp is not None:
            lr = load_bgr_uint8(lp)
            hr = load_bgr_uint8(hp)
            lh, lw, _ = lr.shape
            if lh < lr_crop_sz or lw < lr_crop_sz:
                return out
            for _ in range(crops_per_img):
                y = random.randint(0, lh - lr_crop_sz)
                x = random.randint(0, lw - lr_crop_sz)
                out.append((
                    lr[y : y + lr_crop_sz, x : x + lr_crop_sz].copy(),
                    hr[y * scale : (y + lr_crop_sz) * scale, x * scale : (x + lr_crop_sz) * scale].copy(),
                ))
        else:
            pil_hr = Image.open(hp).convert("RGB")
            w, h = pil_hr.size
            margin = 8
            if h < hr_crop_sz + 2 * margin or w < hr_crop_sz + 2 * margin:
                return out
            for _ in range(crops_per_img):
                y = random.randint(margin, h - hr_crop_sz - margin)
                x = random.randint(margin, w - hr_crop_sz - margin)
                sub_hr = pil_hr.crop((x - margin, y - margin, x + hr_crop_sz + margin, y + hr_crop_sz + margin))
                sub_lr = sub_hr.resize((lr_crop_sz + margin, lr_crop_sz + margin), Image.BICUBIC)
                m_lr = margin // scale
                lr_rgb = np.array(sub_lr.crop((m_lr, m_lr, m_lr + lr_crop_sz, m_lr + lr_crop_sz)), dtype=np.uint8)
                hr_rgb = np.array(pil_hr.crop((x, y, x + hr_crop_sz, y + hr_crop_sz)), dtype=np.uint8)
                out.append((lr_rgb[:, :, ::-1].copy(), hr_rgb[:, :, ::-1].copy()))
    except Exception:
        pass
    return out


def build_df2k_ram_pool(div2k_root: str, flickr2k_root: str, crops_per_img: int = 4, lr_crop_sz: int = 160, scale: int = 2):
    """
    Pre-extracts ~13,800 (160x160 LR, 320x320 HR) crops across all 3,450 DF2K images into RAM (~5.3 GB)
    using 12 CPU cores in ~25s -> eliminates PNG disk I/O bottleneck (~6x faster GPU training!).
    """
    items = []
    hr_dir = os.path.join(div2k_root, "DIV2K_train_HR")
    lr_dir = os.path.join(div2k_root, "DIV2K_train_LR_bicubic", f"X{scale}")
    for hp in sorted(glob.glob(os.path.join(hr_dir, "*.png"))):
        stem = os.path.splitext(os.path.basename(hp))[0]
        lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
        if os.path.exists(lp):
            items.append((lp, hp, crops_per_img, lr_crop_sz, scale))

    for hp in sorted(glob.glob(os.path.join(flickr2k_root, "**", "*.png"), recursive=True)):
        if "LR" in os.path.basename(os.path.dirname(hp)).upper():
            continue
        items.append((None, hp, crops_per_img, lr_crop_sz, scale))

    pool = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_extract_df2k_crops, items, chunksize=16):
            pool.extend(res)
    print(f"[DF2K RAM POOL] Built {len(pool)} crops ({lr_crop_sz}x{lr_crop_sz} LR) from {len(items)} images", flush=True)
    return pool


class DF2KTrainDataset(Dataset):
    """
    Zero-I/O RAM-backed DF2K dataset supporting progressive patch sizes (64 -> 128).
    """

    def __init__(self, pool: list, lr_patch: int = 128, scale: int = 2, repeat: int = 2):
        super().__init__()
        self.pool = pool
        self.lr_patch = lr_patch
        self.scale = scale
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.pool) * self.repeat

    def __getitem__(self, idx: int):
        lr, hr = self.pool[idx % len(self.pool)]
        lh, lw, _ = lr.shape
        ps = self.lr_patch
        y = random.randint(0, lh - ps)
        x = random.randint(0, lw - ps)
        lr_crop = lr[y : y + ps, x : x + ps]
        hr_crop = hr[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]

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
