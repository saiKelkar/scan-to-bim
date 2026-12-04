# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     name: python3
#   accelerator: GPU
# ---

# %% [markdown]
# # Scan-to-BIM, stage 2: adding deep learning
#
# Stage 1 found walls, floors and ceilings with geometry alone. On the held-out S3DIS Area 5 it reached wall IoU 0.63,
# but it almost never found doors, because a closed door sits flat in the wall and looks like wall.
#
# This notebook trains a point-cloud segmentation network, **PointNet++** or **RandLA-Net** (choose in section 3),
# and tests three things on Area 5:
#
# 1. **Baseline:** stage 1, geometry only (the frozen settings from stage 1).
# 2. **Network only:** the class the network predicts for every point.
# 3. **Hybrid:** the network's labels feed the stage-1 geometry. Walls are fitted only to points the network calls wall,
#    floor and ceiling heights come from points it calls floor and ceiling, and **doors and windows come from the network**,
#    including closed doors. The result is still a clean IFC model with planar walls and cut openings.
#
# Protocol: train on Areas 1, 2, 3, 4 and 6, test on Area 5 (the standard S3DIS split). About 10% of the training rooms
# are held back for validation, so Area 5 is never used to choose anything.
#
# **Before you start:** Runtime → Change runtime type → **T4 GPU**. Training saves to your Drive after every epoch, so if
# Colab disconnects, just run all cells again and it continues where it stopped.

# %% [markdown]
# ## 1. Install and set up

# %%
# !pip install -q open3d "ifcopenshell>=0.8" plotly

# %%
import os, sys, json, time, glob, subprocess, shutil, math

try:
    from google.colab import drive
    drive.mount("/content/drive")
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# The stage-1 functions live in s2b_core.py: in your GitHub repo, or in MyDrive/S3DIS until you push it
REPO_DIR = "/content/scan-to-bim"
if IN_COLAB:
    if not os.path.exists(REPO_DIR):
        subprocess.run(["git", "clone", "-q", "https://github.com/saiKelkar/scan-to-bim", REPO_DIR], check=True)
    else:
        subprocess.run(["git", "-C", REPO_DIR, "pull", "-q"], check=False)
    sys.path.insert(0, REPO_DIR)
    sys.path.insert(1, "/content/drive/MyDrive/S3DIS")   # s2b_core.py kept in Drive, used until it is in the repo
else:
    sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
import matplotlib
if not IN_COLAB and "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
import torch
import torch.nn as nn
import torch.nn.functional as F
import open3d as o3d
import s2b_core as core

SHOW = IN_COLAB or "ipykernel" in sys.modules
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("In Colab:", IN_COLAB, "| device:", DEVICE, "| torch", torch.__version__)
if IN_COLAB and DEVICE == "cpu":
    print("WARNING: no GPU. Runtime -> Change runtime type -> T4 GPU, then run all again.")

# %% [markdown]
# ## 2. Data: all six Areas
#
# Uses the S3DIS zip already in your Drive (stage 1 saved it there), or downloads it once.
# The first session unzips all six Areas (about 10 minutes). After the training Areas have been cached in your Drive
# (section 4), later sessions only unzip Area 5, which the comparison in section 9 needs.

# %%
MIRROR = "https://huggingface.co/datasets/cminst/S3DIS/resolve/main/Stanford3dDataset_v1.2_Aligned_Version.zip"
ZIP_PATH = "/content/drive/MyDrive/S3DIS/Stanford3dDataset_v1.2_Aligned_Version.zip"
LOCAL_ZIP = "/content/s3dis.zip"
DATA_ROOT = os.environ.get("S3DIS_ROOT", "/content/s3dis/Stanford3dDataset_v1.2_Aligned_Version")
AREAS = ["Area_1", "Area_2", "Area_3", "Area_4", "Area_5", "Area_6"]

CACHE_DIR = os.path.join("/content/drive/MyDrive/S3DIS" if IN_COLAB else os.environ.get("S2_WORK", "s2_work"), "cache_4cm")
cached = lambda a: os.path.exists(os.path.join(CACHE_DIR, a, "_done"))
NEED_RAW = [a for a in AREAS if a == "Area_5" or not cached(a)]
print("Areas to unzip this session:", NEED_RAW)


def get_local_zip(fresh=False):
    """Unzip from Colab's own disk: reading a 4 GB zip straight from Drive can fail partway."""
    if fresh and os.path.exists(LOCAL_ZIP):
        os.remove(LOCAL_ZIP)
    if not os.path.exists(LOCAL_ZIP):
        if os.path.exists(ZIP_PATH) and not fresh:
            print(f"Copying zip from Drive ({os.path.getsize(ZIP_PATH)/1e9:.2f} GB)...")
            shutil.copy(ZIP_PATH, LOCAL_ZIP)
        else:
            print("Downloading S3DIS from the mirror (about 4 GB)...")
            subprocess.run(["wget", "-q", "--show-progress", "-O", LOCAL_ZIP, MIRROR], check=True)
            os.makedirs(os.path.dirname(ZIP_PATH), exist_ok=True)
            shutil.copy(LOCAL_ZIP, ZIP_PATH)          # refresh the Drive copy too
    return LOCAL_ZIP


if IN_COLAB and not all(os.path.isdir(os.path.join(DATA_ROOT, a)) for a in NEED_RAW):
    os.makedirs("/content/s3dis", exist_ok=True)
    z = get_local_zip()
    for a in NEED_RAW:
        print("Unzipping", a, "...")
        cmd = ["unzip", "-q", "-n", z, f"Stanford3dDataset_v1.2_Aligned_Version/{a}/*", "-d", "/content/s3dis"]
        if subprocess.run(cmd).returncode not in (0, 1):     # 1 = warnings only, fine
            print("  zip looks damaged, downloading a fresh copy and retrying")
            z = get_local_zip(fresh=True)
            subprocess.run(cmd[:3] + [z] + cmd[4:], check=True)
print({a: len(os.listdir(os.path.join(DATA_ROOT, a))) for a in AREAS if os.path.isdir(os.path.join(DATA_ROOT, a))})

# %% [markdown]
# ## 3. Settings
#
# **Choose the network here.** `MODEL = "pointnet2"` or `MODEL = "randlanet"`. Each model keeps its own checkpoints,
# predictions and results in separate Drive folders, so running one never overwrites the other.
#
# - **PointNet++** sees 1.5 m × 1.5 m columns of 4,096 points: 30 epochs × 500 steps × 16 blocks, about 2 hours on a T4.
# - **RandLA-Net** sees much bigger pieces, the 40,960 points nearest to a random centre (roughly a 4–6 m patch of room):
#   30 epochs × 500 steps × 4 patches, about 2.5–3 hours on a T4.

# %%
MODEL = os.environ.get("S2_MODEL", "pointnet2")        # "pointnet2" or "randlanet"
assert MODEL in ("pointnet2", "randlanet"), MODEL

DRIVE = "/content/drive/MyDrive/S3DIS" if IN_COLAB else os.environ.get("S2_WORK", "s2_work")
CACHE_DIR = os.path.join(DRIVE, "cache_4cm")       # downsampled rooms (.npy), made once, shared by both models
SUFFIX = "" if MODEL == "pointnet2" else "_randlanet"   # PointNet++ keeps the folder names from the first run
CKPT_DIR = os.path.join(DRIVE, "stage2_checkpoints" + SUFFIX)
OUT_DIR = os.path.join(DRIVE, "outputs_stage2" + SUFFIX)
for d in (CACHE_DIR, CKPT_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

TRAIN_AREAS = ["Area_1", "Area_2", "Area_3", "Area_4", "Area_6"]
TEST_AREA = "Area_5"
NUM_CLASSES = len(core.CLASSES)

CFG = dict(
    voxel=0.04,            # one point per 4 cm cube for the network
    block=1.5,             # PointNet++: 1.5 m x 1.5 m columns of the room
    num_points=4096,       # points per training sample
    batch=16, epochs=30, steps_per_epoch=500,
    lr=1e-3, weight_decay=1e-4,
    val_blocks=400,        # validation samples from held-back training rooms
    workers=2, seed=0,
    infer_stride=0.75,     # PointNet++: overlapping blocks at test time, predictions averaged
    infer_batch=16,
)
if MODEL == "randlanet":
    CFG.update(num_points=40960, batch=4, lr=1e-2, weight_decay=0.0, val_blocks=100, infer_batch=4,
               k_neighbors=16, ratios=[4, 4, 4, 4, 2], d_out=[16, 64, 128, 256, 512],
               lr_decay=0.95,          # learning rate x0.95 every epoch, as in the RandLA-Net paper
               infer_cover=2)          # every point is predicted at least twice at test time
if os.environ.get("S2_QUICK"):   # tiny settings used only to test this notebook on a CPU
    CFG.update(voxel=0.06, num_points=1024 if MODEL == "pointnet2" else 2048, batch=2, epochs=2,
               steps_per_epoch=3, val_blocks=4, workers=0, infer_batch=2)
print("MODEL:", MODEL)

# Use exactly the stage-1 settings that were frozen before the Area 5 test
FROZEN = os.path.join(REPO_DIR if IN_COLAB else os.getcwd(), "S3DIS", "outputs_Area_5", "frozen_params.json")
if os.path.exists(FROZEN):
    with open(FROZEN) as fh:
        frozen = json.load(fh)
    changed = [k for k in frozen if k in core.P and np.atleast_1d(frozen[k]).tolist() != np.atleast_1d(core.P[k]).tolist()]
    core.P.update(frozen)
    print("Stage-1 settings loaded from frozen_params.json", "(differences from s2b_core:", changed or "none", ")")
P = core.P
torch.manual_seed(CFG["seed"]); np.random.seed(CFG["seed"])
print(CFG)

# %% [markdown]
# ## 4. Prepare the data once
#
# Every room is downsampled to 4 cm and saved as a small `.npy` file in your Drive (x, y, z, r, g, b, label).
# This takes about 20 minutes the first time and is instant afterwards.

# %%
def rooms_in(area):
    if cached(area):                                   # already prepared in an earlier session
        return sorted(f[:-4] for f in os.listdir(os.path.join(CACHE_DIR, area)) if f.endswith(".npy"))
    base = os.path.join(DATA_ROOT, area)
    return sorted(r for r in os.listdir(base) if os.path.isdir(os.path.join(base, r, "Annotations")))


def cached_room(area, room):
    path = os.path.join(CACHE_DIR, area, f"{room}.npy")
    if os.path.exists(path):
        return np.load(path)
    R = core.load_room(os.path.join(DATA_ROOT, area, room))
    idx = core.voxel_indices(R["pts"], CFG["voxel"])
    a = np.c_[R["pts"][idx], R["rgb"][idx], R["label"][idx]].astype(np.float32)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, a)
    return a


t0 = time.time()
ROOMS = {}
for area in AREAS:
    if not cached(area) and not os.path.isdir(os.path.join(DATA_ROOT, area)):
        print("missing", area); continue
    for r in rooms_in(area):
        try:
            ROOMS[(area, r)] = cached_room(area, r)
        except Exception as e:
            print("skipped", area, r, type(e).__name__, e)
    open(os.path.join(CACHE_DIR, area, "_done"), "w").close()
    print(f"{area}: {sum(1 for k in ROOMS if k[0] == area)} rooms ({time.time()-t0:.0f}s)")

train_keys = [k for k in ROOMS if k[0] in TRAIN_AREAS]
val_keys = train_keys[::10]                       # every 10th training room is held back for validation
train_keys = [k for k in train_keys if k not in val_keys]
test_keys = [k for k in ROOMS if k[0] == TEST_AREA]
counts = np.bincount(np.concatenate([ROOMS[k][:, 6].astype(int) for k in train_keys]), minlength=NUM_CLASSES)
print(f"train rooms {len(train_keys)}, validation rooms {len(val_keys)}, test rooms {len(test_keys)}")
print("training points per class:", dict(zip(core.CLASSES, counts.tolist())))

# RandLA-Net: the 16 nearest neighbours of every point, found once per room (about a minute for all of S3DIS).
# Each training patch then just looks them up, instead of recomputing them at every step.
ROOM_NB = {}
if MODEL == "randlanet":
    t0 = time.time()
    for key, a in ROOMS.items():
        ROOM_NB[key] = cKDTree(a[:, :3]).query(a[:, :3], k=CFG["k_neighbors"], workers=-1)[1].astype(np.int32)
    print(f"neighbour lists for {len(ROOM_NB)} rooms in {time.time()-t0:.0f}s")

# %% [markdown]
# ## 5. Blocks: what the network actually sees
#
# A room is too big to feed in at once, so the network sees one **1.5 m × 1.5 m column** of the room at a time
# (floor to ceiling), sampled to 4,096 points. Each point gets 9 numbers:
# its position inside the block, its colour, and its position in the whole room (0 to 1), so the network knows whether
# a point is near the floor, the ceiling or the room edge. Training blocks are randomly rotated, scaled and jittered so
# the network does not memorise one orientation.

# %%
def block_features(pts_rgb, center_xy, room_min, room_max):
    xyz, rgb = pts_rgb[:, :3], pts_rgb[:, 3:6]
    local = np.c_[xyz[:, 0] - center_xy[0], xyz[:, 1] - center_xy[1], xyz[:, 2] - room_min[2]]
    norm = (xyz - room_min) / np.maximum(room_max - room_min, 1e-6)
    return np.c_[local, rgb, norm].astype(np.float32)


class BlockDataset(torch.utils.data.Dataset):
    def __init__(self, keys, length, train=True, seed=0):
        self.rooms = [ROOMS[k] for k in keys]
        n = np.array([len(r) for r in self.rooms], float)
        self.p = n / n.sum()
        self.mins = [r[:, :3].min(0) for r in self.rooms]
        self.maxs = [r[:, :3].max(0) for r in self.rooms]
        self.length, self.train, self.seed = length, train, seed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.train else self.seed + i)
        k = rng.choice(len(self.rooms), p=self.p)
        a, B, N = self.rooms[k], CFG["block"], CFG["num_points"]
        for _ in range(10):
            c = a[rng.integers(len(a)), :2]
            m = (np.abs(a[:, 0] - c[0]) <= B / 2) & (np.abs(a[:, 1] - c[1]) <= B / 2)
            if m.sum() >= N // 4:
                break
        idx = np.flatnonzero(m)
        sel = rng.choice(idx, N, replace=len(idx) < N)
        x = block_features(a[sel], c, self.mins[k], self.maxs[k])
        if self.train:
            augment(x, rng)
        return torch.from_numpy(x), torch.from_numpy(a[sel, 6].astype(np.int64))


def augment(x, rng):
    """Rotate about z, scale and jitter (in place), so the network does not memorise one orientation."""
    th = rng.uniform(0, 2 * np.pi); cs, sn = np.cos(th), np.sin(th)
    x[:, :2] = x[:, :2] @ np.array([[cs, -sn], [sn, cs]], np.float32).T
    x[:, :3] *= rng.uniform(0.9, 1.1)
    x[:, :3] += rng.normal(0, 0.005, (len(x), 3)).astype(np.float32)


def patch_neighbours(key, idx):
    """Level-0 neighbours of a patch, looked up from the room's precomputed lists and renumbered to the patch.
    A neighbour that falls outside the patch (only at its edge) is replaced by the point itself."""
    nb = ROOM_NB[key][idx]
    inv = np.full(len(ROOM_NB[key]), -1, np.int64); inv[idx] = np.arange(len(idx))
    local = inv[nb]
    rows = np.broadcast_to(np.arange(len(idx))[:, None], local.shape)
    return np.where(local < 0, rows, local)


class CropDataset(BlockDataset):
    """RandLA-Net input: the num_points points nearest to a random centre point (a large patch of the room),
    in random order. Random order matters: RandLA-Net downsamples by simply keeping the first part of the list."""

    def __init__(self, keys, *args, **kw):
        super().__init__(keys, *args, **kw)
        self.keys = list(keys)
        self.trees = [None] * len(self.rooms)          # built on first use, per worker

    def __getitem__(self, i):
        rng = np.random.default_rng(None if self.train else self.seed + i)
        k = rng.choice(len(self.rooms), p=self.p)
        a, N = self.rooms[k], CFG["num_points"]
        c = a[rng.integers(len(a)), :3]
        if len(a) <= N:
            idx = np.arange(len(a)); idx = np.r_[idx, rng.choice(idx, N - len(idx))]
        else:
            if self.trees[k] is None:
                self.trees[k] = cKDTree(a[:, :3])
            idx = self.trees[k].query(c, k=N)[1]
        idx = rng.permutation(idx)
        x = block_features(a[idx], c[:2], self.mins[k], self.maxs[k])
        if self.train:
            augment(x, rng)
        nb0 = patch_neighbours(self.keys[k], idx)
        return torch.from_numpy(x), torch.from_numpy(a[idx, 6].astype(np.int64)), torch.from_numpy(nb0)


SampleDataset = BlockDataset if MODEL == "pointnet2" else CropDataset


# %% [markdown]
# ## 6. The network: PointNet++ (written out in plain PyTorch)
#
# PointNet++ looks at a point cloud at several scales, like an image network with pooling layers:
#
# - **Set abstraction (going down):** pick a spread-out subset of points (*farthest point sampling*), gather the
#   neighbours within a radius of each (*ball query*), and summarise each neighbourhood with a small shared network and a
#   max. Four times, from 4,096 points down to 16, with the radius growing from 10 cm to 80 cm.
# - **Feature propagation (going up):** copy the coarse features back to the dense points by interpolating from the 3
#   nearest coarse points, combined with the features saved on the way down.
# - A final layer gives 13 class scores per point.

# %%
def square_distance(a, b):
    return (a.pow(2).sum(-1, keepdim=True) - 2 * a @ b.transpose(1, 2) + b.pow(2).sum(-1).unsqueeze(1)).clamp_min(0)


def index_points(points, idx):
    B = points.shape[0]
    batch = torch.arange(B, device=points.device).view(B, *([1] * (idx.dim() - 1))).expand_as(idx)
    return points[batch, idx]


def farthest_point_sample(xyz, npoint):
    B, N, _ = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long, device=xyz.device)
    dist = torch.full((B, N), 1e10, device=xyz.device)
    far = torch.randint(0, N, (B,), device=xyz.device)
    bidx = torch.arange(B, device=xyz.device)
    for i in range(npoint):
        centroids[:, i] = far
        d = ((xyz - xyz[bidx, far].unsqueeze(1)) ** 2).sum(-1)
        dist = torch.minimum(dist, d)
        far = dist.argmax(-1)
    return centroids


def ball_query(radius, nsample, xyz, new_xyz):
    N = xyz.shape[1]
    d = square_distance(new_xyz, xyz)
    idx = torch.arange(N, device=xyz.device).expand(d.shape).clone()
    idx[d > radius ** 2] = N
    idx = idx.sort(-1)[0][:, :, :nsample]
    first = idx[:, :, :1].expand_as(idx)
    idx = torch.where(idx == N, first, idx)
    return idx


class SetAbstraction(nn.Module):
    def __init__(self, npoint, radius, nsample, in_ch, mlp):
        super().__init__()
        self.npoint, self.radius, self.nsample = npoint, radius, nsample
        layers, c = [], in_ch + 3
        for out in mlp:
            layers += [nn.Conv2d(c, out, 1), nn.BatchNorm2d(out), nn.ReLU(inplace=True)]
            c = out
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz, feats):                     # xyz (B,N,3), feats (B,N,C)
        new_xyz = index_points(xyz, farthest_point_sample(xyz, self.npoint))
        idx = ball_query(self.radius, self.nsample, xyz, new_xyz)
        g_xyz = index_points(xyz, idx) - new_xyz.unsqueeze(2)
        g = torch.cat([g_xyz, index_points(feats, idx)], -1).permute(0, 3, 2, 1)   # (B, C+3, K, S)
        return new_xyz, self.mlp(g).max(2)[0].transpose(1, 2)                      # (B, S, C')


class FeaturePropagation(nn.Module):
    def __init__(self, in_ch, mlp):
        super().__init__()
        layers, c = [], in_ch
        for out in mlp:
            layers += [nn.Conv1d(c, out, 1), nn.BatchNorm1d(out), nn.ReLU(inplace=True)]
            c = out
        self.mlp = nn.Sequential(*layers)

    def forward(self, xyz1, xyz2, feats1, feats2):     # dense (xyz1, feats1) <- coarse (xyz2, feats2)
        d = square_distance(xyz1, xyz2)
        d, idx = d.sort(-1)
        d, idx = d[:, :, :3], idx[:, :, :3]
        w = 1.0 / (d + 1e-8); w = w / w.sum(-1, keepdim=True)
        interp = (index_points(feats2, idx) * w.unsqueeze(-1)).sum(2)
        x = interp if feats1 is None else torch.cat([feats1, interp], -1)
        return self.mlp(x.transpose(1, 2)).transpose(1, 2)


class PointNet2Seg(nn.Module):
    def __init__(self, num_classes, in_ch=9, num_points=4096):
        super().__init__()
        n = num_points
        self.sa1 = SetAbstraction(n // 4, 0.1, 32, in_ch, [32, 32, 64])
        self.sa2 = SetAbstraction(n // 16, 0.2, 32, 64, [64, 64, 128])
        self.sa3 = SetAbstraction(n // 64, 0.4, 32, 128, [128, 128, 256])
        self.sa4 = SetAbstraction(max(n // 256, 4), 0.8, 32, 256, [256, 256, 512])
        self.fp4 = FeaturePropagation(768, [256, 256])
        self.fp3 = FeaturePropagation(384, [256, 256])
        self.fp2 = FeaturePropagation(320, [256, 128])
        self.fp1 = FeaturePropagation(128 + in_ch, [128, 128, 128])
        self.head = nn.Sequential(nn.Conv1d(128, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
                                  nn.Dropout(0.5), nn.Conv1d(128, num_classes, 1))

    def forward(self, x):                              # x (B, N, 9)
        l0_xyz, l0 = x[..., :3], x
        l1_xyz, l1 = self.sa1(l0_xyz, l0)
        l2_xyz, l2 = self.sa2(l1_xyz, l1)
        l3_xyz, l3 = self.sa3(l2_xyz, l2)
        l4_xyz, l4 = self.sa4(l3_xyz, l3)
        l3 = self.fp4(l3_xyz, l4_xyz, l3, l4)
        l2 = self.fp3(l2_xyz, l3_xyz, l2, l3)
        l1 = self.fp2(l1_xyz, l2_xyz, l1, l2)
        l0 = self.fp1(l0_xyz, l1_xyz, l0, l1)
        return self.head(l0.transpose(1, 2))           # (B, classes, N)


# %% [markdown]
# ## 6b. The other network: RandLA-Net (also in plain PyTorch)
#
# RandLA-Net (Hu et al., CVPR 2020) was designed for large scenes. Three ideas make it fast enough to look at
# 40,960 points at once, ten times more than PointNet++ above:
#
# - **Random sampling instead of farthest point sampling.** The input arrives in random order, so keeping the first
#   quarter of the list *is* a random sample. It costs nothing, where farthest point sampling is the slowest part of
#   PointNet++.
# - **Local spatial encoding.** For every point and each of its 16 nearest neighbours, the network gets the two
#   positions, their difference and their distance, so it knows the exact shape of the neighbourhood.
# - **Attentive pooling.** Instead of a plain max over the neighbours, it learns a weight for each neighbour and takes
#   a weighted sum, so important neighbours count more.
#
# Each encoder layer applies this twice inside a residual block, then keeps a random quarter of the points
# (40,960 → 10,240 → 2,560 → 640 → 160 → 80). The decoder copies features back up level by level from the nearest
# coarser point. Neighbour lists are computed on the GPU inside the model, so it plugs into exactly the same training
# loop as PointNet++.

# %%
def knn(query, ref, k, chunk=1024):
    """Indices (B, Nq, k) of the k nearest `ref` points for every `query` point, in chunks to fit GPU memory."""
    out = []
    for s in range(0, query.shape[1], chunk):
        out.append(torch.cdist(query[:, s:s + chunk], ref).topk(k, dim=-1, largest=False)[1])
    return torch.cat(out, 1)


def gather_nb(feat, idx):
    """feat (B, C, N, 1), idx (B, M, K) -> neighbour features (B, C, M, K)."""
    B, C = feat.shape[:2]; M, K = idx.shape[1:]
    f = feat.squeeze(-1)
    return torch.gather(f, 2, idx.reshape(B, 1, M * K).expand(-1, C, -1)).reshape(B, C, M, K)


class MLP2d(nn.Module):
    def __init__(self, c_in, c_out, act=True):
        super().__init__()
        self.conv, self.bn, self.act = nn.Conv2d(c_in, c_out, 1, bias=False), nn.BatchNorm2d(c_out), act

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.leaky_relu(x, 0.2) if self.act else x


class AttentivePooling(nn.Module):
    def __init__(self, c_in, c_out):
        super().__init__()
        self.score = nn.Conv2d(c_in, c_in, 1, bias=False)
        self.mlp = MLP2d(c_in, c_out)

    def forward(self, f):                              # f (B, C, N, K)
        w = F.softmax(self.score(f), dim=3)           # one learned weight per neighbour and channel
        return self.mlp((f * w).sum(3, keepdim=True))  # (B, C_out, N, 1)


class LocalFeatureAggregation(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.pos1, self.att1 = MLP2d(10, d // 2), AttentivePooling(d, d // 2)
        self.pos2, self.att2 = MLP2d(d // 2, d // 2), AttentivePooling(d, d)

    def forward(self, xyz, feat, nidx):                # xyz (B,N,3), feat (B,d/2,N,1), nidx (B,N,K)
        nb = gather_nb(xyz.transpose(1, 2).unsqueeze(-1), nidx)          # (B,3,N,K)
        ctr = xyz.transpose(1, 2).unsqueeze(-1).expand_as(nb)
        rel = ctr - nb
        enc = torch.cat([rel.norm(dim=1, keepdim=True), rel, ctr, nb], 1)  # local spatial encoding, 10 channels
        f_xyz = self.pos1(enc)
        f = self.att1(torch.cat([gather_nb(feat, nidx), f_xyz], 1))
        f_xyz = self.pos2(f_xyz)
        return self.att2(torch.cat([gather_nb(f, nidx), f_xyz], 1))   # (B, d, N, 1)


class DilatedResidualBlock(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.mlp1 = MLP2d(d_in, d_out // 2)
        self.lfa = LocalFeatureAggregation(d_out)
        self.mlp2 = MLP2d(d_out, 2 * d_out, act=False)
        self.shortcut = MLP2d(d_in, 2 * d_out, act=False)

    def forward(self, feat, xyz, nidx):
        f = self.mlp2(self.lfa(xyz, self.mlp1(feat), nidx))
        return F.leaky_relu(f + self.shortcut(feat), 0.2)


class RandLANet(nn.Module):
    def __init__(self, num_classes, in_ch=9, d_out=(16, 64, 128, 256, 512), ratios=(4, 4, 4, 4, 2), k=16):
        super().__init__()
        self.k, self.ratios = k, list(ratios)
        self.fc0 = nn.Linear(in_ch, 8); self.bn0 = nn.BatchNorm1d(8)
        self.encoder, c, skips = nn.ModuleList(), 8, []
        for d in d_out:
            self.encoder.append(DilatedResidualBlock(c, d)); c = 2 * d; skips.append(c)
        self.mid = MLP2d(c, c)
        dec_skip = [skips[0]] + skips[:-1]                    # channels of the skip connection at each decoder level
        self.decoder = nn.ModuleList()
        for s in reversed(dec_skip):
            self.decoder.append(MLP2d(c + s, s)); c = s
        self.head = nn.Sequential(MLP2d(c, 64), MLP2d(64, 32), nn.Dropout(0.5), nn.Conv2d(32, num_classes, 1))

    def forward(self, x, nb0=None):                   # x (B, N, 9), points in random order
        with torch.no_grad():                         # neighbour lists for every level (level 0 can be given)
            xyz, nidx, pool, up = [x[..., :3].contiguous()], [], [], []
            for i, r in enumerate(self.ratios):
                p = xyz[-1]; n_next = max(p.shape[1] // r, 1)
                nb = nb0 if (i == 0 and nb0 is not None) else knn(p, p, min(self.k, p.shape[1]))
                nidx.append(nb); pool.append(nb[:, :n_next])        # first n_next points = the random sample
                xyz.append(p[:, :n_next])
                up.append(knn(p, xyz[-1], 1))                       # each point -> nearest point one level down
        f = F.leaky_relu(self.bn0(self.fc0(x).transpose(1, 2)), 0.2).unsqueeze(-1)   # (B, 8, N, 1)
        skips = []
        for i, block in enumerate(self.encoder):
            f = block(f, xyz[i], nidx[i])
            if i == 0:
                skips.append(f)
            f = gather_nb(f, pool[i]).max(3, keepdim=True)[0]        # random sampling + max over neighbours
            skips.append(f)
        f = self.mid(skips[-1])
        for j, dec in enumerate(self.decoder):
            f = gather_nb(f, up[-j - 1])                             # nearest-neighbour upsampling
            f = dec(torch.cat([skips[-j - 2], f], 1))
        return self.head(f).squeeze(-1)                # (B, classes, N)


if MODEL == "pointnet2":
    model = PointNet2Seg(NUM_CLASSES, num_points=CFG["num_points"]).to(DEVICE)
else:
    model = RandLANet(NUM_CLASSES, d_out=CFG["d_out"], ratios=CFG["ratios"], k=CFG["k_neighbors"]).to(DEVICE)
print(f"{MODEL}: {sum(p.numel() for p in model.parameters())/1e6:.2f} M parameters")
with torch.no_grad():
    model.eval()
    print("output shape check:", model(torch.rand(2, CFG["num_points"], 9, device=DEVICE)).shape)
    model.train()

# %% [markdown]
# ## 7. Train (resumes automatically after a disconnect)
#
# Rare classes (doors, windows, columns) get a higher weight in the loss, otherwise the network would learn to ignore
# them. After every epoch the model is scored on the held-back validation rooms and saved to Drive: `last.pt` always,
# `best.pt` when validation mIoU improves.

# %%
def miou_from_cm(cm):
    tp = np.diag(cm); denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = tp / denom
    return np.nanmean(iou[cm.sum(1) > 0]), iou


freq = counts / max(counts.sum(), 1)
class_w = torch.tensor(np.where(freq > 0, 1.0 / np.sqrt(freq + 1e-6), 0.0), dtype=torch.float32)
class_w = (class_w / class_w[class_w > 0].mean()).to(DEVICE)

train_dl = torch.utils.data.DataLoader(SampleDataset(train_keys, CFG["steps_per_epoch"] * CFG["batch"], True),
                                       batch_size=CFG["batch"], num_workers=CFG["workers"], drop_last=True,
                                       persistent_workers=CFG["workers"] > 0)
val_dl = torch.utils.data.DataLoader(SampleDataset(val_keys, CFG["val_blocks"], False, seed=123),
                                     batch_size=CFG["batch"], num_workers=CFG["workers"])

opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
if MODEL == "pointnet2":   # cosine decay
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * e / CFG["epochs"])) * 0.99 + 0.01)
else:                      # RandLA-Net paper: x0.95 per epoch
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, CFG["lr_decay"])
# Mixed precision (16-bit maths on the GPU's fast cores) for RandLA-Net only; PointNet++ runs exactly as before
USE_AMP = DEVICE == "cuda" and MODEL == "randlanet"
scaler = torch.amp.GradScaler("cuda", enabled=USE_AMP)
LAST, BEST = os.path.join(CKPT_DIR, "last.pt"), os.path.join(CKPT_DIR, "best.pt")
start_epoch, best_miou, history = 0, -1.0, []
if os.path.exists(LAST):
    ck = torch.load(LAST, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    start_epoch, best_miou, history = ck["epoch"] + 1, ck["best_miou"], ck["history"]
    print(f"Resuming from epoch {start_epoch} (best validation mIoU so far {best_miou:.3f})")

for epoch in range(start_epoch, CFG["epochs"]):
    t0 = time.time(); model.train(); losses = []
    for step, batch in enumerate(train_dl):
        x, y = batch[0].to(DEVICE, non_blocking=True), batch[1].to(DEVICE, non_blocking=True)
        extra = {"nb0": batch[2].to(DEVICE, non_blocking=True)} if len(batch) > 2 else {}
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
            loss = F.cross_entropy(model(x, **extra), y, weight=class_w)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        losses.append(loss.item())
        if epoch == start_epoch and step in (19, 99):
            print(f"  speed check: {(time.time()-t0)/(step+1):.2f} s per step "
                  f"-> about {(time.time()-t0)/(step+1)*CFG['steps_per_epoch']/60:.0f} min per epoch")
    sched.step()
    model.eval(); cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    with torch.no_grad():
        for batch in val_dl:
            x, y = batch[0], batch[1]
            extra = {"nb0": batch[2].to(DEVICE)} if len(batch) > 2 else {}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
                pred = model(x.to(DEVICE), **extra).argmax(1).cpu().numpy().ravel()
            cm += np.bincount(y.numpy().ravel() * NUM_CLASSES + pred, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, -1)
    miou, _ = miou_from_cm(cm)
    history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_mIoU": float(miou),
                    "val_acc": float(np.trace(cm) / cm.sum()), "lr": opt.param_groups[0]["lr"], "sec": time.time() - t0})
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
             "best_miou": max(best_miou, miou), "history": history, "cfg": CFG}
    torch.save(state, LAST + ".tmp"); os.replace(LAST + ".tmp", LAST)
    if miou > best_miou:
        best_miou = miou
        torch.save({"model": model.state_dict(), "epoch": epoch, "val_mIoU": miou, "cfg": CFG}, BEST)
    print(f"epoch {epoch+1}/{CFG['epochs']}  loss {history[-1]['loss']:.3f}  val mIoU {miou:.3f}  "
          f"acc {history[-1]['val_acc']:.3f}  ({history[-1]['sec']:.0f}s){'  *best*' if miou >= best_miou else ''}")

pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, "training_history.csv"), index=False)
if history:
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    ax[0].plot(h["epoch"] + 1, h["loss"]); ax[0].set_title("training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(h["epoch"] + 1, h["val_mIoU"]); ax[1].set_title("validation mIoU (held-back training rooms)"); ax[1].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "training_curves.png"), dpi=130)
    plt.show() if SHOW else plt.close("all")

# %% [markdown]
# ## 8. Predict every point in Area 5
#
# PointNet++: overlapping blocks (every 0.75 m) cover each room. RandLA-Net: patches of 40,960 points are centred on
# the least-predicted points until every point has been predicted at least twice. Either way the class probabilities
# of every point are averaged. Scores below are the **standard S3DIS numbers**: overall accuracy and mIoU over all
# 13 classes, pooled over every point in Area 5, so they can be compared with published papers.

# %%
@torch.no_grad()
def predict_room(model, a, key=None):
    pts, N, B, S = a[:, :3], CFG["num_points"], CFG["block"], CFG["infer_stride"]
    lo, hi = pts.min(0), pts.max(0)
    probs = np.zeros((len(a), NUM_CLASSES), np.float32); seen = np.zeros(len(a), np.int32)
    xs = np.arange(lo[0], max(hi[0] - B, lo[0]) + S, S) + B / 2
    ys = np.arange(lo[1], max(hi[1] - B, lo[1]) + S, S) + B / 2
    rng = np.random.default_rng(0)
    batch_x, batch_i = [], []

    def flush():
        if not batch_x:
            return
        p = F.softmax(model(torch.from_numpy(np.stack(batch_x)).to(DEVICE)), 1).cpu().numpy()   # (b, C, N)
        for k, ii in enumerate(batch_i):
            np.add.at(probs, ii, p[k].T); np.add.at(seen, ii, 1)
        batch_x.clear(); batch_i.clear()

    for cx in xs:
        for cy in ys:
            idx = np.flatnonzero((np.abs(pts[:, 0] - cx) <= B / 2) & (np.abs(pts[:, 1] - cy) <= B / 2))
            if len(idx) < 10:
                continue
            idx = rng.permutation(idx)
            for s in range(0, len(idx), N):
                chunk = idx[s:s + N]
                if len(chunk) < N:
                    chunk = np.r_[chunk, rng.choice(idx, N - len(chunk))]
                batch_x.append(block_features(a[chunk], (cx, cy), lo, hi)); batch_i.append(chunk)
                if len(batch_x) == CFG["infer_batch"]:
                    flush()
    flush()
    miss = seen == 0
    if miss.any():                                     # rare: points no block reached -> copy nearest predicted point
        _, nn_ = cKDTree(pts[~miss]).query(pts[miss])
        probs[miss] = probs[~miss][nn_]; seen[miss] = seen[~miss][nn_]
    return probs / seen[:, None]


@torch.no_grad()
def predict_room_crops(model, a, key):
    """RandLA-Net: centre each patch on a point that has been predicted the fewest times, until all are covered."""
    pts, N = a[:, :3], CFG["num_points"]
    lo, hi = pts.min(0), pts.max(0)
    tree = cKDTree(pts) if len(a) > N else None
    probs = np.zeros((len(a), NUM_CLASSES), np.float32); seen = np.zeros(len(a), np.int32)
    rng = np.random.default_rng(0)
    batch_x, batch_i = [], []

    def flush():
        if not batch_x:
            return
        nb0 = torch.from_numpy(np.stack([patch_neighbours(key, ii) for ii in batch_i])).to(DEVICE)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=USE_AMP):
            logits = model(torch.from_numpy(np.stack(batch_x)).to(DEVICE), nb0=nb0)
        p = F.softmax(logits.float(), 1).cpu().numpy()
        for k, ii in enumerate(batch_i):
            np.add.at(probs, ii, p[k].T)
        batch_x.clear(); batch_i.clear()

    while seen.min() < CFG["infer_cover"]:
        c = pts[rng.choice(np.flatnonzero(seen == seen.min()))]
        if tree is None:
            idx = np.r_[np.arange(len(a)), rng.choice(len(a), N - len(a))]
        else:
            idx = tree.query(c, k=N)[1]
        idx = rng.permutation(idx)
        np.add.at(seen, idx, 1)
        batch_x.append(block_features(a[idx], c[:2], lo, hi)); batch_i.append(idx)
        if len(batch_x) == CFG["infer_batch"]:
            flush()
    flush()
    return probs / seen[:, None]


predict_fn = predict_room if MODEL == "pointnet2" else predict_room_crops
ck = torch.load(BEST, map_location=DEVICE, weights_only=False)
model.load_state_dict(ck["model"]); model.eval()
print(f"Using best model from epoch {ck['epoch']+1} (validation mIoU {ck['val_mIoU']:.3f})")

PRED_DIR = os.path.join(OUT_DIR, "pred_Area_5"); os.makedirs(PRED_DIR, exist_ok=True)
CM13 = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
t0 = time.time()
for k, key in enumerate(test_keys):
    a = ROOMS[key]; f = os.path.join(PRED_DIR, f"{key[1]}.npz")
    if os.path.exists(f):
        probs = np.load(f)["probs"].astype(np.float32)
    else:
        probs = predict_fn(model, a, key)
        np.savez_compressed(f, probs=probs.astype(np.float16))
    CM13 += np.bincount(a[:, 6].astype(int) * NUM_CLASSES + probs.argmax(1), minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, -1)
    if (k + 1) % 10 == 0 or k + 1 == len(test_keys):
        print(f"  {k+1}/{len(test_keys)} rooms ({time.time()-t0:.0f}s)")

miou13, iou13 = miou_from_cm(CM13)
oa13 = np.trace(CM13) / CM13.sum()
STD = pd.DataFrame({"IoU": iou13}, index=core.CLASSES).round(3)
STD.to_csv(os.path.join(OUT_DIR, "area5_network_13class_iou.csv"))
print(f"\nArea 5, {MODEL} only (13 classes): overall accuracy {oa13:.3f}, mIoU {miou13:.3f}")
print(STD.T.to_string())

# %% [markdown]
# ## 9. Baseline vs network vs hybrid, room by room
#
# For a fair comparison all three are scored on exactly the same points (the stage-1 cleaned points of each room) and
# with the stage-1 classes: floor, ceiling, wall, door, window, other.
#
# **The hybrid:**
# - floor and ceiling heights from the points the network calls floor and ceiling;
# - walls fitted only to points the network calls wall (everything else is hidden from the wall finder);
# - doors and windows from clusters of points the network calls door or window, next to a wall: this is how closed
#   doors get found; stage-1 gaps are kept where the network found nothing;
# - points in the wall band that the network is confident are furniture or wall-mounted objects are labelled *other*.
#   This only changes the scores, not the IFC model.

# %%
NON_STRUCT = [core.CLS2ID[c] for c in ["table", "chair", "sofa", "bookcase", "board", "clutter"]]
TO_EVAL = np.array([core.EVAL.index(c) if c in core.EVAL else core.EVAL.index("other") for c in core.CLASSES])


def find_walls_hybrid(C, zf, zc, is_wall):
    """Stage-1 wall finder, but only network-'wall' points are offered as candidates. Other points get a vertical
    normal in a copy of the data, so the stage-1 code skips them; nothing else changes."""
    C2 = dict(C); nrm = C["normals"].copy(); nrm[~is_wall] = [0.0, 0.0, 1.0]; C2["normals"] = nrm
    return core.find_walls(C2, P, zf, zc)


def network_openings(w, C, lab, zf, zc):
    pts = C["pts"]; dist = core.signed_dist(w, pts); s = pts @ w["u"]; z = pts[:, 2]
    near = (np.abs(dist) < 0.35) & (s > w["s0"] - 0.1) & (s < w["s1"] + 0.1)
    out = []
    for kind in ("door", "window"):
        m = near & (lab == core.CLS2ID[kind])
        if m.sum() < 30:
            continue
        q = np.c_[s[m], z[m], np.zeros(m.sum())]
        cl = np.asarray(o3d.geometry.PointCloud(o3d.utility.Vector3dVector(q)).cluster_dbscan(eps=0.15, min_points=10))
        for c in range(cl.max() + 1):
            sc, zcl = s[m][cl == c], z[m][cl == c]
            if len(sc) < 30:
                continue
            S0, S1 = np.percentile(sc, [2, 98]); Z0, Z1 = np.percentile(zcl, [2, 98])
            if kind == "door" and Z0 - zf < 0.30:
                Z0 = zf                                # doors reach the floor
            wd, ht = S1 - S0, Z1 - Z0
            if wd < 0.4 or ht < 0.4 or (kind == "door" and ht < 1.2):
                continue
            out.append({"kind": kind, "s0": float(S0), "s1": float(S1), "z0": float(Z0), "z1": float(Z1),
                        "w": float(wd), "h": float(ht), "front_cov": 0.0, "seen_through": 0, "source": "network"})
    return out


def overlaps(a, b):
    ds = min(a["s1"], b["s1"]) - max(a["s0"], b["s0"]); dz = min(a["z1"], b["z1"]) - max(a["z0"], b["z0"])
    return ds > 0 and dz > 0 and ds * dz > 0.2 * min(a["w"] * a["h"], b["w"] * b["h"])


def evaluate_room(area, room, export=True):
    R = core.load_room(os.path.join(DATA_ROOT, area, room))
    C = core.clean_room(R, P)
    a = ROOMS[(area, room)]
    probs = np.load(os.path.join(PRED_DIR, f"{room}.npz"))["probs"].astype(np.float32)
    _, nn_ = cKDTree(a[:, :3]).query(C["pts"])          # network prediction for each stage-1 point
    pr = probs[nn_]; lab = pr.argmax(1)
    gt = core.gt_eval_labels(C); gts = core.gt_openings(R)
    row = {"room": room}

    # 1) baseline: stage 1 exactly as frozen
    zf, zc, hz = core.find_floor_ceiling(C, P)
    multi, _, _ = core.multilevel_check(C, zf, zc, hz, P)
    walls_b, _ = core.find_walls(C, P, zf, zc)
    for w in walls_b:
        w["openings"], _, _ = core.find_openings(w, C, P, zf, zc)
    pred_b = core.predict_points(C, walls_b, zf, zc, hz, P)
    ot_b, fp_b = core.match_openings(walls_b, gts, P)

    # 2) network only
    pred_n = TO_EVAL[lab]

    # 3) hybrid
    fl = hz & (lab == core.CLS2ID["floor"]); ce = hz & (lab == core.CLS2ID["ceiling"])
    zf_h = float(np.median(C["pts"][fl, 2])) if fl.sum() > 100 else zf
    zc_h = float(np.median(C["pts"][ce, 2])) if ce.sum() > 100 else zc
    walls_h, _ = find_walls_hybrid(C, zf_h, zc_h, lab == core.CLS2ID["wall"])
    for w in walls_h:
        geo, _, _ = core.find_openings(w, C, P, zf_h, zc_h)
        net = network_openings(w, C, lab, zf_h, zc_h)
        w["openings"] = net + [o for o in geo if not any(overlaps(o, n) for n in net)]
    pred_h = core.predict_points(C, walls_h, zf_h, zc_h, hz, P)
    furniture = pr[:, NON_STRUCT].sum(1) > 0.7
    pred_h[(pred_h == core.EVAL.index("wall")) & furniture] = core.EVAL.index("other")
    ot_h, fp_h = core.match_openings(walls_h, gts, P)

    for name, pred in [("base", pred_b), ("net", pred_n), ("hyb", pred_h)]:
        _, sc = core.scores(gt, pred)
        for c in ["floor", "ceiling", "wall", "door", "window"]:
            row[f"{name}_{c}"] = sc.loc[c, "IoU"]
    row.update(multilevel=multi, walls_gt=sum(n.startswith("wall_") for n in C["inst_names"]),
               walls_base=len(walls_b), walls_hyb=len(walls_h), openings_gt=len(ot_b),
               found_base=int(ot_b["found"].sum()) if len(ot_b) else 0, false_base=len(fp_b),
               found_hyb=int(ot_h["found"].sum()) if len(ot_h) else 0, false_hyb=len(fp_h))
    if export:
        d = os.path.join(OUT_DIR, "ifc_hybrid"); os.makedirs(d, exist_ok=True)
        core.export_ifc(walls_h, zf_h, zc_h, C, pred_h, os.path.join(d, f"{area}_{room}_hybrid.ifc"), f"{area} {room} (hybrid)")
    return row, (gt, pred_b, pred_n, pred_h)


rows, pooled = [], {m: np.zeros((len(core.EVAL), len(core.EVAL)), np.int64) for m in ("base", "net", "hyb")}
t0 = time.time()
for k, (area, room) in enumerate(test_keys):
    try:
        row, (gt, pb, pn, ph) = evaluate_room(area, room)
        rows.append(row)
        if not row["multilevel"]:
            for m, pred in zip(("base", "net", "hyb"), (pb, pn, ph)):
                pooled[m] += core.scores(gt, pred)[0]
    except Exception as e:
        rows.append({"room": room, "error": f"{type(e).__name__}: {e}"})
    r = rows[-1]
    print(f"[{k+1}/{len(test_keys)}] {room}: " + (r.get("error") or
          f"wall IoU base {r['base_wall']:.2f} / net {r['net_wall']:.2f} / hybrid {r['hyb_wall']:.2f}, "
          f"doors+windows found {r['found_base']} -> {r['found_hyb']} of {r['openings_gt']}"))
CMP = pd.DataFrame(rows)
CMP.to_csv(os.path.join(OUT_DIR, "area5_comparison_by_room.csv"), index=False)
print(f"done in {time.time()-t0:.0f}s")

# %% [markdown]
# ## 10. Results

# %%
ok = CMP[CMP.get("error").isna()] if "error" in CMP else CMP
flagged = ok[ok["multilevel"] == True]["room"].tolist()
ok = ok[ok["multilevel"] == False]
summary = pd.DataFrame({
    label: [ok[f"{m}_{c}"].mean() for c in ["floor", "ceiling", "wall", "door", "window"]]
    for m, label in [("base", "Baseline (geometry)"), ("net", "Network only"), ("hyb", "Hybrid")]
}, index=["floor", "ceiling", "wall", "door", "window"]).T.round(3)
pooled_rows = {}
for m, label in [("base", "Baseline (geometry)"), ("net", "Network only"), ("hyb", "Hybrid")]:
    cm = pooled[m]; tp = np.diag(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        pooled_rows[label] = (tp / (cm.sum(0) + cm.sum(1) - tp))[:5]
pooled_df = pd.DataFrame(pooled_rows, index=core.EVAL[:5]).T.round(3)
openings = pd.DataFrame({
    "doors+windows in GT": [ok["openings_gt"].sum()] * 2,
    "found": [ok["found_base"].sum(), ok["found_hyb"].sum()],
    "false detections": [ok["false_base"].sum(), ok["false_hyb"].sum()],
}, index=["Baseline (geometry)", "Hybrid"])

print(f"Area 5: {len(ok)} rooms scored, flagged REVIEW (multi-level): {flagged or 'none'}\n")
print("Mean IoU per room:\n" + summary.to_string() + "\n")
print("IoU pooled over all points:\n" + pooled_df.to_string() + "\n")
print("Doors and windows:\n" + openings.to_string())
summary.to_csv(os.path.join(OUT_DIR, "area5_summary_mean_per_room.csv"))
pooled_df.to_csv(os.path.join(OUT_DIR, "area5_summary_pooled.csv"))
openings.to_csv(os.path.join(OUT_DIR, "area5_openings.csv"))

fig, ax = plt.subplots(figsize=(9, 4))
xx = np.arange(5); wbar = 0.27
for i, (label, col) in enumerate(zip(summary.index, ["#8c8c8c", "#3d8fd1", "#e3a33b"])):
    ax.bar(xx + (i - 1) * wbar, summary.loc[label].values, wbar, label=label, color=col)
ax.set_xticks(xx, summary.columns); ax.set_ylim(0, 1); ax.set_ylabel("IoU (mean per room)")
ax.set_title("S3DIS Area 5 (held-out): geometry vs network vs hybrid"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(OUT_DIR, "area5_comparison.png"), dpi=150)
plt.show() if SHOW else plt.close("all")

# %% [markdown]
# ### Hybrid IFC models
# Rooms where the hybrid found the most doors and windows. Doors are red, windows blue.

# %%
best_rooms = ok.sort_values(["found_hyb", "hyb_wall"], ascending=False)["room"].head(3).tolist()
for r in best_rooms:
    f = os.path.join(OUT_DIR, "ifc_hybrid", f"{TEST_AREA}_{r}_hybrid.ifc")
    core.render_ifc(core.ifcopenshell.open(f), os.path.join(OUT_DIR, f"ifc_hybrid_{r}.png"))
    plt.title(f"{r} (hybrid)")
    plt.show() if SHOW else plt.close("all")
print("Saved to", OUT_DIR)

# %% [markdown]
# ## 11. Compare the two networks
#
# Reads the saved results of both models from your Drive. It shows both once you have run this notebook with
# `MODEL = "pointnet2"` and with `MODEL = "randlanet"`. Same rooms, same points, same geometry, only the network differs.

# %%
DIRS = {"PointNet++": os.path.join(DRIVE, "outputs_stage2"), "RandLA-Net": os.path.join(DRIVE, "outputs_stage2_randlanet")}
have = {k: d for k, d in DIRS.items() if os.path.exists(os.path.join(d, "area5_summary_mean_per_room.csv"))}
if len(have) < 2:
    print("Only results for", list(have) or "no model", "so far. Run the notebook with the other MODEL to compare.")
else:
    std = pd.DataFrame({k: pd.read_csv(os.path.join(d, "area5_network_13class_iou.csv"), index_col=0)["IoU"] for k, d in have.items()}).T
    std.insert(0, "mIoU (13 classes)", std.mean(1))
    rows = {}
    for k, d in have.items():
        mean = pd.read_csv(os.path.join(d, "area5_summary_mean_per_room.csv"), index_col=0)
        if "Baseline (geometry)" not in rows:
            rows["Geometry only"] = mean.loc["Baseline (geometry)"]
        rows[f"{k} only"] = mean.loc["Network only"]
        rows[f"{k} + geometry (hybrid)"] = mean.loc["Hybrid"]
    both = pd.DataFrame(rows).T.round(3)
    opens = pd.concat({k: pd.read_csv(os.path.join(d, "area5_openings.csv"), index_col=0) for k, d in have.items()})
    print("Standard S3DIS scores, Area 5 (network only, pooled):\n" + std.round(3).to_string() + "\n")
    print("Mean IoU per room, Area 5:\n" + both.to_string() + "\n")
    print("Doors and windows as model elements:\n" + opens.to_string())
    CMP_DIR = os.path.join(DRIVE, "outputs_compare"); os.makedirs(CMP_DIR, exist_ok=True)
    std.round(3).to_csv(os.path.join(CMP_DIR, "area5_13class_both_networks.csv"))
    both.to_csv(os.path.join(CMP_DIR, "area5_mean_per_room_all_methods.csv"))
    fig, ax = plt.subplots(figsize=(10, 4.2))
    cols = ["#8c8c8c", "#9cc3e6", "#3d8fd1", "#f2c98a", "#e3a33b"]
    xx = np.arange(5); wb = 0.8 / len(both)
    for i, (label, col) in enumerate(zip(both.index, cols)):
        ax.bar(xx + (i - (len(both) - 1) / 2) * wb, both.loc[label].values, wb, label=label, color=col)
    ax.set_xticks(xx, both.columns); ax.set_ylim(0, 1); ax.set_ylabel("IoU (mean per room)")
    ax.set_title("S3DIS Area 5: geometry vs PointNet++ vs RandLA-Net, alone and as hybrids"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(CMP_DIR, "area5_all_methods.png"), dpi=150)
    plt.show() if SHOW else plt.close("all")

# %% [markdown]
# ## 12. Notes for the README
#
# - Report the **standard 13-class** numbers (section 8) to compare with papers, and the **baseline vs hybrid** table
#   (section 10) as your own contribution.
# - Area 5 was not used for any choice: the stage-1 settings were frozen beforehand and the network was selected on
#   held-back training rooms.
# - Both networks are trained for 2–3 hours on a free GPU. Published models train much longer and use stronger
#   architectures, so expect lower 13-class numbers than state-of-the-art papers.
