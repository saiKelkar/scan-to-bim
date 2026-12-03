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
# This notebook trains a point-cloud segmentation network (**PointNet++**) and tests three things on Area 5:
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
# `epochs × steps_per_epoch × batch` = how many 1.5 m blocks the network sees in training. With the defaults that is
# 30 × 500 × 16 = 240,000 blocks, about 2 hours on a T4.

# %%
DRIVE = "/content/drive/MyDrive/S3DIS" if IN_COLAB else os.environ.get("S2_WORK", "s2_work")
CACHE_DIR = os.path.join(DRIVE, "cache_4cm")       # downsampled rooms (.npy), made once (same folder as above)
CKPT_DIR = os.path.join(DRIVE, "stage2_checkpoints")
OUT_DIR = os.path.join(DRIVE, "outputs_stage2")
for d in (CACHE_DIR, CKPT_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

TRAIN_AREAS = ["Area_1", "Area_2", "Area_3", "Area_4", "Area_6"]
TEST_AREA = "Area_5"
NUM_CLASSES = len(core.CLASSES)

CFG = dict(
    voxel=0.04,            # one point per 4 cm cube for the network
    block=1.5,             # network looks at 1.5 m x 1.5 m columns of the room
    num_points=4096,       # points per block
    batch=16, epochs=30, steps_per_epoch=500,
    lr=1e-3, weight_decay=1e-4,
    val_blocks=400,        # validation blocks from held-back training rooms
    workers=2, seed=0,
    infer_stride=0.75,     # overlapping blocks at test time; every point is predicted several times and averaged
    infer_batch=16,
)
if os.environ.get("S2_QUICK"):   # tiny settings used only to test this notebook on a CPU
    CFG.update(voxel=0.06, num_points=1024, batch=2, epochs=2, steps_per_epoch=3, val_blocks=4, workers=0, infer_batch=4)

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
        if self.train:                               # augmentation: rotate about z, scale, jitter
            th = rng.uniform(0, 2 * np.pi); cs, sn = np.cos(th), np.sin(th)
            x[:, :2] = x[:, :2] @ np.array([[cs, -sn], [sn, cs]], np.float32).T
            x[:, :3] *= rng.uniform(0.9, 1.1)
            x[:, :3] += rng.normal(0, 0.005, (N, 3)).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(a[sel, 6].astype(np.int64))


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


model = PointNet2Seg(NUM_CLASSES, num_points=CFG["num_points"]).to(DEVICE)
print(f"PointNet++: {sum(p.numel() for p in model.parameters())/1e6:.2f} M parameters")
with torch.no_grad():
    print("output shape check:", model(torch.zeros(2, CFG["num_points"], 9, device=DEVICE)).shape)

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

train_dl = torch.utils.data.DataLoader(BlockDataset(train_keys, CFG["steps_per_epoch"] * CFG["batch"], True),
                                       batch_size=CFG["batch"], num_workers=CFG["workers"], drop_last=True,
                                       persistent_workers=CFG["workers"] > 0)
val_dl = torch.utils.data.DataLoader(BlockDataset(val_keys, CFG["val_blocks"], False, seed=123),
                                     batch_size=CFG["batch"], num_workers=CFG["workers"])

opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: 0.5 * (1 + math.cos(math.pi * e / CFG["epochs"])) * 0.99 + 0.01)
LAST, BEST = os.path.join(CKPT_DIR, "last.pt"), os.path.join(CKPT_DIR, "best.pt")
start_epoch, best_miou, history = 0, -1.0, []
if os.path.exists(LAST):
    ck = torch.load(LAST, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
    start_epoch, best_miou, history = ck["epoch"] + 1, ck["best_miou"], ck["history"]
    print(f"Resuming from epoch {start_epoch} (best validation mIoU so far {best_miou:.3f})")

for epoch in range(start_epoch, CFG["epochs"]):
    t0 = time.time(); model.train(); losses = []
    for x, y in train_dl:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        loss = F.cross_entropy(model(x), y, weight=class_w)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(loss.item())
    sched.step()
    model.eval(); cm = np.zeros((NUM_CLASSES, NUM_CLASSES), np.int64)
    with torch.no_grad():
        for x, y in val_dl:
            pred = model(x.to(DEVICE)).argmax(1).cpu().numpy().ravel()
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
# Overlapping blocks (every 0.75 m) cover each room; every point is predicted several times and the class
# probabilities are averaged. Scores below are the **standard S3DIS numbers**: overall accuracy and mIoU over all
# 13 classes, pooled over every point in Area 5, so they can be compared with published papers.

# %%
@torch.no_grad()
def predict_room(model, a):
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
        probs = predict_room(model, a)
        np.savez_compressed(f, probs=probs.astype(np.float16))
    CM13 += np.bincount(a[:, 6].astype(int) * NUM_CLASSES + probs.argmax(1), minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, -1)
    if (k + 1) % 10 == 0 or k + 1 == len(test_keys):
        print(f"  {k+1}/{len(test_keys)} rooms ({time.time()-t0:.0f}s)")

miou13, iou13 = miou_from_cm(CM13)
oa13 = np.trace(CM13) / CM13.sum()
STD = pd.DataFrame({"IoU": iou13}, index=core.CLASSES).round(3)
STD.to_csv(os.path.join(OUT_DIR, "area5_network_13class_iou.csv"))
print(f"\nArea 5, network only (13 classes): overall accuracy {oa13:.3f}, mIoU {miou13:.3f}")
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
# ## 11. Notes for the README
#
# - Report the **standard 13-class** numbers (section 8) to compare with papers, and the **baseline vs hybrid** table
#   (section 10) as your own contribution.
# - Area 5 was not used for any choice: the stage-1 settings were frozen beforehand and the network was selected on
#   held-back training rooms.
# - This PointNet++ is trained for about 2 hours on a free GPU. Published models train much longer and use stronger
#   architectures, so expect lower 13-class numbers than state-of-the-art papers.
