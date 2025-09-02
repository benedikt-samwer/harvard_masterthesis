import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import re
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    confusion_matrix
)
from tqdm.auto import tqdm
import torchio as tio

# ------------------ CONFIG ------------------
SEED = 42
TRAIN_FRAC = 0.60          # 60/40 split at the PATIENT level for pre-dx cases
VAL_FRAC_OF_TRAIN = 0.15   # 15% of TRAIN -> validation for early stopping
BATCH_SIZE = 4
EPOCHS = 100
PATIENCE = 10
LR_MAX = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 8
LABEL_SMOOTH = 0.0
MIXUP_ALPHA = 0.2

# Paths (edit only if needed)
PRE_DX_DIRS = [
    "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/pre_dx",
    "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/pre_dx_new",
]

# Use ONLY patient IDs that appear in these txts:
PRE_DX_TXTS_OLD = [
    "/home/benedikt/Bens_IRP/txt_files/selected_predx_uids_3_to_24.txt"
]
PRE_DX_TXTS_NEW = [
    "/home/benedikt/Bens_IRP/txt_files/new_predx_ids_over_90days.txt"
]

# Controls eligible for train/test (file paths listed inside)
CONTROL_TXT = "/home/benedikt/Bens_IRP/txt_files/control_txt/selected_not_in_first1000.txt"

# Checkpoints
PRETRAINED_MODEL = "/home/benedikt/Bens_IRP/train/final_models/3d_resnet_all_new_controls_2_II.pth"
NEW_MODEL_OUT    = "/home/benedikt/Bens_IRP/train/final_models/3d_resnet_pre_dx_finetuned.pth"

# -------------------------------------------------------------
# Reproducibility
# -------------------------------------------------------------
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(SEED)

# -------------------------------------------------------------
# ID parsing & dataset utilities
# -------------------------------------------------------------
ID_PREFIX_RE = re.compile(r"(?i)case__+")  # 'case' or 'Case' followed by 2+ underscores
TRAILING_SLICE_RE = re.compile(r"_(\d+)$")


def extract_predx_pid(p: Path) -> str | None:
    """Extract patient ID from 'Case__/case__' style filenames.
    Works with two or three underscores before the ID, and trims the trailing '_<digits>'.
    Examples:
      case___GnjsW8IBOYel3g7_15275.npy -> GnjsW8IBOYel3g7
      Case__DFC0C173AC8_ACCAEEC1DED_15880.npy -> DFC0C173AC8_ACCAEEC1DED
    """
    stem = p.stem
    m = ID_PREFIX_RE.match(stem)
    if not m:
        return None
    rest = stem[m.end():]
    # remove trailing _<digits>
    rest = TRAILING_SLICE_RE.sub("", rest)
    return rest or None


def read_ids_from_txts(txts) -> set[str]:
    if isinstance(txts, (str, Path)):
        txts = [txts]
    out = set()
    for t in txts:
        with open(t) as f:
            for line in f:
                s = line.split('#', 1)[0].strip()
                if s:
                    out.add(s)
    return out


def gather_predx_case_paths(dirs, allowed_ids: set[str]) -> list[Path]:
    if isinstance(dirs, (str, Path)):
        dirs = [dirs]
    paths = []
    for d in dirs:
        d = Path(d)
        paths.extend(sorted(d.glob("*.npy")))
    # filter to allowed IDs only
    filtered = []
    missing = set()
    for p in paths:
        pid = extract_predx_pid(p)
        if pid is None:
            continue
        if pid in allowed_ids:
            filtered.append(p)
    # detect allowed IDs that we never saw
    seen_pids = {extract_predx_pid(p) for p in filtered}
    missing = allowed_ids - seen_pids
    print(f"Found {len(filtered)} pre-dx files matching {len(seen_pids)} allowed patients.")
    if missing:
        print(f"⚠️  {len(missing)} allowed IDs had no matching file. (Showing up to 10)")
        print(sorted(list(missing))[:10])
    return filtered


def dedup_by_patient(paths: list[Path]) -> list[Path]:
    """Keep the FIRST file seen for each patient id (sorted order)."""
    out, seen = [], set()
    for p in paths:
        pid = extract_predx_pid(p)
        if pid and pid not in seen:
            seen.add(pid)
            out.append(p)
    return out


def split_cases_by_patient(case_paths: list[Path], train_frac: float, seed: int):
    """Patient-level split: 60/40 (default) without leakage."""
    # group paths by pid
    pid2files = {}
    for p in case_paths:
        pid = extract_predx_pid(p)
        if pid is None:
            continue
        pid2files.setdefault(pid, []).append(p)

    pids = sorted(pid2files.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(pids)

    n_train = int(len(pids) * train_frac)
    train_pids = set(pids[:n_train])
    test_pids  = set(pids[n_train:])

    # choose ONE file per patient (first) to avoid over-representation
    def pick_first(pidset):
        out = []
        for pid in pidset:
            files = sorted(pid2files[pid])
            out.append(files[0])
        return out

    train_files = pick_first(train_pids)
    test_files  = pick_first(test_pids)

    return train_files, test_files


def read_control_paths(txt_file: str | Path) -> list[Path]:
    paths = []
    with open(txt_file) as f:
        for line in f:
            s = line.split('#', 1)[0].strip()
            if s:
                p = Path(s)
                if p.exists() and p.suffix == ".npy":
                    paths.append(p)
    return sorted(paths)


def split_list(paths: list[Path], train_frac: float, seed: int):
    idx = np.arange(len(paths))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_train = int(len(paths) * train_frac)
    train_idx = idx[:n_train]
    test_idx  = idx[n_train:]
    return [paths[i] for i in train_idx], [paths[i] for i in test_idx]


def sample_n(paths: list[Path], n: int, seed: int):
    if n >= len(paths):
        return list(paths)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(paths), size=n, replace=False)
    return [paths[i] for i in idx]

# -------------------------------------------------------------
# Dataset & transforms
# -------------------------------------------------------------
class PancreasDataset(Dataset):
    def __init__(self, paths: list[Path], transform=None):
        self.paths = list(paths)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        p = self.paths[idx]
        x = np.load(str(p)).astype(np.float32)  # [2, D, H, W]
        # label by prefix: Case__/case__ -> 1, Control__/control__ -> 0
        name = p.name
        if name.lower().startswith("case__"):
            y = 1.0
        elif name.lower().startswith("case___"):
            y = 1.0
        elif name.lower().startswith("control__"):
            y = 0.0
        else:
            # fallback (shouldn't happen given our inputs)
            y = 0.0
        x = np.clip(x, 0.0, 1.0)
        x_tensor = torch.from_numpy(x)
        if self.transform:
            subject = tio.Subject(ct_mask=tio.ScalarImage(tensor=x_tensor))
            x_tensor = self.transform(subject).ct_mask.data
        return x_tensor, torch.tensor(y, dtype=torch.float32)


def make_transform(train: bool):
    if not train:
        return None
    return tio.Compose([
        tio.RandomFlip(axes=('LR',), p=0.5),
        tio.RandomAffine(scales=(0.85, 1.15), degrees=15, translation=10, p=0.5),
        tio.RandomElasticDeformation(num_control_points=7, max_displacement=7, p=0.3),
        tio.RandomNoise(mean=0, std=0.03, p=0.5),
        tio.RandomBiasField(coefficients=0.5, p=0.3),
        tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.3),
    ])

# -------------------------------------------------------------
# Model (same architecture you shared)
# -------------------------------------------------------------
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid(),
        )
    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super().__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.LeakyReLU(0.001, inplace=True)
        self.downsample = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=2, bias=False) if (downsample or in_channels != out_channels) else None
        self.down_bn = nn.BatchNorm3d(out_channels) if self.downsample else None
        self.se = SEBlock(out_channels)
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.down_bn(self.downsample(identity))
        out = self.relu(out + identity)
        out = self.se(out)
        return out

class KorfiatisPancreasNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(2, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.001, inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_stage(64, 64, num_blocks=2, downsample=False)
        self.layer2 = self._make_stage(64, 128, num_blocks=2, downsample=True)
        self.layer3 = self._make_stage(128, 256, num_blocks=2, downsample=True)
        self.layer4 = self._make_stage(256, 512, num_blocks=2, downsample=True)
        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Sequential(
            nn.Linear(512, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.001, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(0.001, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )
    def _make_stage(self, in_channels, out_channels, num_blocks, downsample):
        layers = [ResidualBlock(in_channels, out_channels, downsample)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

# -------------------------------------------------------------
# Metrics helpers
# -------------------------------------------------------------

def sens_at_spec_interpolated(y_true, y_score, target_spec: float) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    order = np.argsort(fpr)
    fpr = fpr[order]; tpr = tpr[order]
    keep = np.concatenate(([True], np.diff(fpr) > 0))
    fpr = fpr[keep]; tpr = np.maximum.accumulate(tpr[keep])
    target_fpr = 1.0 - float(target_spec)
    target_fpr = np.clip(target_fpr, fpr[0], fpr[-1])
    return float(np.interp(target_fpr, fpr, tpr))

# -------------------------------------------------------------
# Assemble splits (balance 1:1 in train and test)
# -------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

allowed_ids = read_ids_from_txts(PRE_DX_TXTS_OLD) | read_ids_from_txts(PRE_DX_TXTS_NEW)
all_case_paths = gather_predx_case_paths(PRE_DX_DIRS, allowed_ids)

# Patient-level 60/40 split
case_train_all, case_test_all = split_cases_by_patient(all_case_paths, TRAIN_FRAC, SEED)
print(f"Cases -> train: {len(case_train_all)} | test: {len(case_test_all)} (unique patients)")

# Controls: read full list, then 60/40 random split
all_control_paths = read_control_paths(CONTROL_TXT)
ctrl_train_all, ctrl_test_all = split_list(all_control_paths, TRAIN_FRAC, SEED)
print(f"Controls -> train pool: {len(ctrl_train_all)} | test pool: {len(ctrl_test_all)}")

# Balance 1:1 (cases : controls) in BOTH train and test
n_train_cases = len(case_train_all)
n_train_ctrls = min(len(ctrl_train_all), n_train_cases)
train_ctrl = sample_n(ctrl_train_all, n_train_ctrls, SEED)
train_cases = list(case_train_all)

n_test_cases = len(case_test_all)
n_test_ctrls = min(len(ctrl_test_all), n_test_cases)
test_ctrl = sample_n(ctrl_test_all, n_test_ctrls, SEED)
test_cases = list(case_test_all)

print(f"Balanced counts -> TRAIN: cases {len(train_cases)} / ctrls {len(train_ctrl)} | TEST: cases {len(test_cases)} / ctrls {len(test_ctrl)}")

# Create a small validation set from TRAIN (patient-level for cases)
val_frac = VAL_FRAC_OF_TRAIN
n_val_cases = max(1, int(len(train_cases) * val_frac))
val_cases = sample_n(train_cases, n_val_cases, SEED)
train_cases = [p for p in train_cases if p not in set(val_cases)]

n_val_ctrls = max(1, int(len(train_ctrl) * val_frac))
val_ctrl = sample_n(train_ctrl, n_val_ctrls, SEED)
train_ctrl = [p for p in train_ctrl if p not in set(val_ctrl)]

print(f"Final splits -> TRAIN: cases {len(train_cases)}, ctrls {len(train_ctrl)} | VAL: cases {len(val_cases)}, ctrls {len(val_ctrl)} | TEST: cases {len(test_cases)}, ctrls {len(test_ctrl)}")

# Datasets & loaders
train_ds = PancreasDataset(train_cases + train_ctrl, transform=make_transform(train=True))
val_ds   = PancreasDataset(val_cases   + val_ctrl,   transform=None)
test_ds  = PancreasDataset(test_cases  + test_ctrl,  transform=None)

# Shuffle within loaders (data already balanced)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS>0))
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS>0))
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS>0))

# -------------------------------------------------------------
# Finetune all layers (non-conservative): AdamW + cosine + warmup + AMP
# -------------------------------------------------------------
model = KorfiatisPancreasNet().to(device)
state = torch.load(PRETRAINED_MODEL, map_location=device)
model.load_state_dict(state)

# Freeze BatchNorm running stats (small-batch finetune stability)
def _set_bn_eval(m):
    if isinstance(m, nn.BatchNorm3d):
        m.eval()
model.apply(_set_bn_eval)

optimizer = optim.AdamW(model.parameters(), lr=LR_MAX, weight_decay=WEIGHT_DECAY)

# Simple linear warmup for first 5 epochs, then cosine to epoch EPOCHS
WARMUP_EPOCHS = max(3, int(0.05 * EPOCHS))
cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, EPOCHS - WARMUP_EPOCHS))

scaler = torch.amp.GradScaler('cuda', enabled=(device=="cuda"))

# BCE-with-logits; we'll do label smoothing on targets manually
criterion = nn.BCEWithLogitsLoss()

def apply_mixup(x, y, alpha: float = 0.2):
    if alpha <= 0.0:
        return x, y
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    x_m = lam * x + (1.0 - lam) * x[idx]
    y_m = lam * y + (1.0 - lam) * y[idx]
    return x_m, y_m

best_val_loss = float('inf')
best_epoch = -1
patience_left = PATIENCE


def run_epoch(loader, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    n = 0
    all_scores = []
    all_targets = []

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        # mixup (before smoothing)
        if train and MIXUP_ALPHA > 0.0:
            xb, yb = apply_mixup(xb, yb, MIXUP_ALPHA)

        # label smoothing
        if train and LABEL_SMOOTH > 0.0:
            yb_smooth = yb * (1.0 - LABEL_SMOOTH) + 0.5 * LABEL_SMOOTH
        else:
            yb_smooth = yb

        with torch.amp.autocast('cuda', enabled=(device=="cuda")):
            logits = model(xb).squeeze(1)
            loss = criterion(logits, yb_smooth)

        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        total_loss += loss.item() * yb.size(0)
        n += yb.size(0)

        scores = torch.sigmoid(logits).detach().float().cpu().numpy()
        all_scores.extend(scores.tolist())
        all_targets.extend(yb.detach().float().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, n)
    return avg_loss, np.array(all_targets), np.array(all_scores)

print("\n🔧 Starting finetune…")
for epoch in range(1, EPOCHS + 1):
    # Warmup for first WARMUP_EPOCHS by linearly scaling lr
    if epoch <= WARMUP_EPOCHS:
        warmup_lr = LR_MAX * epoch / WARMUP_EPOCHS
        for pg in optimizer.param_groups:
            pg['lr'] = warmup_lr
    else:
        cosine_scheduler.step()

    train_loss, _, _ = run_epoch(train_loader, train=True)
    val_loss, y_val, s_val = run_epoch(val_loader, train=False)

    # Early stopping on val loss
    improved = val_loss < best_val_loss - 1e-6
    if improved:
        best_val_loss = val_loss
        best_epoch = epoch
        patience_left = PATIENCE
        torch.save(model.state_dict(), NEW_MODEL_OUT)
    else:
        patience_left -= 1

    print(f"Epoch {epoch:03d} | train {train_loss:.4f} | val {val_loss:.4f} | best {best_val_loss:.4f} @ {best_epoch}")

    if epoch >= max(20, WARMUP_EPOCHS) and patience_left <= 0:
        print("⏹️ Early stopping triggered.")
        break

# Load best
model.load_state_dict(torch.load(NEW_MODEL_OUT, map_location=device))
model.eval()

# -------------------------------------------------------------
# Determine Youden cutoff on VAL, then evaluate TEST with that fixed cutoff
# -------------------------------------------------------------
with torch.no_grad():
    _, y_val, s_val = run_epoch(val_loader, train=False)
    _, y_test, s_test = run_epoch(test_loader, train=False)

fpr_v, tpr_v, thr_v = roc_curve(y_val, s_val)
j_v = tpr_v - fpr_v
youden_idx = int(np.nanargmax(j_v))
youden_cut = float(thr_v[youden_idx])

# Metrics on TEST
roc_auc = roc_auc_score(y_test, s_test)
pr_auc  = average_precision_score(y_test, s_test)

sens995 = sens_at_spec_interpolated(y_test, s_test, 0.995)
sens99  = sens_at_spec_interpolated(y_test, s_test, 0.99)
sens90  = sens_at_spec_interpolated(y_test, s_test, 0.90)

preds_bin = (s_test >= youden_cut).astype(int)
TN, FP, FN, TP = confusion_matrix(y_test, preds_bin, labels=[0,1]).ravel()
sens_cut = TP / (TP + FN) if (TP+FN)>0 else float('nan')
spec_cut = TN / (TN + FP) if (TN+FP)>0 else float('nan')
acc_cut  = (TP + TN) / (TP + TN + FP + FN)
acc_05   = ((s_test >= 0.5).astype(int) == y_test).mean()

print("\n================ EVAL @ TEST ================")
print(f"Youden cutoff (VAL): {youden_cut:.4f}  (Sens {tpr_v[youden_idx]:.3f}, Spec {1-fpr_v[youden_idx]:.3f})")
print(f"Counts @cutoff {youden_cut:.4f}: TP={TP} FP={FP} TN={TN} FN={FN}")
print(f"Sens @cutoff: {sens_cut:.4f}")
print(f"Spec @cutoff: {spec_cut:.4f}")
print(f"Acc  @cutoff: {acc_cut:.4f}")
print(f"Accuracy @0.5: {acc_05:.3f}")
print(f"ROC AUC:       {roc_auc:.4f}")
print(f"PR  AUC:       {pr_auc:.4f}")
print(f"Sens @99.5%Spec: {sens995:.4f}")
print(f"Sens @99%  Spec: {sens99:.4f}")
print(f"Sens @90%  Spec: {sens90:.4f}")
print("Model saved to:", NEW_MODEL_OUT)
