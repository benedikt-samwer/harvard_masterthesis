import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from pathlib import Path
import numpy as np
from tqdm.auto import tqdm
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from IPython.display import clear_output
from torch.utils.data import Subset
import torchio as tio
import os   
from pathlib import Path
from torch.utils.data import ConcatDataset, Subset
from sklearn.model_selection import train_test_split
import sys

# Model definition (unchanged)
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1, 1)
        return x * y

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, downsample=False):
        super(ResidualBlock, self).__init__()
        stride = 2 if downsample else 1
        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(out_channels)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(out_channels)
        self.relu = nn.LeakyReLU(0.001, inplace=True)
        self.downsample = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=2, bias=False) if downsample or in_channels != out_channels else None
        self.down_bn = nn.BatchNorm3d(out_channels) if self.downsample else None
        self.se = SEBlock(out_channels)
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.down_bn(self.downsample(identity))
        out += identity
        out = self.relu(out)
        out = self.se(out)
        return out

class KorfiatisPancreasNet(nn.Module):
    def __init__(self):
        super(KorfiatisPancreasNet, self).__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(2, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.001, inplace=True),
            nn.MaxPool3d(kernel_size=3, stride=2, padding=1)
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
        layers = []
        layers.append(ResidualBlock(in_channels, out_channels, downsample))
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

# # Transformations
# transform = tio.Compose([
#     tio.RandomFlip(axes=('LR',)),
#     tio.RandomAffine(scales=(0.9, 1.1), degrees=10),
#     tio.RandomNoise(mean=0, std=0.01),
# ])

# transform = tio.Compose([
#     tio.RandomFlip(axes=('LR',),                p=0.5),
#     tio.RandomAffine(
#       scales=(0.9, 1.1), degrees=10, 
#       translation=5,                            p=0.3
#     ),
#     tio.RandomNoise(mean=0, std=0.01,            p=0.3),
# ])

transform = tio.Compose([
    # flip left/right half the time
    tio.RandomFlip(axes=('LR',), p=0.5),

    # stronger affine: a bit more scale, rotation & translation
    tio.RandomAffine(
        scales=(0.85, 1.15),      # ±15% zoom
        degrees=15,               # ±15° rotation
        translation=10,           # ±10 voxels shift
        p=0.5                     # 50% of samples
    ),

    # elastic deformation to mimic non-rigid anatomical variation
    tio.RandomElasticDeformation(
        num_control_points=7,     # grid of deformations
        max_displacement=7,       # up to 7 voxels
        p=0.3                     # 30% of samples
    ),

    # boost noise level & frequency
    tio.RandomNoise(
        mean=0,
        std=0.03,                 # std = 3% of intensity range
        p=0.5                     # half the time
    ),

    # smooth low-frequency intensity biases
    tio.RandomBiasField(
        coefficients=0.5,         # strength of the field
        p=0.3
    ),

    # random contrast / gamma shifts
    tio.RandomGamma(
        log_gamma=(-0.3, 0.3),    # ±30% gamma
        p=0.3
    ),
])


# Updated Dataset for combined files
# class PancreasDataset(Dataset):
#     def __init__(self, preproc_dirs, transform=transform):
#         self.transform = transform
#         # allow a single string or a list of strings
#         if isinstance(preproc_dirs, str):
#             preproc_dirs = [preproc_dirs]
#         self.paths = []
#         for d in preproc_dirs:
#             self.paths += sorted(Path(d).glob("*.npy"))

#     def __len__(self):
#         return len(self.paths)

#     def __getitem__(self, idx):
#         path = self.paths[idx]
#         x = np.load(str(path))  # Shape [2, D, H, W]

#         tag = path.name.split("__")[0]
#         y = 1 if tag == "Case" else 0

#         x_tensor = torch.from_numpy(x).float()
#         x_tensor = x_tensor.clamp(0, 1)  # Ensure values are in [0, 1]
#         if self.transform:
#             subject = tio.Subject(ct_mask=tio.ScalarImage(tensor=x_tensor))
#             transformed = self.transform(subject)
#             x_tensor = transformed.ct_mask.data

#         return x_tensor, torch.tensor(y, dtype=torch.float32)
    

class PancreasDataset(Dataset):
    def __init__(self, preproc_dirs_or_paths, transform=None):
        self.transform = transform
        self.paths = []

        if isinstance(preproc_dirs_or_paths, (str, Path)):
            preproc_dirs_or_paths = [preproc_dirs_or_paths]

        for item in preproc_dirs_or_paths:
            item = Path(item)
            if item.is_dir():
                self.paths += sorted(item.glob("*.npy"))
            elif item.is_file() and item.suffix == ".npy":
                self.paths.append(item)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        path = self.paths[idx]
        x = np.load(str(path))  # [2, D, H, W]

        # Label detection
        fname = path.name
        if fname.startswith("Case__") or fname.startswith("case__"):
            y = 1
        else:
            y = 0

        x_tensor = torch.from_numpy(x).float()
        x_tensor = x_tensor.clamp(0, 1)
        if self.transform:
            subject = tio.Subject(ct_mask=tio.ScalarImage(tensor=x_tensor))
            transformed = self.transform(subject)
            x_tensor = transformed.ct_mask.data

        return x_tensor, torch.tensor(y, dtype=torch.float32)


import re
from pathlib import Path

import re
from pathlib import Path



import re
from pathlib import Path

def filter_case_paths(case_dirs, allowed_txts):
    """
    Filters the .npy case files in `case_dirs` down to only those
    whose patient‐IDs appear in the union of the txts in `allowed_txts`.
    Prints a full summary of files vs. patients so you can see exactly
    how everything adds up.
    """
    # 1) Load allowed patient IDs
    allowed_ids = set()
    for txt in allowed_txts:
        with open(txt) as f:
            for line in f:
                allowed_ids.add(line.strip())
    
    # 2) Gather every case file, extract its patient ID
    all_files = []
    file2pid = {}
    for d in case_dirs:
        for f in Path(d).glob("*.npy"):
            all_files.append(f)
            name = f.name
            if name.startswith("Case__"):
                pid = name.split("__",1)[1].split("_",1)[0]
            elif name.startswith("case__"):
                stem = f.stem.replace("case__","",1)
                pid = re.sub(r'_\d{5}$', "", stem)
            else:
                continue
            file2pid[f] = pid

    # 3) Compute initial stats
    total_files         = len(all_files)
    initial_unique_pids = set(file2pid.values())
    num_initial_patients = len(initial_unique_pids)

    # 4) Which allowed IDs have no files at all?
    missing_allowed = allowed_ids - initial_unique_pids

    # 5) Filter
    filtered = [f for f,p in file2pid.items() if p in allowed_ids]
    filtered_files       = len(filtered)
    filtered_unique_pids = len({file2pid[f] for f in filtered})

    # 6) Print everything
    print(f"📊 Initial case files:            {total_files}")
    print(f"📊 Initial unique patients:       {num_initial_patients}")
    print(f"📊 Allowed patients (from txts):  {len(allowed_ids)}")
    print(f"⚠️  Allowed w/o any files:        {len(missing_allowed)}")
    if missing_allowed:
        print("   (examples:", list(missing_allowed)[:5], "…)")
    print(f"✅ Filtered case files:           {filtered_files}")
    print(f"✅ Filtered unique patients:      {filtered_unique_pids}")
    
    return filtered

from pathlib import Path

def load_control_paths_from_txt(txt_file):
    """Load full control file paths from a txt file."""
    with open(txt_file) as f:
        paths = [Path(line.strip()) for line in f if line.strip()]
    # keep only existing files
    paths = [p for p in paths if p.exists()]
    print(f"✅ Loaded {len(paths)} control files from {txt_file}")
    return paths



from torch.utils.data import DataLoader, ConcatDataset


import torch
from torch.utils.data import DataLoader, Subset
import numpy as np
import re
from pathlib import Path
import pandas as pd
np.set_printoptions(precision=4, suppress=True)

from pathlib import Path
import re

def load_patient_ids(txt_files):
    if isinstance(txt_files, (str, Path)):
        txt_files = [txt_files]
    ids = set()
    for fn in txt_files:
        with open(fn) as f:
            for L in f:
                L = L.split('#',1)[0].strip()
                if L:
                    ids.add(L)
    return ids

def load_control_paths_from_txt(txt):
    if isinstance(txt, (str, Path)):
        txt = [txt]
    paths = []
    for fn in txt:
        with open(fn) as f:
            for L in f:
                clean = L.split('#',1)[0].strip()
                if clean:
                    paths.append(Path(clean))
    return paths

def load_patient_ids(txt_files):
    """Load patient IDs from one or more txt files into a set."""
    if isinstance(txt_files, (str, Path)):
        txt_files = [txt_files]
    ids = set()
    for txt in txt_files:
        with open(txt) as f:
            for line in f:
                ids.add(line.strip())
    return ids

import re



import re
from pathlib import Path

def filter_paths(paths, allowed_ids):
    """Filter .npy paths based on allowed IDs or full-paths from txt."""
    allowed = set(allowed_ids)
    filtered = []
    for p in paths:
        name = p.name

        if name.startswith("Case__"):   # dx_new
            pid = name.split("__",1)[1].split("_",1)[0]

        elif name.startswith("case__"):  # dx
            stem = p.stem.replace("case__","",1)
            pid = re.sub(r'_\d{5}$',"", stem)

        elif name.startswith("Control__"):
            full = str(p)
            # 1) if txt listed full paths, match those exactly
            if full in allowed:
                filtered.append(p)
                continue
            # 2) otherwise extract PID as before
            pid = name.split("__",1)[1].split("_",1)[0]

        else:
            continue

        # for the Case__/case__ branches, or the fallback PID above:
        if pid in allowed:
            filtered.append(p)

    return filtered



def extract_pid(p: Path) -> str:
    name = p.name
    if name.startswith("Case__"):
        return name.split("__",1)[1].split("_",1)[0]
    if name.startswith("case__"):
        stem = p.stem.replace("case__","",1)
        return re.sub(r'_\d{5}$',"", stem)
    # you can add more branches here if needed…
    return None

def dedup_first(paths):
    """Keep only the FIRST file seen for each PID."""
    seen = set()
    out  = []
    for p in paths:
        pid = extract_pid(p)
        if pid and pid not in seen:
            seen.add(pid)
            out.append(p)
    return out

# def sens_at_spec_interpolated(y_true, y_score, target_spec: float) -> float:
#     """Interpolated TPR at a requested specificity."""
#     fpr, tpr, _ = roc_curve(y_true, y_score)

#     # sort by FPR and dedupe (ties happen with quantized scores)
#     order = np.argsort(fpr)
#     fpr = fpr[order]; tpr = tpr[order]
#     uniq_idx = np.concatenate(([True], np.diff(fpr) > 0))
#     fpr_u = fpr[uniq_idx]
#     tpr_u = tpr[uniq_idx]

#     # enforce monotonic TPR just in case of tiny numerical wobbles
#     tpr_u = np.maximum.accumulate(tpr_u)

#     target_fpr = 1.0 - float(target_spec)
#     # clamp to interpolation domain
#     target_fpr = np.clip(target_fpr, fpr_u[0], fpr_u[-1])

#     return float(np.interp(target_fpr, fpr_u, tpr_u))


def test_model_on_subset(
    model_class,
    model_path,
    case_dirs,
    control_txt=None,
    case_txt=None,
    limit_cases=None,
    limit_controls=None,
    batch_size=4,
    device="cuda" if torch.cuda.is_available() else "cpu",
    transform=None,               # pass the same transforms you used in training
    compute_youden=True,
    cutoff= None         # set to False on your second (pre-dx) run
):
    # --- load model ---
    model = model_class().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # --- gather case/control paths (unchanged) ---
    case_paths    = filter_case_paths(case_dirs, case_txt)
    control_paths = load_control_paths_from_txt(control_txt)
    if limit_cases:    case_paths    = case_paths[:limit_cases]
    if limit_controls: control_paths = control_paths[:limit_controls]

    case_paths = dedup_first(case_paths)
    
    print(f"📊 Testing with {len(case_paths)} cases and {len(control_paths)} controls")

    case_ds    = PancreasDataset(case_paths,    transform=transform)
    control_ds = PancreasDataset(control_paths, transform=transform)
    test_ds = ConcatDataset([case_ds, control_ds])
    test_ds.paths = case_ds.paths + control_ds.paths
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # --- run inference ---
    criterion = torch.nn.BCEWithLogitsLoss()
    total_loss = total_correct = total_samples = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss   = criterion(logits, y.unsqueeze(1))
            probs  = torch.sigmoid(logits).squeeze(1)
            preds  = (probs > 0.5).long()

            total_loss    += loss.item() * y.size(0)
            total_correct += (preds == y.long()).sum().item()
            total_samples += y.size(0)

            all_preds   .extend(probs.cpu().numpy().tolist())
            all_targets .extend(y.cpu().numpy().tolist())

    avg_loss = total_loss / total_samples
    acc      = total_correct / total_samples

    # --- extra metrics ---
    y_true  = np.array(all_targets)
    y_score = np.array(all_preds)

    # AUCs from continuous scores
    roc_auc = roc_auc_score(y_true, y_score)
    pr_auc  = average_precision_score(y_true, y_score)

    # Interpolated Sens @ target specificity
    sens_at_995 = sens_at_spec_interpolated(y_true, y_score, 0.995)
    sens_at_99  = sens_at_spec_interpolated(y_true, y_score, 0.99)
    sens_at_90  = sens_at_spec_interpolated(y_true, y_score, 0.90)

    # Decide cutoff (compute or use provided)
    if compute_youden:
        fpr_d, tpr_d, thr_d = roc_curve(y_true, y_score)
        youden_idx    = np.argmax(tpr_d - fpr_d)
        youden_cutoff = float(thr_d[youden_idx])
        print(f"🔪 Youden optimum threshold = {youden_cutoff:.4f} "
            f"(Sens {tpr_d[youden_idx]:.3f}, Spec {1-fpr_d[youden_idx]:.3f})")
    else:
        youden_cutoff = float(cutoff)

    # Confusion and metrics @ Youden cutoff
    preds_bin_youden = (y_score > youden_cutoff).astype(int)


    tn, fp, fn, tp = confusion_matrix(y_true, preds_bin_youden, labels=[0,1]).ravel()
    print(f"Counts @cutoff {youden_cutoff:.4f}: TP={tp} FP={fp} TN={tn} FN={fn}")

    sens_at_cutoff = tp / (tp + fn) if (tp+fn)>0 else float('nan')
    spec_at_cutoff = tn / (tn + fp) if (tn+fp)>0 else float('nan')
    acc_at_cutoff  = (tp + tn) / (tp + tn + fp + fn)

    print(f"Sens @{youden_cutoff:.4f}: {sens_at_cutoff:.4f}")
    print(f"Spec @{youden_cutoff:.4f}: {spec_at_cutoff:.4f}")
    print(f"Acc  @{youden_cutoff:.4f}: {acc_at_cutoff:.4f}")

    prev = y_true.mean()
    ap   = average_precision_score(y_true, y_score)
    auc  = roc_auc_score(y_true, y_score)

    ap_flip  = average_precision_score(y_true, 1 - y_score)
    auc_flip = roc_auc_score(y_true, 1 - y_score)

    print(f"Prevalence: {prev:.3f}")
    print(f"AP: {ap:.4f}  | flipped: {ap_flip:.4f}")
    print(f"AUC: {auc:.4f} | flipped: {auc_flip:.4f}")
    print("mean score | case:",  y_score[y_true==1].mean())
    print("mean score | ctrl:",  y_score[y_true==0].mean())
    # tn, fp, fn, tp   = confusion_matrix(y_true, preds_bin_youden).ravel()
    # sens_at_cutoff   = tp / (tp + fn)
    # spec_at_cutoff   = tn / (tn + fp)
    # acc_at_cutoff    = (tp + tn) / (tp + tn + fp + fn)

    # Also show accuracy @ 0.5 so you can compare (make it explicit!)
    acc_at_05 = ((y_score >= 0.5).astype(int) == y_true).mean()

    # --- print everything ---
    print(f"Sens @{youden_cutoff:.4f}: {sens_at_cutoff:.4f}")
    print(f"Spec @{youden_cutoff:.4f}: {spec_at_cutoff:.4f}")
    print(f"Acc  @{youden_cutoff:.4f}: {acc_at_cutoff:.4f}")
    print(f"Accuracy @0.5: {acc_at_05:.3f}")

    print(f"ROC AUC:       {roc_auc:.4f}")
    print(f"PR AUC:        {pr_auc:.4f}")
    print(f"Sens @995% spec:{sens_at_995:.4f}")
    print(f"Sens @99% spec:{sens_at_99:.4f}")
    print(f"Sens @90% spec:{sens_at_90:.4f}")
    print(f"Loss:          {avg_loss:.4f}")

    return {
        "loss": avg_loss,
        "accuracy_at_cutoff": acc_at_cutoff,
        "accuracy_at_05": acc_at_05,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sens995": sens_at_995,
        "sens99": sens_at_99,
        "sens90": sens_at_90,
        "youden_cutoff": youden_cutoff,           # (remove the duplicate key)
        "sens_at_cutoff": sens_at_cutoff,
        "spec_at_cutoff": spec_at_cutoff,
        "preds": y_score,
        "targets": y_true,
        "paths": test_ds.paths
    }
### Bootstrapping
import numpy as np
from sklearn.metrics import (
    roc_auc_score, average_precision_score, roc_curve,
    accuracy_score, confusion_matrix
)

def sens_at_spec_interpolated(y_true, y_score, target_spec: float) -> float:
    """Interpolated TPR at a requested specificity."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    order = np.argsort(fpr)
    fpr = fpr[order]; tpr = tpr[order]
    keep = np.concatenate(([True], np.diff(fpr) > 0))
    fpr = fpr[keep]; tpr = np.maximum.accumulate(tpr[keep])
    target_fpr = 1.0 - float(target_spec)
    target_fpr = np.clip(target_fpr, fpr[0], fpr[-1])
    return float(np.interp(target_fpr, fpr, tpr))

def compute_metrics(y_true, y_score, cutoff=None):
    # ROC once
    fpr, tpr, thresholds = roc_curve(y_true, y_score)

    # Decide cutoff (use provided, else Youden on the FULL sample)
    if cutoff is None:
        J = tpr - fpr
        cutoff = float(thresholds[np.nanargmax(J)])

    # Binarize at cutoff and compute confusion-based metrics
    y_pred = (y_score >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    acc  = (tp + tn) / (tp + tn + fp + fn)
    spec = tn / (tn + fp)
    sens = tp / (tp + fn)

    # Continuous-score metrics
    roc  = roc_auc_score(y_true, y_score)
    pr   = average_precision_score(y_true, y_score)

    # Interpolated Sens at target specs
    sens995 = sens_at_spec_interpolated(y_true, y_score, 0.995)
    sens99  = sens_at_spec_interpolated(y_true, y_score, 0.99)
    sens90  = sens_at_spec_interpolated(y_true, y_score, 0.90)

    return {
        "roc_auc": roc,
        "pr_auc": pr,
        "accuracy": acc,                 # at 'cutoff'
        "sens@995%spec": sens995,        # interpolated
        "sens@99%spec": sens99,          # interpolated
        "sens@90%spec": sens90,          # interpolated
        "specificity@cutoff": spec,      # from confusion matrix
        "sensitivity@cutoff": sens,      # from confusion matrix
        "cutoff": cutoff
    }

from tqdm import trange

def bootstrap_ci_multi(y_true, y_score,
                       n_bootstraps=2000, alpha=0.05, cutoff=None,
                       random_seed=1234):
    """
    Stratified bootstrap for multiple metrics at a FIXED cutoff.
    If cutoff is None, it is computed ONCE by Youden on the full set.
    """
    rng = np.random.default_rng(random_seed)

    # stratify indices
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    # fix the cutoff used in every resample
    fixed_cutoff = compute_metrics(y_true, y_score, cutoff)["cutoff"]

    boot = []
    for _ in trange(n_bootstraps, desc="Bootstrapping", leave=False):
        bpos = rng.choice(pos_idx, size=n_pos, replace=True)
        bneg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx  = np.concatenate([bpos, bneg])
        m = compute_metrics(y_true[idx], y_score[idx], cutoff=fixed_cutoff)
        boot.append(m)

    arrays = {
        "roc_auc":      np.array([m["roc_auc"]              for m in boot]),
        "pr_auc":       np.array([m["pr_auc"]               for m in boot]),
        "accuracy":     np.array([m["accuracy"]             for m in boot]),
        "sens@995%spec":np.array([m["sens@995%spec"]        for m in boot]),
        "sens@99%spec": np.array([m["sens@99%spec"]         for m in boot]),
        "sens@90%spec": np.array([m["sens@90%spec"]         for m in boot]),
        "specificity":  np.array([m["specificity@cutoff"]   for m in boot]),
        "sensitivity":  np.array([m["sensitivity@cutoff"]   for m in boot]),
    }

    def ci(arr):
        lo = np.percentile(arr, 100*(alpha/2))
        hi = np.percentile(arr, 100*(1 - alpha/2))
        return (float(lo), float(hi))

    cis = {f"{k}_ci": ci(v) for k, v in arrays.items()}
    cis["cutoff"] = float(fixed_cutoff)
    return cis


import numpy as np
import torch
from sklearn.metrics import (
    roc_auc_score, 
    average_precision_score, 
    roc_curve, 
    recall_score, 
    confusion_matrix
)


# def bootstrap_ci(y_true, y_score, n_bootstraps=2000, alpha=0.05, cutoff = None):
#     rng = np.random.default_rng(1234)
#     metrics = []
#     # first get the “fixed” cutoff from the full test set
#     base = compute_metrics(y_true, y_score, cutoff)
#     fixed_cutoff = base["cutoff"]

#     for _ in trange(n_bootstraps):
#         idx = rng.integers(0, len(y_true), len(y_true))
#         yb, sb = y_true[idx], y_score[idx]
#         # skip if only one class present
#         if len(np.unique(yb)) < 2:
#             continue
#         m = compute_metrics(yb, sb, cutoff=fixed_cutoff)
#         metrics.append(m)
#     # now extract arrays
#     roc_arr   = np.array([m["roc_auc"]   for m in metrics])
#     pr_arr    = np.array([m["pr_auc"]    for m in metrics])
#     acc_arr   = np.array([m["accuracy"]  for m in metrics])
#     s99_arr   = np.array([m["sens@99%spec"] for m in metrics])
#     s90_arr   = np.array([m["sens@90%spec"] for m in metrics])
#     spc_arr   = np.array([m["specificity@cutoff"] for m in metrics])
#     sen_arr   = np.array([m["sensitivity@cutoff"] for m in metrics])

#     def ci(arr):
#         lo = np.percentile(arr, 100*alpha/2)
#         hi = np.percentile(arr, 100*(1-alpha/2))
#         return lo, hi

#     return {
#         "roc_auc_ci":        ci(roc_arr),
#         "pr_auc_ci":         ci(pr_arr),
#         "accuracy_ci":       ci(acc_arr),
#         "sens@99%spec_ci":   ci(s99_arr),
#         "sens@90%spec_ci":   ci(s90_arr),
#         "specificity_ci":    ci(spc_arr),
#         "sensitivity_ci":    ci(sen_arr),
#         "cutoff":            fixed_cutoff
#     }

def load_patient_ids_old(txt_files):
    """Load patient IDs (or paths) from txt(s), stripping out any `#…` comments."""
    if isinstance(txt_files, (str, Path)):
        txt_files = [txt_files]
    ids = set()
    for fn in txt_files:
        with open(fn) as f:
            for line in f:
                clean = line.split('#',1)[0].strip()
                if clean:
                    ids.add(clean)
    return ids

def filter_case_paths_old(case_dirs, case_txt):
    """
    - case_dirs: list of dirs containing `Case__*.npy` (dx_new) and `case__*.npy` (dx)
    - case_txt:   txt (or list of txts) listing allowed patient IDs
    """
    # gather all case .npy files
    paths = []
    for d in case_dirs:
        paths += sorted(Path(d).glob("*.npy"))

    # load allowed IDs
    allowed = load_patient_ids_old(case_txt)

    filtered = []
    for p in paths:
        name = p.name
        if name.startswith("Case__"):        # dx_new
            pid = name.split("__",1)[1].split("_",1)[0]
        elif name.startswith("case__"):      # dx
            stem = p.stem.replace("case__","",1)
            pid = re.sub(r'_\d{5}$', "", stem)
        else:
            continue

        if pid in allowed:
            filtered.append(p)

    return filtered

def load_control_paths_from_txt_old(control_txt):
    """
    Reads control_txt (or list of txts), strips comments, 
    and returns Paths to each listed .npy file.
    """
    files = []
    for fn in ([control_txt] if isinstance(control_txt, (str, Path)) else control_txt):
        with open(fn) as f:
            for line in f:
                clean = line.split('#',1)[0].strip()
                if clean:
                    files.append(Path(clean))
    return files



def test_model_on_subset_old(
    model_class,
    model_path,
    case_dirs,
    control_txt=None,
    case_txt=None,
    limit_cases=None,
    limit_controls=None,
    batch_size=4,
    device="cuda" if torch.cuda.is_available() else "cpu",
    transform=None,               # pass the same transforms you used in training
):
    # --- load model ---
    model = model_class().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    case_paths = filter_case_paths_old(case_dirs, case_txt)
    if limit_cases:
        case_paths = case_paths[:limit_cases]

    # load controls directly
    control_paths = load_control_paths_from_txt_old(control_txt)
    if limit_controls:
        control_paths = control_paths[:limit_controls]

    print(f"📊 Testing with {len(case_paths)} cases and {len(control_paths)} controls")

    case_ds    = PancreasDataset(case_paths,    transform=None)
    control_ds = PancreasDataset(control_paths, transform=None)

    test_ds = ConcatDataset([case_ds, control_ds])
    # If you rely on .paths later, you can concat them too:
    test_ds.paths = case_ds.paths + control_ds.paths

    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # --- evaluation loop (same as before) ---
    criterion = torch.nn.BCEWithLogitsLoss()
    total_loss = total_correct = total_samples = 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = criterion(logits, y.unsqueeze(1))
            probs = torch.sigmoid(logits).squeeze(1)
            preds = (probs > 0.5).long()

            total_loss   += loss.item() * y.size(0)
            total_correct+= (preds == y.long()).sum().item()
            total_samples+= y.size(0)

            all_preds   .extend(probs.cpu().numpy().tolist())
            all_targets .extend(y.cpu().numpy().tolist())

    avg_loss = total_loss / total_samples
    acc      = total_correct / total_samples
        # === extra metrics ===
    # all_preds and all_targets are lists of floats/zeros and ones
    y_true = np.array(all_targets)
    y_score = np.array(all_preds)

    # ROC AUC
    roc_auc = roc_auc_score(y_true, y_score)

    # PR AUC (average precision)
    pr_auc = average_precision_score(y_true, y_score)

    # Sensitivity at 99% specificity
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    # specificity = 1 − fpr, so we want fpr ≤ 0.01
    mask = fpr <= 0.01
    if mask.any():
        sens_at_99_spec = float(tpr[mask].max())
    else:
        sens_at_99_spec = 0.0

    # print them
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR   AUC: {pr_auc:.4f}")
    print(f"Sens@99%Spec: {sens_at_99_spec:.4f}")
    print(f"✅ Test results — Loss: {avg_loss:.4f}, Accuracy: {acc:.3f}")

    return {
        "loss": avg_loss,
        "accuracy": acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "sens_at_99_spec": sens_at_99_spec,
        "preds": y_score,
        "targets": y_true,
        "paths": test_ds.paths
    }


# Training setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = KorfiatisPancreasNet().to(device)

# criterion = nn.BCEWithLogitsLoss()
val_criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=2e-3)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=5
)



all_case_dirs = [
    "/home/benedikt/Bens_IRP/preprocess/binary_stacked/dx_new",
    "/home/benedikt/Bens_IRP/preprocess/binary_stacked/dx",
]


control_txt = "/home/benedikt/Bens_IRP/txt_files/txt_tests/train_control.txt"
allowed_case_txts = ["/home/benedikt/Bens_IRP/txt_files/txt_tests/train_ids.txt"]

filtered_case_paths = filter_case_paths(all_case_dirs, allowed_case_txts)
filtered_control_paths = load_control_paths_from_txt(control_txt)



# --- REPLACE YOUR SPLIT/DATASETS/LOADERS WITH THIS ---

from sklearn.model_selection import train_test_split
from pathlib import Path
import re

def pid_from_path(p: Path):
    n = p.name
    if n.startswith('Case__'):
        return n.split('__',1)[1].split('_',1)[0]
    if n.startswith('case__'):
        stem = p.stem.replace('case__','',1)
        return re.sub(r'_\d{5}$','', stem)
    if n.startswith('Control__'):
        return n.split('__',1)[1].split('_',1)[0]
    return n  # fallback

# 1) split by PATIENT, per class
case_pids = sorted({pid_from_path(Path(p)) for p in filtered_case_paths})
ctrl_pids = sorted({pid_from_path(Path(p)) for p in filtered_control_paths})

train_case_pids, val_case_pids = train_test_split(case_pids, test_size=0.2, random_state=41)
train_ctrl_pids, val_ctrl_pids = train_test_split(ctrl_pids, test_size=0.2, random_state=41)

train_case_paths = [p for p in filtered_case_paths    if pid_from_path(Path(p)) in train_case_pids]
val_case_paths   = [p for p in filtered_case_paths    if pid_from_path(Path(p)) in val_case_pids]
train_ctrl_paths = [p for p in filtered_control_paths if pid_from_path(Path(p)) in train_ctrl_pids]
val_ctrl_paths   = [p for p in filtered_control_paths if pid_from_path(Path(p)) in val_ctrl_pids]

print(f"Train: cases={len(train_case_paths)}, ctrls={len(train_ctrl_paths)}")
print(f"Val:   cases={len(val_case_paths)},   ctrls={len(val_ctrl_paths)}")

# 2) datasets — AUG ON TRAIN ONLY
train_case_ds    = PancreasDataset(train_case_paths, transform=transform)   # <- use your transform here
train_control_ds = PancreasDataset(train_ctrl_paths, transform=transform)
val_case_ds      = PancreasDataset(val_case_paths,   transform=None)
val_control_ds   = PancreasDataset(val_ctrl_paths,   transform=None)

from torch.utils.data import ConcatDataset, DataLoader
train_ds = ConcatDataset([train_case_ds, train_control_ds])
val_ds   = ConcatDataset([val_case_ds,   val_control_ds])

# 3) loaders — drop_last only for train
BATCH_SIZE = 4
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=0, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=0, pin_memory=True, drop_last=False)

# 4) (optional but recommended) set pos_weight on the TRAIN split
pos = len(train_case_paths); neg = len(train_ctrl_paths)
criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg/max(1,pos)], device=device, dtype=torch.float32))

print(f"Using BCEWithLogitsLoss(pos_weight={neg/max(1,pos):.3f})")




# Verify data shape
x, y = next(iter(train_loader))
print(x.shape)   # Should be: torch.Size([batch_size, 2, D, H, W])
print(x.dtype)   # Should be torch.float32
print(x.min(), x.max())  # Check it’s normalized ~[0,1]

scaler = torch.amp.GradScaler('cuda')
torch.backends.cudnn.benchmark = True

n_epochs = 200
train_losses, val_losses = [], []
train_accuracies, val_accuracies = [], []
use_tqdm = True

import math
import os
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from IPython.display import clear_output
import torch
import torch.nn as nn

best_val_loss = math.inf
save_dir = "training_images/mixed_3"
os.makedirs(save_dir, exist_ok=True)
ckpt_path = "saved_models/3d_resnet_mixed3-best.pth"

for epoch in range(1, n_epochs + 1):
    # -------------------- TRAIN --------------------
    model.train()
    running_loss = 0.0
    running_correct = 0
    train_seen = 0

    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{n_epochs}",
        unit="batch",
        leave=False,
        disable=not use_tqdm,
        miniters=10,
    )

    for x, y in pbar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda'):
            logits = model(x)
            loss = criterion(logits, y.unsqueeze(1))  # training loss (may be weighted)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        # metrics
        preds = (logits > 0).long().squeeze(1)
        bs = y.size(0)
        running_loss += loss.item() * bs
        running_correct += (preds == y.long()).sum().item()
        train_seen += bs

        avg_loss = running_loss / train_seen
        avg_acc = running_correct / train_seen
        pbar.set_postfix(
            loss=f"{avg_loss:.4f}",
            acc=f"{avg_acc:.3f}",
            lr=f"{optimizer.param_groups[0]['lr']:.6f}",
        )

    epoch_loss = running_loss / train_seen
    epoch_acc = running_correct / train_seen

    # -------------------- VAL --------------------
    model.eval()
    val_loss_sum = 0.0
    val_correct = 0
    val_seen = 0

    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits = model(x)
                # use separate criterion if you want unweighted val loss:
                loss = val_criterion(logits, y.unsqueeze(1))

            preds = (logits > 0).long().squeeze(1)
            bs = y.size(0)
            val_loss_sum += loss.item() * bs
            val_correct += (preds == y.long()).sum().item()
            val_seen += bs

    val_loss = val_loss_sum / val_seen
    val_acc = val_correct / val_seen

    # -------------------- LOG / PLOT / SCHED --------------------
    train_losses.append(epoch_loss); train_accuracies.append(epoch_acc)
    val_losses.append(val_loss);     val_accuracies.append(val_acc)

    # step scheduler on validation loss
    scheduler.step(val_loss)

    # save best checkpoint
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
        torch.save(model.state_dict(), ckpt_path)

    # live plots
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(train_losses, label='Train Loss')
    axes[0].plot(val_losses,   label='Val Loss')
    axes[0].set(xlabel='Epoch', ylabel='Loss', title='Loss over Epochs')
    axes[0].legend()

    axes[1].plot(train_accuracies, label='Train Acc')
    axes[1].plot(val_accuracies,   label='Val Acc')
    axes[1].set(xlabel='Epoch', ylabel='Accuracy', title='Accuracy over Epochs')
    axes[1].legend()

    if epoch % 10 == 0 or epoch == n_epochs or epoch == 1:
        fig.savefig(f"{save_dir}/epoch_{epoch}_loss_acc.png", bbox_inches='tight')

    plt.show()
    plt.close(fig)

    print(f" → Epoch {epoch} — train loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}")
    print(f" → Val          — loss: {val_loss:.4f}, acc: {val_acc:.4f}")
    print(f" → Best val loss so far: {best_val_loss:.4f}")

# final save (optional; best already saved)
torch.save(model.state_dict(), "saved_models/3d_resnet_mixed_3.pth")
print(f"Saved best to {ckpt_path}")