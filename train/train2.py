import os
# os.environ["OMP_NUM_THREADS"] = "2"
# os.environ["MKL_NUM_THREADS"] = "2"


import torch
# torch.set_num_threads(2)
# torch.set_num_interop_threads(1)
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
from functools import partial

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

light_transform = tio.Compose([
    tio.RandomFlip(axes=('LR',), p=0.5),
    tio.RandomAffine(scales=(0.9, 1.1), degrees=10, translation=5, p=0.5),
    tio.RandomNoise(mean=0, std=0.02, p=0.5),
    tio.RandomGamma(log_gamma=(-0.2, 0.2), p=0.2),
])

# Heavier but tuned: (a) cheaper elastic, (b) OneOf to limit frequency
heavy_transform = tio.Compose([
    tio.RandomFlip(axes=('LR',), p=0.5),
    tio.OneOf({
        tio.RandomAffine(scales=(0.85, 1.15), degrees=15, translation=10): 0.75,
        tio.RandomElasticDeformation(num_control_points=5, max_displacement=3): 0.25,
    }, p=0.6),  # only 60% of samples
    tio.RandomNoise(mean=0, std=0.03, p=0.5),
    tio.RandomBiasField(coefficients=0.3, p=0.25),
    tio.RandomGamma(log_gamma=(-0.3, 0.3), p=0.25),
])

# default at start — can be swapped per-epoch below
transform = heavy_transform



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
            subject = tio.Subject(img=tio.ScalarImage(tensor=x_tensor))
            x_tensor = self.transform(subject).img.data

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


import copy
import math

class SmoothedEarlyStopper:
    """
    Early-stop on an EMA-smoothed validation metric.
    - alpha: EMA smoothing factor (0<alpha<=1). Lower = smoother.
    - min_delta_rel: require >= this relative improvement to reset patience.
    - hysteresis_rel: don't count an epoch as "bad" if we're within this band of best_ema.
    - patience: how many truly-bad epochs to tolerate.
    - min_epochs_before_stop: burn-in; don't stop too early.
    - cooldown: grace epochs after an improvement where we don't increment bad count.
    """
    def __init__(
        self,
        alpha=0.30,
        min_delta_rel=0.01,
        hysteresis_rel=0.005,
        patience=10,
        min_epochs_before_stop=10,
        cooldown=2,
    ):
        self.alpha = alpha
        self.min_delta_rel = min_delta_rel
        self.hysteresis_rel = hysteresis_rel
        self.patience = patience
        self.min_epochs_before_stop = min_epochs_before_stop
        self.cooldown = cooldown

        self.ema = None
        self.best_ema = -math.inf
        self.best_epoch = 0
        self.best_state = None
        self.bad_epochs = 0
        self.cooldown_left = 0

    def step(self, epoch, val_metric, model):
        # update EMA
        if self.ema is None:
            self.ema = float(val_metric)
        else:
            self.ema = self.alpha * float(val_metric) + (1 - self.alpha) * self.ema

        improved = self.ema > self.best_ema * (1.0 + self.min_delta_rel)
        near_best = self.ema >= self.best_ema * (1.0 - self.hysteresis_rel)

        if improved:
            self.best_ema = self.ema
            self.best_epoch = epoch
            self.best_state = copy.deepcopy(model.state_dict())
            self.bad_epochs = 0
            self.cooldown_left = self.cooldown
        else:
            if epoch >= self.min_epochs_before_stop:
                if not near_best:
                    if self.cooldown_left > 0:
                        self.cooldown_left -= 1
                    else:
                        self.bad_epochs += 1

        should_stop = (self.bad_epochs >= self.patience) and (epoch >= self.min_epochs_before_stop)
        return should_stop



# Training setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = KorfiatisPancreasNet().to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = optim.Adam(model.parameters(), lr=2e-3)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 
    mode='min', 
    factor=0.5, 
    patience=5
)

import os
import torch
from torch.utils.data import DataLoader, Subset, ConcatDataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import matplotlib.pyplot as plt
from IPython.display import clear_output

def run_training(
    all_case_dirs,
    allowed_case_txts,
    control_txt,
    model_name,
    *,
    batch_size=4,
    num_workers=8,
    test_size=0.2,
    random_state=41,
    n_epochs=100,
    use_tqdm=False,
):
    """
    Full training loop with your existing model/optimizer/criterion/scheduler.
    Returns (history: dict, saved_model_path: str).
    Requires globals: transform, device, model, optimizer, criterion, scheduler.
    """
    # 1) Paths -> filtered lists
    filtered_case_paths = filter_case_paths(all_case_dirs, allowed_case_txts)
    filtered_control_paths = load_control_paths_from_txt(control_txt)

    # 2) Datasets
    case_ds    = PancreasDataset(filtered_case_paths, transform=transform)
    control_ds = PancreasDataset(filtered_control_paths, transform=transform)

    # 3) Balance controls to #cases (or take all if fewer)
    num_cases = len(case_ds)
    if len(control_ds) >= num_cases:
        selected_control_indices = list(range(num_cases))
        control_subset = Subset(control_ds, selected_control_indices)
        control_paths_selected = [control_ds.paths[i] for i in selected_control_indices]
    else:
        control_subset = control_ds
        control_paths_selected = list(control_ds.paths)

    # 4) Concat & carry .paths
    train_ds = ConcatDataset([case_ds, control_subset])
    train_ds.paths = list(case_ds.paths) + control_paths_selected

    # Counts
    num_controls = len(control_paths_selected)
    print(f"Number of cases used: {num_cases}, Number of controls used: {num_controls}")
    print(f"Total samples: {len(train_ds)}")

    # 5) Labels for stratification: 1=Case, 0=Control
    all_indices = list(range(len(train_ds)))
    all_labels  = [1] * len(case_ds) + [0] * len(control_paths_selected)

    # 6) Split
    train_idx, test_idx = train_test_split(
        all_indices,
        test_size=test_size,
        stratify=all_labels,
        random_state=random_state,
    )

    # Save validation file list alongside control_txt
    test_paths = [train_ds.paths[i] for i in test_idx]
    val_txt_path = os.path.join(
        os.path.dirname(control_txt),
        f"validation_files_{model_name}.txt",
    )
    with open(val_txt_path, "w") as f:
        for path in test_paths:
            f.write(str(path) + "\n")
    print(f"Validation file list saved to {val_txt_path}")

    # Subsets & loaders
    train_subset = Subset(train_ds, train_idx)
    test_subset  = Subset(train_ds, test_idx)
    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=max(4, num_workers),   # try 8 if you have the cores
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
        prefetch_factor=4,
    )
    test_loader  = DataLoader(
        test_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=min(2, num_workers),
        pin_memory=True,
        drop_last=False,
        persistent_workers=True,
        prefetch_factor=2,
    )
    # Split counts
    train_cases    = sum(all_labels[i] == 1 for i in train_idx)
    train_controls = sum(all_labels[i] == 0 for i in train_idx)
    test_cases     = sum(all_labels[i] == 1 for i in test_idx)
    test_controls  = sum(all_labels[i] == 0 for i in test_idx)
    print(f"Train cases: {train_cases}, Train controls: {train_controls}")
    print(f"Test  cases: {test_cases}, Test  controls: {test_controls}")

    # Quick sanity check
    x, y = next(iter(train_loader))
    print(x.shape)  # e.g., torch.Size([B, 2, D, H, W])
    print(x.dtype)
    print(x.min(), x.max())

    # Training state
    scaler = torch.amp.GradScaler('cuda')
    torch.backends.cudnn.benchmark = True

    train_losses, val_losses = [], []
    train_accuracies, val_accuracies = [], []

        # ── curriculum schedule: heavy after warmup; then mix
    warmup_epochs = max(5, n_epochs // 10)   # first 10% (>=5) epochs = light
    heavy_mix_prob = 0.5                      # after warmup: 50% heavy / 50% light

    rng = np.random.default_rng(123)
    def choose_transform(epoch):
        if epoch <= warmup_epochs:
            return light_transform
        # coin flip per-epoch to bias the stream; you can also flip per-batch
        return heavy_transform if rng.random() < heavy_mix_prob else light_transform


    stopper = SmoothedEarlyStopper(
        alpha=0.30,              # smooth out zick-zack
        min_delta_rel=0.01,      # need ≥1% relative improvement to reset patience
        hysteresis_rel=0.005,    # ±0.5% band so tiny dips don't count as "bad"
        patience=10,
        min_epochs_before_stop=max(10, n_epochs // 5),
        cooldown=2,
    )

    for epoch in range(1, n_epochs + 1):
        current_tf = choose_transform(epoch)
        # Propagate transform to base datasets (ConcatDataset wraps these)
        case_ds.transform = current_tf
        control_ds.transform = current_tf
        model.train()
        running_loss = 0.0
        running_acc = 0

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch}/{n_epochs}",
            unit="batch",
            leave=False,
            disable=not use_tqdm,
            miniters=10,
        )
        for batch_idx, (xb, yb) in enumerate(pbar):
            try:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast('cuda'):
                    logits = model(xb)
                    loss = criterion(logits, yb.unsqueeze(1))

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                preds = (logits > 0).long().squeeze(1)
                running_loss += loss.item() * yb.size(0)
                running_acc  += (preds == yb.long()).sum().item()

                avg_loss = running_loss / ((batch_idx + 1) * train_loader.batch_size)
                avg_acc  = running_acc  / ((batch_idx + 1) * train_loader.batch_size)
                current_lr = optimizer.param_groups[0]['lr']
                pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.3f}", lr=f"{current_lr:.6f}")

                if batch_idx % 10 == 0:
                    pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.3f}", lr=f"{current_lr:.6f}")
                    pbar.refresh()

            except RuntimeError as e:
                print(f"Error at batch {batch_idx}: {e}")
                continue

        # Eval
        test_loss = 0.0
        test_acc  = 0
        model.eval()
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for xb, yb in test_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb.unsqueeze(1))

                preds = (logits > 0).long().squeeze(1)
                test_loss += loss.item() * yb.size(0)
                test_acc  += (preds == yb.long()).sum().item()
        model.train()

        test_loss /= len(test_subset)
        test_acc  /= len(test_subset)

        n_train = len(train_subset)
        epoch_acc  = running_acc / n_train
        epoch_loss = running_loss / n_train
        train_losses.append(epoch_loss)
        train_accuracies.append(epoch_acc)
        val_losses.append(test_loss)
        val_accuracies.append(test_acc)
        print(f" → Epoch {epoch} summary — loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}")

        # Live plot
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
            os.makedirs(f"training_images/{model_name}", exist_ok=True)
            fig.savefig(f"training_images/{model_name}/epoch_{epoch}_loss_acc.png", bbox_inches='tight')

        plt.show()
        plt.close(fig)

        print(f" → Validation — loss: {test_loss:.4f}, acc: {test_acc:.4f}")
        print(f" → Training   — loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}")
        min_epochs_before_stop = max(1, n_epochs - 50)  # =150 when n_epochs=200

        should_stop = stopper.step(epoch, test_acc, model)

        if should_stop and epoch >= min_epochs_before_stop:
            print(f"Early stopping at epoch {epoch} "
                f"(min {min_epochs_before_stop} epochs met; best_ema={stopper.best_ema:.4f} @ {stopper.best_epoch}).")
            break

        scheduler.step(test_loss)

    # # Save weights
    # saved_model_path = f"final_models/{model_name}.pth"
    # os.makedirs(os.path.dirname(saved_model_path), exist_ok=True)
    # torch.save(model.state_dict(), saved_model_path)

    saved_model_path = f"final_models/{model_name}_best.pth"
    os.makedirs(os.path.dirname(saved_model_path), exist_ok=True)
    if stopper.best_state is not None:
        torch.save(stopper.best_state, saved_model_path)
    else:
        torch.save(model.state_dict(), saved_model_path)

    history = {
        "train_losses": train_losses,
        "val_losses": val_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
        "val_txt_path": val_txt_path,
        "num_cases": num_cases,
        "num_controls": num_controls,
        "train_cases": train_cases,
        "train_controls": train_controls,
        "test_cases": test_cases,
        "test_controls": test_controls,
    }
    return history, saved_model_path





#Call for all new Controls
history, model_path = run_training(
    all_case_dirs=[
        "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/dx_new",
        "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/dx",
    ],
    allowed_case_txts=[
        "/home/benedikt/Bens_IRP/txt_files/dx_without_predx.txt",
        # "/home/benedikt/Bens_IRP/txt_files/dx_with_predx.txt",
        "/home/benedikt/Bens_IRP/txt_files/dx_new_without_predx.txt",
    ],
    control_txt="/home/benedikt/Bens_IRP/txt_files/control_txt/controls_group_stratified_700_train.txt",
    model_name="3d_resnet_all_new_controls_2_matched_II",
    # optional overrides:
    batch_size=4,
    num_workers=8,
    test_size=0.1,
    random_state=41,
    n_epochs=200,
    use_tqdm=True,
)


# #Call for no new Controls
# history, model_path = run_training(
#     all_case_dirs=[
#         "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/dx_new",
#         "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/dx",
#     ],
#     allowed_case_txts=[
#         "/home/benedikt/Bens_IRP/txt_files/dx_without_predx.txt",
#         # "/home/benedikt/Bens_IRP/txt_files/dx_with_predx.txt",
#         "/home/benedikt/Bens_IRP/txt_files/dx_new_without_predx.txt",
#     ],
#     control_txt="/home/benedikt/Bens_IRP/txt_files/all_controls_025_new_seg.txt",
#     model_name="3d_resnet_no_new_controls_2",
#     # optional overrides:
#     batch_size=4,
#     num_workers=8,
#     test_size=0.1,
#     random_state=41,
#     n_epochs=180,
#     use_tqdm=True,
# )

# #Call for no txt_texts (mixed)
# history, model_path = run_training(
#     all_case_dirs=[
#         "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/dx_new",
#         "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/dx",
#     ],
#     allowed_case_txts=[
#         "/home/benedikt/Bens_IRP/txt_files/dx_without_predx.txt",
#         # "/home/benedikt/Bens_IRP/txt_files/dx_with_predx.txt",
#         "/home/benedikt/Bens_IRP/txt_files/dx_new_without_predx.txt",
#     ],
#     control_txt="/home/benedikt/Bens_IRP/txt_files/all_controls_025_new_seg.txt",
#     model_name="3d_resnet_no_new_controls",
#     # optional overrides:
#     batch_size=4,
#     num_workers=2,
#     test_size=0.2,
#     random_state=41,
#     n_epochs=100,
#     use_tqdm=False,
# )


print("Saved to:", model_path)
print("Val file:", history["val_txt_path"])