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

transform = tio.Compose([
    tio.RandomFlip(axes=('LR',),                p=0.5),
    tio.RandomAffine(
      scales=(0.9, 1.1), degrees=10, 
      translation=5,                            p=0.3
    ),
    tio.RandomNoise(mean=0, std=0.01,            p=0.3),
])

# transform = tio.Compose([
#     # flip left/right half the time
#     tio.RandomFlip(axes=('LR',), p=0.5),

#     # stronger affine: a bit more scale, rotation & translation
#     tio.RandomAffine(
#         scales=(0.85, 1.15),      # ±15% zoom
#         degrees=15,               # ±15° rotation
#         translation=10,           # ±10 voxels shift
#         p=0.5                     # 50% of samples
#     ),

#     # elastic deformation to mimic non-rigid anatomical variation
#     tio.RandomElasticDeformation(
#         num_control_points=7,     # grid of deformations
#         max_displacement=7,       # up to 7 voxels
#         p=0.3                     # 30% of samples
#     ),

#     # boost noise level & frequency
#     tio.RandomNoise(
#         mean=0,
#         std=0.03,                 # std = 3% of intensity range
#         p=0.5                     # half the time
#     ),

#     # smooth low-frequency intensity biases
#     tio.RandomBiasField(
#         coefficients=0.5,         # strength of the field
#         p=0.3
#     ),

#     # random contrast / gamma shifts
#     tio.RandomGamma(
#         log_gamma=(-0.3, 0.3),    # ±30% gamma
#         p=0.3
#     ),
# ])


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

# def filter_case_paths(case_dirs, allowed_txts):
#     """
#     case_dirs: list of dx/dx_new directories
#     allowed_txts: list of txt files containing allowed patient IDs
#     """
#     # load allowed IDs
#     allowed_ids = set()
#     for txt in allowed_txts:
#         with open(txt) as f:
#             for line in f:
#                 allowed_ids.add(line.strip())

#     all_case_files = []
#     filtered_paths = []

#     for d in case_dirs:
#         all_case_files.extend(Path(d).glob("*.npy"))
#         for f in Path(d).glob("*.npy"):
#             name = f.name

#             if name.startswith("Case__"):  # dx_new
#                 pid = name.split("__", 1)[-1].split("_")[0]

#             elif name.startswith("case___"):  # dx
#                 stem = f.stem  # "case___t48XD1q57NWkY5m_01436"
#                 pid = stem.replace("case___", "", 1)
#                 pid = re.sub(r'_\d{5}$', '', pid)  # remove last _xxxxx

#             else:
#                 continue

#             if pid in allowed_ids:
#                 filtered_paths.append(f)

#     print(f"📊 Initial case files: {len(all_case_files)}")
#     print(f"✅ Filtered {len(filtered_paths)} case files from {len(allowed_ids)} allowed patients")

#     return filtered_paths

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




# control_dir  = "/home/benedikt/Bens_IRP/preprocess/binary_stacked/controls_new"

# allowed_txts = [
#     "/home/benedikt/Bens_IRP/txt_files/txt_tests/train_ids.txt"#,
#    # "/home/benedikt/Bens_IRP/txt_files/dx_without_predx.txt"
# ]
# filtered_case_paths = filter_case_paths(all_case_dirs, allowed_txts)

# case_ds = PancreasDataset(filtered_case_paths, transform=None)  # assuming your Dataset supports explicit paths

# control_ds = PancreasDataset(control_dir, transform=None)

# train_ds = ConcatDataset([case_ds, control_ds])
# train_ds.paths = case_ds.paths + control_ds.paths

all_case_dirs = [
    "/home/benedikt/Bens_IRP/preprocess/binary_stacked/dx_new",
    "/home/benedikt/Bens_IRP/preprocess/binary_stacked/dx",
]


control_txt = "/home/benedikt/Bens_IRP/txt_files/all_new_controls.txt"
allowed_case_txts = ["/home/benedikt/Bens_IRP/txt_files/dx_new_without_predx.txt", 
                     "/home/benedikt/Bens_IRP/txt_files/dx_without_predx.txt"]

filtered_case_paths = filter_case_paths(all_case_dirs, allowed_case_txts)
filtered_control_paths = load_control_paths_from_txt(control_txt)

case_ds    = PancreasDataset(filtered_case_paths, transform=None)
control_ds = PancreasDataset(filtered_control_paths, transform=None)

train_ds = ConcatDataset([case_ds, control_ds])
train_ds.paths = case_ds.paths + control_ds.paths



# 4) Count how many of each
num_cases    = len(case_ds)
num_controls = len(control_ds)
print(f"Number of cases: {num_cases}, Number of controls: {num_controls}")
print(f"Total samples: {len(train_ds)}")

# 5) Build your stratification labels
all_indices = list(range(len(train_ds)))
all_labels  = [1] * len(case_ds) + [0] * len(control_ds)  # 1=Case, 0=Control

# 6) Split
train_idx, test_idx = train_test_split(
    all_indices,
    test_size=0.2,
    stratify=all_labels,
    random_state=41
)

train_subset = Subset(train_ds, train_idx)
test_subset  = Subset(train_ds, test_idx)

# DataLoaders
train_loader = DataLoader(train_subset, batch_size=4, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)
test_loader = DataLoader(test_subset, batch_size=4, shuffle=False, num_workers=0, pin_memory=True, drop_last=True)

# build the actual file-paths for each subset
train_paths = [ train_ds.paths[i] for i in train_idx ]
test_paths  = [ train_ds.paths[i] for i in test_idx  ]

# count cases vs controls
train_cases    = sum(all_labels[i] == 1 for i in train_idx)
train_controls = sum(all_labels[i] == 0 for i in train_idx)

test_cases     = sum(all_labels[i] == 1 for i in test_idx)
test_controls  = sum(all_labels[i] == 0 for i in test_idx)


print(f"Train cases: {train_cases}, Train controls: {train_controls}")
print(f"Test  cases: {test_cases}, Test  controls: {test_controls}")


# Verify data shape
x, y = next(iter(train_loader))
print(x.shape)   # Should be: torch.Size([batch_size, 2, D, H, W])
print(x.dtype)   # Should be torch.float32
print(x.min(), x.max())  # Check it’s normalized ~[0,1]

scaler = torch.amp.GradScaler('cuda')
torch.backends.cudnn.benchmark = True

n_epochs = 100
train_losses = []
val_losses = []
train_accuracies = []
val_accuracies = []
use_tqdm = False

for epoch in range(1, n_epochs + 1):
    model.train()
    running_loss = 0.0
    running_acc = 0

    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch}/{n_epochs}",
        unit="batch",
        leave=False,
        disable=not use_tqdm,
        miniters=10,  # redraw only every 10 batches
        )
    for batch_idx, (x, y) in enumerate(pbar):
        try:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                logits = model(x)
                loss = criterion(logits, y.unsqueeze(1))

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            preds = (logits > 0).long().squeeze(1)
            running_loss += loss.item() * y.size(0)
            running_acc += (preds == y.long()).sum().item()

            avg_loss = running_loss / ((batch_idx + 1) * train_loader.batch_size)
            avg_acc = running_acc / ((batch_idx + 1) * train_loader.batch_size)
            current_lr = optimizer.param_groups[0]['lr']
            pbar.set_postfix(loss=f"{avg_loss:.4f}", acc=f"{avg_acc:.3f}", lr=f"{current_lr:.6f}")

            if batch_idx % 10 == 0:
                pbar.set_postfix(
                    loss=f"{avg_loss:.4f}",
                    acc =f"{avg_acc:.3f}",
                    lr  =f"{current_lr:.6f}"
                )
                pbar.refresh()

        except RuntimeError as e:
            print(f"Error at batch {batch_idx}: {e}")
            continue

    test_loss = 0.0
    test_acc = 0

    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast('cuda'):
                logits = model(x)
                loss = criterion(logits, y.unsqueeze(1))

            preds = (logits > 0).long().squeeze(1)
            test_loss += loss.item() * y.size(0)
            test_acc += (preds == y.long()).sum().item()

    test_loss /= len(test_subset)
    test_acc /= len(test_subset)

    n_train_samples = len(train_subset)
    epoch_acc  = running_acc / n_train_samples
    epoch_loss = running_loss / n_train_samples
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
        os.makedirs("training_images/all_new_controls", exist_ok=True)
        fig.savefig(f"training_images/all_new_controls/epoch_{epoch}_loss_acc.png", bbox_inches='tight')

    plt.show()
    plt.close(fig)

    print(f" → Validation — loss: {test_loss:.4f}, acc: {test_acc:.4f}")
    print(f" → Training   — loss: {epoch_loss:.4f}, acc: {epoch_acc:.4f}")
    scheduler.step(test_loss)

torch.save(model.state_dict(), "saved_models/3d_resnet_all_new_controls_2.pth")

