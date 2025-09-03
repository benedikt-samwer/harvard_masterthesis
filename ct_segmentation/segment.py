#!/usr/bin/env python3
import os
import json
import importlib
import torch
import time
from torch import amp
import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter
from datetime import datetime
from zoneinfo import ZoneInfo
boston_tz = ZoneInfo("America/New_York")
#import logging


# -------- CONFIG --------
base        = "/home/benedikt/Bens_IRP/ct_segmentation"
plans_path  = os.path.join(base, "nnUNetPlans.json")
weights_path= os.path.join(base, "checkpoint_final.pth")
txt_file    = "/home/benedikt/Bens_IRP/new_controls/selected_bc2012_not_segmented.txt"

# logging.basicConfig(
#     filename=os.path.join(base, 'output_unprocessed_U01.log'),
#     level=logging.INFO,
#     format='%(asctime)s %(message)s'
# )
# logger = logging.getLogger()

# root where all scans live, to compute relative paths
scan_root   = "/home/jupyter/dataset/bc2012/image_dataset/cohorts/bc2012/deid_dcm2nifti"
out_dir     = "/home/jupyter/dataset/additional_datasets/binary_stacked_025_new_seg/controls_new" #os.path.join(base, "new_bc_2012_segmentations")

device      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
overlap     = 0.5
batch_size  = 8

# -------- HELPERS --------
def sitk_resample(img, out_spacing_xyz, is_label=False):
    orig_sp = img.GetSpacing()
    orig_sz = img.GetSize()
    out_sz = [int(round(orig_sz[i] * (orig_sp[i] / out_spacing_xyz[i]))) for i in range(3)]
    rs = sitk.ResampleImageFilter()
    interp = sitk.sitkNearestNeighbor if is_label else sitk.sitkBSpline
    rs.SetInterpolator(interp)
    rs.SetOutputSpacing(out_spacing_xyz)
    rs.SetSize(out_sz)
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetOutputDirection(img.GetDirection())
    rs.SetDefaultPixelValue(0)
    return rs.Execute(img)

def sitk_resample_to_reference(img, reference, is_label=False):
    rs = sitk.ResampleImageFilter()
    rs.SetReferenceImage(reference)
    interp = sitk.sitkNearestNeighbor if is_label else sitk.sitkBSpline
    rs.SetInterpolator(interp)
    rs.SetDefaultPixelValue(0)
    return rs.Execute(img)

def ct_normalize(arr):
    arr = np.clip(arr, -1000, 1000)
    m, s = arr.mean(), arr.std() + 1e-8
    return (arr - m) / s

def compute_starts(total, size, stride):
    starts = list(range(0, total - size + 1, stride))
    if starts[-1] != total - size:
        starts.append(total - size)
    return starts

def make_gaussian_weight(patch_zyx, sigma_scale=0.25):
    gm = np.zeros(patch_zyx, np.float32)
    center = tuple(s//2 for s in patch_zyx)
    gm[center] = 1.0
    sigmas = [s * sigma_scale for s in patch_zyx]
    gm = gaussian_filter(gm, sigma=sigmas, mode='constant', truncate=2)
    return gm / gm.max()

def sliding_window_batched(model, vol_np, patch_zyx, overlap, batch_size):
    start = time.time()
    C, Z, Y, X = vol_np.shape
    pz, py, px = patch_zyx
    sz, sy, sx = [max(1, int(p*(1-overlap))) for p in patch_zyx]
    pad_z, pad_y, pad_x = pz//2, py//2, px//2

    vol_pad = np.pad(vol_np,
                     [(0,0),(pad_z,pad_z),(pad_y,pad_y),(pad_x,pad_x)],
                     mode='reflect')
    _, Zp, Yp, Xp = vol_pad.shape

    z_starts = compute_starts(Zp, pz, sz)
    y_starts = compute_starts(Yp, py, sy)
    x_starts = compute_starts(Xp, px, sx)
    coords   = [(z0, y0, x0) for z0 in z_starts for y0 in y_starts for x0 in x_starts]

    prob_sum, weight_sum = None, None
    gw = make_gaussian_weight((pz,py,px))

    for i in range(0, len(coords), batch_size):
        if time.time() - start > 200:  # hard cap for this call
            raise TimeoutError("scan exceeded 200s")
        batch = coords[i:i+batch_size]
        patches = [vol_pad[:, z:z+pz, y:y+py, x:x+px] for (z,y,x) in batch]
        inp = torch.from_numpy(np.stack(patches)).float().to(device)  # (B,C,pz,py,px)
        with torch.no_grad(), amp.autocast(device_type='cuda'):
            logits = model(inp)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()

        for j, (z0,y0,x0) in enumerate(batch):
            single = probs[j]
            if prob_sum is None:
                nC = single.shape[0]
                prob_sum   = np.zeros((nC, Zp, Yp, Xp), np.float32)
                weight_sum = np.zeros((Zp, Yp, Xp),     np.float32)
            prob_sum[:, z0:z0+pz, y0:y0+py, x0:x0+px] += single * gw[None]
            weight_sum[z0:z0+pz, y0:y0+py, x0:x0+px]  += gw

    prob_sum   /= weight_sum[None]
    z1, y1, x1 = pad_z, pad_y, pad_x
    return prob_sum[:, z1:z1+Z, y1:y1+Y, x1:x1+X]

def resolve_str_to_obj(s):
    if s is None or not isinstance(s, str):
        return s
    mod, cls = s.rsplit(".", 1)
    return getattr(importlib.import_module(mod), cls)

def load_state(path):
    try:
        st = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        st = torch.load(path, map_location=device)
    if isinstance(st, dict):
        for k in ("state_dict","model_state_dict","network_weights"):
            if k in st:
                st = st[k]; break
    if any(k.startswith("module.") for k in st.keys()):
        st = {k.replace("module.","",1):v for k,v in st.items()}
    return st

# -------- LOAD MODEL --------
with open(plans_path, "r") as f:
    plans = json.load(f)
stage = plans["configurations"]["3d_fullres"]
spacing_zyx = stage["spacing"]
patch_zyx   = stage["patch_size"]
arch_path   = stage["architecture"]["network_class_name"]
arch_kwargs = stage["architecture"]["arch_kwargs"].copy()
arch_kwargs.update(input_channels=1, num_classes=5)

for k in ("conv_op","norm_op","dropout_op","nonlin"):
    if k in arch_kwargs:
        arch_kwargs[k] = resolve_str_to_obj(arch_kwargs[k])

mod_name, cls_name = arch_path.rsplit(".",1)
Arch = getattr(importlib.import_module(mod_name), cls_name)
model = Arch(**arch_kwargs).to(device)
state = load_state(weights_path)
model.load_state_dict(state, strict=True)
model.eval()

# -------- BATCH INFERENCE --------
os.makedirs(out_dir, exist_ok=True)
with open(txt_file) as f:
    scans = [l.strip() for l in f if l.strip()]
#print(f"Found {len(scans)} scans to process.", flush=True)
print(f"Found {len(scans)} scans to process.")
for img_p in scans:
    # start timing this scan
    start_time = time.time()
    # preserve folder structure
    rel = os.path.relpath(img_p, scan_root)
    # build output path with "_pred" suffix
    rel_base, ext = os.path.splitext(rel)
    if ext == ".gz" and rel_base.endswith(".nii"):
        rel_base = rel_base[:-4]
        ext = ".nii.gz"
    out_p = os.path.join(out_dir, rel_base + "_seg" + ext)
    os.makedirs(os.path.dirname(out_p), exist_ok=True)
    # skip if segmentation already exists
    if os.path.exists(out_p):
        print(f"⏭️  Skipping {os.path.basename(img_p)} → existing {out_p}")
        continue

    # read & preprocess
    itk = sitk.ReadImage(img_p)
    spacing_xyz = (spacing_zyx[2], spacing_zyx[1], spacing_zyx[0])
    res = sitk_resample(itk, spacing_xyz, is_label=False)
    vol = sitk.GetArrayFromImage(res).astype(np.float32)[None]
    vol = ct_normalize(vol)

    # inference with dynamic fallback on OOM and CPU fallback if needed
    try:
        probs = sliding_window_batched(model, vol, patch_zyx, overlap, batch_size)
    except TimeoutError as te:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"⏱️ Timeout on {os.path.basename(img_p)}: {te}. Skipping.")
        continue
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            torch.cuda.empty_cache()
            print(f"⚠️  GPU OOM on {os.path.basename(img_p)}, retrying with batch_size=1")
            try:
                probs = sliding_window_batched(model, vol, patch_zyx, overlap, 1)
            except RuntimeError as e2:
                if 'out of memory' in str(e2).lower():
                    torch.cuda.empty_cache()
                    print(f"⚠️  GPU OOM on batch_size=1 for {os.path.basename(img_p)}, falling back to CPU")
                    # run this scan on CPU
                    model_cpu = model.to('cpu')
                    probs = sliding_window_batched(model_cpu, vol, patch_zyx, overlap, 1)
                    # move model back to GPU for subsequent scans
                    model.to(device)
                else:
                    raise
        else:
            raise
    seg   = np.argmax(probs, axis=0).astype(np.uint8)

        # Turn numpy → SimpleITK label image
    seg_itk = sitk.GetImageFromArray(seg)     # <-- make this
    seg_itk.CopyInformation(res)              # copy the resampled spacing/origin

    # Resample it back onto the original CT grid
    seg_back = sitk_resample_to_reference(seg_itk, itk, is_label=True)

    # Save
    sitk.WriteImage(seg_back, out_p)
    del vol, probs, seg, seg_itk, seg_back
    torch.cuda.empty_cache()
    elapsed = time.time() - start_time
    print(
        f"[{datetime.now(boston_tz).strftime('%Y-%m-%d %H:%M:%S')}] "
        f"✅ {os.path.basename(img_p)} → {out_p} (took {elapsed:.2f}s)"
    )