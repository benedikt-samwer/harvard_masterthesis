import os
import numpy as np
import SimpleITK as sitk
import scipy.ndimage
from tqdm import tqdm
import pandas as pd
from skimage.morphology import binary_closing, remove_small_objects
import torch
import torch.nn.functional as F
import nibabel as nib
import matplotlib.pyplot as plt

# === Helper functions (unchanged) ===

def resample_sitk(img: sitk.Image,
                  target_spacing: tuple[float, float, float],
                  is_label: bool = False) -> sitk.Image:
    original_spacing = img.GetSpacing()
    original_size    = img.GetSize()
    new_size = [
        int(round(original_size[i] * (original_spacing[i] / target_spacing[i])))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetInterpolator(sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear)
    return resampler.Execute(img)

def extract_bounding_box(mask, label=2, margin=10):
    coords = np.argwhere(mask == label)
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0) + 1
    min_coords = np.maximum(min_coords - margin, 0)
    max_coords = np.minimum(max_coords + margin, mask.shape)
    return tuple(slice(minc, maxc) for minc, maxc in zip(min_coords, max_coords))

def crop_and_pad(volume, target_shape, pad_value=0):
    shape = np.array(volume.shape)
    tgt   = np.array(target_shape)
    center = shape // 2
    half   = tgt // 2
    starts = center - half
    ends   = starts + tgt

    slices = []
    pads   = []
    for i in range(3):
        s, e, dim = starts[i], ends[i], shape[i]
        src_s = max(s, 0)
        src_e = min(e, dim)
        slices.append(slice(src_s, src_e))
        pad_before = max(0, 0 - s)
        pad_after  = max(0, e - dim)
        pads.append((pad_before, pad_after))

    cropped = volume[slices[0], slices[1], slices[2]]
    return np.pad(cropped, pads, mode='constant', constant_values=pad_value)

def resize_to_target(volume, target_shape):
    return crop_and_pad(volume, target_shape, pad_value=volume.mean())

def resize_mask_to_target(mask, target_shape):
    return crop_and_pad(mask,   target_shape, pad_value=0)

def window_and_normalize(ct, center=75, width=250):
    min_hu = center - width / 2
    max_hu = center + width / 2
    clipped = np.clip(ct, min_hu, max_hu)
    return (clipped - min_hu) / (max_hu - min_hu)

def resize_or_pad(volume, target_shape, is_label=False):
    factors = [t/s for s,t in zip(volume.shape, target_shape)]
    order   = 0 if is_label else 1
    vol_z   = scipy.ndimage.zoom(volume, zoom=factors, order=order)
    out = np.zeros(target_shape, dtype=vol_z.dtype)
    mins = [min(vol_z.shape[i], target_shape[i]) for i in range(3)]
    src_slices = tuple(slice(0, m) for m in mins)
    dst_slices = tuple(slice(0, m) for m in mins)
    out[dst_slices] = vol_z[src_slices]
    return out

# === Main preprocessing function ===
def preprocess(
    ct_root: str,
    seg_root: str,
    output_folder: str,
    output_status: str,
    target_spacing: tuple[float,float,float],
    target_shape: tuple[int,int,int],
    pancreas_label: int = 1,
    margin: int = 2,
    limit: int | None = None,
    merge_tumor: bool = False
) -> list[float]:
    """
    Walk seg_root for *_scan_seg.nii.gz masks, pair each with the matching
    CT under ct_root, resample → crop to pancreas_label (+margin) → pad/resize →
    window/normalize → save two‐channel binary & voxel stacks in
        output_folder/{binary_stacked,voxels_stacked}/dx_new/Case__*.npy
    """
    # set up single-output dirs
    bin_dir = os.path.join(output_folder, "binary_stacked", output_status)
    vox_dir = os.path.join(output_folder, "voxels_stacked", output_status)
    os.makedirs(bin_dir, exist_ok=True)
    os.makedirs(vox_dir, exist_ok=True)

    pad_fracs = []
    count     = 0

    for root, _, files in os.walk(seg_root):
        for seg_fname in files:
            print(f"Processing {seg_fname}...")
            if not seg_fname.endswith("_scan_seg.nii.gz"):
                continue
            if limit is not None and count >= limit:
                break

            seg_path = os.path.join(root, seg_fname)
            # derive CT path by mirroring the relative structure
            rel    = os.path.relpath(seg_path, seg_root)
            ct_rel = rel.replace("_scan_seg.nii.gz", "_scan.nii.gz")
            ct_path= os.path.join(ct_root, ct_rel)

            if not os.path.exists(ct_path):
                print(f"Skipping {seg_fname}: missing CT → {ct_path}")
                continue

            # ─── LOAD & THRESHOLD ───
            ct_img  = sitk.ReadImage(ct_path)
            seg_img = sitk.ReadImage(seg_path)
            # keep both pancreas(1) & tumor(2) as mask=1
            seg_img = sitk.BinaryThreshold(seg_img, 1, 2, 1, 0)

            # ─── RESAMPLE ───
            if not np.allclose(ct_img.GetSpacing(), target_spacing, atol=1e-3):
                ct_img  = resample_sitk(ct_img,  target_spacing, is_label=False)
                seg_img = resample_sitk(seg_img, target_spacing, is_label=True)

            # ─── TO NUMPY ───
            ct_np  = sitk.GetArrayFromImage(ct_img).transpose(2,1,0)
            seg_np = sitk.GetArrayFromImage(seg_img).transpose(2,1,0)

            # optional: fold tumor→pancreas if you really only want label==1
            if merge_tumor:
                seg_np[seg_np == 2] = pancreas_label

            # skip empty masks
            if not np.any(seg_np == pancreas_label):
                print(f"Skipping {seg_fname}: no voxels == {pancreas_label}")
                continue

            # ─── CROP TO BBOX (+margin) ───
            bbox   = extract_bounding_box(seg_np, label=pancreas_label, margin=margin)
            ct_bb  = ct_np[bbox]
            seg_bb = (seg_np[bbox] == pancreas_label).astype(np.uint8)

            # record padding fraction
            bbox_voxels   = np.prod(ct_bb.shape)
            target_voxels = np.prod(target_shape)
            pad_fracs.append(
                max(0, target_voxels - bbox_voxels) / target_voxels
            )

            # ─── PAD or RESIZE TO target_shape ───
            if any(s>t for s,t in zip(ct_bb.shape, target_shape)):
                ct_resized  = resize_to_target(ct_bb,      target_shape)
                seg_resized = resize_mask_to_target(seg_bb, target_shape)
            else:
                pad_width   = [
                    ((t - s)//2, t - s - (t - s)//2)
                    for s,t in zip(ct_bb.shape, target_shape)
                ]
                ct_resized  = np.pad(
                    ct_bb, pad_width, mode='constant',
                    constant_values=ct_bb.mean()
                )
                seg_resized = np.pad(
                    seg_bb, pad_width, mode='constant', constant_values=0
                )

            # ─── WINDOW & NORMALIZE ───
            ct_final = window_and_normalize(ct_resized)

            # ─── STACK CHANNELS & SAVE ───
            merged_binary = np.stack([ct_final, seg_resized], axis=0).astype(np.float32)
            merged_voxel  = np.stack([ct_final, ct_final * seg_resized], axis=0).astype(np.float32)

            case_id  = seg_fname.replace("_scan_seg.nii.gz", "")
            out_name = f"Case__{case_id}.npy"

            np.save(os.path.join(bin_dir, out_name), merged_binary)
            # np.save(os.path.join(vox_dir, out_name), merged_voxel)

            count += 1

    # histogram of pad fractions (optional)
    plt.hist(pad_fracs, bins=20)
    plt.xlabel("Padding fraction")
    plt.ylabel("Number of scans")
    plt.show()

    print(f"\nDone! Processed {count} cases.")
    print(f" → Binary stacks: {bin_dir}")
    print(f" → Voxel  stacks: {vox_dir}")
    return pad_fracs


# if __name__ == "__main__":
#     CT_ROOT   = "/home/jupyter/dataset/pdac_datasets/deid_datasets/ai_pipeline_results/dcm2nifti/pre_diagnosis_scans"
#     SEG_ROOT  = "/home/benedikt/Bens_IRP/ct_segmentation/new_pre_dx_segmentations"
#     OUTPUT    = "/home/jupyter/dataset/additional_datasets"
#     OUTPUT_STATUS = "pre_dx_new"  # e.g. "dx_new" or "pre_dx_new"
#     SPACING   = (0.8, 0.8, 2.5)
#     SHAPE     = (192, 128, 64)

#     preprocess(
#         ct_root=CT_ROOT,
#         seg_root=SEG_ROOT,
#         output_folder=OUTPUT,
#         output_status=OUTPUT_STATUS,
#         target_spacing=SPACING,
#         target_shape=SHAPE,
#         pancreas_label=1,
#         margin=1,
#         limit=None,
#         merge_tumor=True
#     )


    CT_ROOT   = "/home/benedikt/Bens_IRP/preprocess/binary_stacked/archive/old_dx"#/home/jupyter/dataset/pdac_datasets/deid_datasets/ai_pipeline_results/dcm2nifti/at_diagnosis_scans"
    SEG_ROOT  = "/home/benedikt/Bens_IRP/preprocess/binary_stacked/archive/old_dx_segmentations" #"/home/benedikt/Bens_IRP/ct_segmentation/new_dx_segmentations"
    OUTPUT    = "/home/benedikt/Bens_IRP/preprocess/binary_stacked/archive"
    OUTPUT_STATUS = "dx_new"  # e.g. "dx_new" or "pre_dx_new"
    SPACING   = (0.8, 0.8, 2)
    SHAPE     = (192, 128, 64)

    preprocess(
        ct_root=CT_ROOT,
        seg_root=SEG_ROOT,
        output_folder=OUTPUT,
        output_status=OUTPUT_STATUS,
        target_spacing=SPACING,
        target_shape=SHAPE,
        pancreas_label=1,
        margin=1,
        limit=None,
        merge_tumor=True
    )