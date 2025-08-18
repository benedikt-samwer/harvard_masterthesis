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
import os
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from tqdm import tqdm

def preprocess_controls(
    txt_file: str,
    output_folder: str,
    target_spacing: tuple[float, float, float],
    target_shape: tuple[int, int, int],
    pancreas_label: int = 1,
    margin: int = 2,
    limit: int | None = None,
    merge_tumor: bool = False
) -> list[float]:
    """
    Preprocesses control CT+seg pairs from a text file.
    Each line in txt_file should have just:
      <ct_path>
    Segmentation paths are inferred automatically.
    Dumps npy files into controls/ under output_folder.
    """
    # build output dirs
    binary_root = os.path.join(output_folder, "binary_stacked_025_new_seg", "controls_new")
    voxels_root = os.path.join(output_folder, "voxels_stacked_025_new_seg", "controls_new")
    os.makedirs(binary_root, exist_ok=True)
    os.makedirs(voxels_root, exist_ok=True)

    # read CT paths
    with open(txt_file) as f:
        ct_files = [line.strip() for line in f if line.strip()]

    pad_fracs = []
    count = 0

    for ct_file in tqdm(ct_files):
        if limit is not None and count >= limit:
            break
        if not os.path.exists(ct_file):
            print(f"Skipping {ct_file} (missing CT)")
            continue

        # construct seg path
        rel_path = os.path.relpath(ct_file, "/home/jupyter/dataset/bc2012/image_dataset/cohorts/bc2012/deid_dcm2nifti")
        seg_file = os.path.join(
            "/home/benedikt/Bens_IRP/ct_segmentation/new_bc_2012_segmentations",
            os.path.dirname(rel_path),
            os.path.basename(ct_file).replace(".nii.gz", "_seg.nii.gz")
        )

        if not os.path.exists(seg_file):
            print(f"Skipping {ct_file} (missing segmentation at {seg_file})")
            continue

        # unique name for outputs
        patient_id = os.path.basename(ct_file).replace(".nii.gz", "")
        fname   = f"control__{patient_id}.npy"
        out_bin = os.path.join(binary_root, fname)
        out_vox = os.path.join(voxels_root, fname)

        # ✅ skip if already preprocessed
        if os.path.exists(out_bin): #and os.path.exists(out_vox):
            print(f"Skipping {patient_id} (already preprocessed: {out_bin})")
            continue

        # read images
        ct_sitk  = sitk.ReadImage(ct_file)
        seg_sitk = sitk.ReadImage(seg_file)
        seg_sitk = sitk.BinaryThreshold(seg_sitk, 1, 2, 1, 0)  # keep pancreas only

        # resample if needed
        if not np.allclose(ct_sitk.GetSpacing(), target_spacing, atol=1e-3):
            ct_sitk  = resample_sitk(ct_sitk, target_spacing, is_label=False)
            seg_sitk = resample_sitk(seg_sitk, target_spacing, is_label=True)

        ct_np  = sitk.GetArrayFromImage(ct_sitk).transpose(2,1,0)
        seg_np = sitk.GetArrayFromImage(seg_sitk).transpose(2,1,0)

        # optionally merge tumor into pancreas
        if merge_tumor:  
            seg_np[seg_np == 2] = pancreas_label

        coords = np.argwhere(seg_np == pancreas_label)
        if coords.size == 0:
            print(f"\n Skipping {ct_file} (no pancreas voxels found)")
            continue
        
                # crop to pancreas bbox
        try:
            bbox = extract_bounding_box(seg_np, label=pancreas_label, margin=margin)
        except Exception as e:
            print(f"\n Skipping {seg_file} due to error: {e}")
            continue
        # bbox    = extract_bounding_box(seg_np, label=pancreas_label, margin=margin)
        ct_bb   = ct_np[bbox]
        seg_bb  = (seg_np[bbox] == pancreas_label).astype(np.uint8)
        # compute pad fraction
        bbox_voxels   = np.prod(ct_bb.shape)
        target_voxels = np.prod(target_shape)
        pad_voxels    = max(0, target_voxels - bbox_voxels)
        pad_fracs.append(pad_voxels / target_voxels)

        # resize or pad
        if any(s > t for s,t in zip(ct_bb.shape, target_shape)):
            ct_resized     = resize_to_target(ct_bb,      target_shape)
            seg_resized_nn = resize_mask_to_target(seg_bb, target_shape)
        else:
            pad_width = [((t - s)//2, t - s - (t - s)//2) for s,t in zip(ct_bb.shape,target_shape)]
            ct_resized     = np.pad(ct_bb, pad_width, mode='constant', constant_values=ct_bb.mean())
            seg_resized_nn = np.pad(seg_bb, pad_width, mode='constant', constant_values=0)

        # normalize
        ct_final = window_and_normalize(ct_resized)

        # build channels and save
        merged_binary = np.stack([ct_final, seg_resized_nn], axis=0).astype(np.float32)
        #merged_voxel  = np.stack([ct_final, ct_final * seg_resized_nn], axis=0).astype(np.float32)

        # unique name based on file stem
        #patient_id = os.path.basename(ct_file).replace(".nii.gz", "")
        #fname   = f"control__{patient_id}.npy"
        #out_bin = os.path.join(binary_root, fname)
        # out_vox = os.path.join(voxels_root, fname)

        np.save(out_bin, merged_binary)
        # np.save(out_vox, merged_voxel)

    # histogram
    plt.hist(pad_fracs, bins=20)
    plt.xlabel("Padding fraction")
    plt.ylabel("Number of scans")
    plt.show()

    print(f"\n✅ All done! Preprocessed {count} controls → {output_folder}")
    return pad_fracs


# === Example usage ===
if __name__ == "__main__":
    TXT_PATH    = "/home/benedikt/Bens_IRP/ct_segmentation/file_paths_bc_2012_segmented_vol.txt"
    OUTPUT      = "/home/jupyter/dataset/additional_datasets"
    SPACING     = (0.8, 0.8, 2.5)
    SHAPE       = (192, 128, 64)
    LABEL       = 1
    MARGIN      = 1
    LIMIT       = None   # or None to process all

    preprocess_controls(
        txt_file=TXT_PATH,
        output_folder=OUTPUT,
        target_spacing=SPACING,
        target_shape=SHAPE,
        pancreas_label=LABEL,
        margin=MARGIN,
        limit=LIMIT,
        merge_tumor=True  # for controls this should stay False
    )
