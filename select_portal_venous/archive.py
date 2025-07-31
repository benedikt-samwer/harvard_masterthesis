#!/usr/bin/env python3
import os
import tarfile

# — CONFIGURE —
LIST_FILE = "/home/jupyter/dataset/bc2012/image_dataset/cohorts/pre_diagnostic_cohort/likely_portal_venous_paths_with_largest.txt"
ARCHIVE_NAME = "portal_venous_selection.tar.gz"

def main():
    # 1) Read all the paths
    with open(LIST_FILE, "r") as f:
        paths = [line.strip() for line in f if line.strip()]

    total = len(paths)
    print(f"Starting archive of {total} files into {ARCHIVE_NAME}", flush=True)

    # 2) Build the tar.gz
    with tarfile.open(ARCHIVE_NAME, "w:gz") as tar:
        for idx, path in enumerate(paths, start=1):
            if os.path.exists(path):
                arcname = path.lstrip(os.sep)  # strip leading slash
                tar.add(path, arcname=arcname)
                print(f"[{idx}/{total}] Added: {arcname}", flush=True)
            else:
                print(f"[{idx}/{total}] WARNING: not found: {path}", flush=True)

    print("Archive complete!", flush=True)

if __name__ == "__main__":
    main()
