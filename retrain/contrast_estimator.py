# save as run_c2c_phase_list.py
import subprocess, sys, pathlib, shlex

def run_one(path, out_root):
    p = pathlib.Path(path.strip())
    if not p.exists():
        print(f"[skip] not found: {p}")
        return 1
    out_dir = pathlib.Path(out_root) / p.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = f'bin/C2C contrast_phase --input_path "{p}" --output_path "{out_dir}"'
    print(f"[run] {cmd}")
    return subprocess.call(cmd, shell=True)

def main():
    if len(sys.argv) < 3:
        print("Usage: python run_c2c_phase_list.py <list.txt> <output_root>")
        sys.exit(1)
    list_file = pathlib.Path(sys.argv[1])
    out_root = pathlib.Path(sys.argv[2])
    out_root.mkdir(parents=True, exist_ok=True)

    fails = []
    for line in list_file.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        rc = run_one(line, out_root)
        if rc != 0:
            fails.append((line, rc))

    if fails:
        print("\nSome items failed:")
        for path, rc in fails:
            print(f"  {path} -> exit {rc}")
    else:
        print("\nAll items completed.")

if __name__ == "__main__":
    main()