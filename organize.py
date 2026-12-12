import re
import shutil
from pathlib import Path

# Folder sumber tempat file .mp4 berada
SOURCE_FOLDER = Path("test_f1_eksternal")

# Folder tujuan "dataset" (sesuaikan path-nya jika berada di lokasi lain)
DATASET_FOLDER = Path("dataset")

# Ubah menjadi False jika sudah yakin dan ingin memindahkan file sungguhan
DRY_RUN = False

# Mencocokkan file hasil rename: peraga_5_<KATA>_<01-10>.mp4
RENAMED_PATTERN = re.compile(r"^peraga_5_(.+?)_(0[1-9]|10)\.mp4$", re.IGNORECASE)


def organize_dataset(source_dir: Path, dataset_dir: Path, dry_run: bool = True) -> None:
    if not source_dir.exists() or not source_dir.is_dir():
        print(f"Folder sumber tidak ditemukan: {source_dir}")
        return

    moved = 0
    skipped = 0

    for file_path in sorted(source_dir.iterdir()):
        if not file_path.is_file():
            continue

        match = RENAMED_PATTERN.match(file_path.name)
        if not match:
            continue

        kata_raw, formatted_id = match.groups()
        # Sesuaikan dengan nama subfolder di dataset (umumnya huruf kapital, misal AKU, APA)
        kata_folder = kata_raw.upper()

        target_dir = dataset_dir / kata_folder
        target_path = target_dir / file_path.name

        if target_path.exists():
            print(f"Lewati (sudah ada di tujuan): {file_path.name} -> {target_path}")
            skipped += 1
            continue

        moved += 1
        if dry_run:
            print(f"[SIMULASI] {file_path.name}  -->  {target_path}")
        else:
            target_dir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(file_path), str(target_path))
            print(f"[DIPINDAH] {file_path.name}  -->  {target_path}")

    print("-" * 60)
    print(f"Total diproses: {moved} | Dilewati: {skipped} | Mode simulasi: {dry_run}")


if __name__ == "__main__":
    organize_dataset(SOURCE_FOLDER, DATASET_FOLDER, dry_run=DRY_RUN)