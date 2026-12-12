import re
from pathlib import Path

# Ubah ke path folder tempat file .mp4 berada, atau gunakan "." jika satu folder dengan script
FOLDER_PATH = Path("test_f1_eksternal")

# Jika ingin langsung rename tanpa simulasi, ubah menjadi False
DRY_RUN = False

# Pola nama file asli: <KATA>_<ID>.mp4 (contoh: AKU_01.mp4 atau BAGAIMANA_10.mp4)
PATTERN = re.compile(r"^([A-Za-z0-9-]+)_(\d{1,2})\.mp4$", re.IGNORECASE)


def rename_videos(folder: Path, dry_run: bool = True) -> None:
    if not folder.exists() or not folder.is_dir():
        print(f"Folder tidak ditemukan: {folder}")
        return

    matched = 0
    skipped = 0

    for file_path in sorted(folder.iterdir()):
        if not file_path.is_file():
            continue

        match = PATTERN.match(file_path.name)
        if not match:
            skipped += 1
            continue

        kata, raw_id = match.groups()
        id_num = int(raw_id)

        # Pastikan id berada pada rentang 01 sampai 10 sesuai kebutuhan
        if not (1 <= id_num <= 10):
            print(f"Lewati (ID di luar 01-10): {file_path.name}")
            skipped += 1
            continue

        formatted_id = f"{id_num:02d}"
        new_name = f"peraga_5_{kata}_{formatted_id}.mp4"
        new_path = file_path.with_name(new_name)

        if new_path.exists() and new_path != file_path:
            print(f"Lewati (target sudah ada): {file_path.name} -> {new_name}")
            skipped += 1
            continue

        matched += 1
        if dry_run:
            print(f"[SIMULASI] {file_path.name}  -->  {new_name}")
        else:
            file_path.rename(new_path)
            print(f"[RENAMED]  {file_path.name}  -->  {new_name}")

    print("-" * 50)
    print(f"Total diproses: {matched} | Dilewati: {skipped} | Mode simulasi: {dry_run}")


if __name__ == "__main__":
    rename_videos(FOLDER_PATH, dry_run=DRY_RUN)