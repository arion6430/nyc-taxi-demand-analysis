import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parents[2]))
from config import TLC_BASE_URL, DATA_RAW_DIR


def build_url(year: int, month: int) -> str:
    return f"{TLC_BASE_URL}/yellow_tripdata_{year}-{month:02d}.parquet"


def download_month(year: int, month: int, dest_dir: Path, force: bool = False) -> Path:
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"yellow_tripdata_{year}-{month:02d}.parquet"

    if dest.exists() and not force:
        print(f"  [skip] {dest.name} already exists")
        return dest

    url = build_url(year, month)
    resp = requests.get(url, stream=True, timeout=120)
    resp.raise_for_status()

    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(
        desc=dest.name, total=total, unit="B", unit_scale=True, leave=False
    ) as bar:
        for chunk in resp.iter_content(chunk_size=1 << 20):
            f.write(chunk)
            bar.update(len(chunk))

    return dest


def download_all(
    year: int,
    months: list[int],
    dest_dir: Path = DATA_RAW_DIR,
    max_workers: int = 4,
) -> list[Path]:
    paths = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(download_month, year, m, dest_dir): m for m in months
        }
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Downloading TLC data"):
            m = futures[fut]
            try:
                paths.append(fut.result())
            except Exception as e:
                print(f"  [error] month {m:02d}: {e}")

    paths.sort()
    print(f"\nDownloaded {len(paths)}/{len(months)} files to {dest_dir}")
    return paths
