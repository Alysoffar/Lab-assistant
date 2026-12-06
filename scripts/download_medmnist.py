"""Fast, resilient downloader for MedMNIST (PneumoniaMNIST & PathMNIST/BreastMNIST) and BreakHis."""

from __future__ import annotations

import io
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from PIL import Image

MAX_SHARD_BYTES = 35_000_000  # Up to 35 MB per shard (downloads in ~5-10s)


def _get_with_retry(client: httpx.Client, url: str, retries: int = 4) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url)
            resp.raise_for_status()
            return resp
        except (httpx.HTTPError, OSError) as exc:
            last_exc = exc
            time.sleep(0.8 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def _parquet_to_arrays(parquet_bytes: bytes, max_rows: int = 3000) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_parquet(io.BytesIO(parquet_bytes))
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42)

    img_col = "image" if "image" in df.columns else df.columns[0]
    lbl_col = "label" if "label" in df.columns else ("labels" if "labels" in df.columns else df.columns[1])

    imgs: list[np.ndarray] = []
    lbls: list[int] = []
    for _, row in df.iterrows():
        img_cell = row[img_col]
        if isinstance(img_cell, dict) and img_cell.get("bytes") is not None:
            pil = Image.open(io.BytesIO(img_cell["bytes"])).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        elif isinstance(img_cell, (bytes, bytearray)):
            pil = Image.open(io.BytesIO(img_cell)).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        else:
            pil = Image.fromarray(np.asarray(img_cell)).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        imgs.append(np.asarray(pil, dtype=np.uint8))

        lbl = row[lbl_col]
        if isinstance(lbl, (list, np.ndarray)):
            lbl = int(lbl[0])
        lbls.append(int(lbl))

    return np.stack(imgs, axis=0), np.array(lbls, dtype=np.int64)


def _fetch_via_rows_api(
    client: httpx.Client,
    repo_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Fetch balanced rows across evenly spaced offsets via HF Datasets Server."""
    size_resp = _get_with_retry(client, f"https://datasets-server.huggingface.co/size?dataset={repo_id}")
    splits = size_resp.json().get("size", {}).get("splits", [])
    if not splits:
        raise RuntimeError(f"No splits metadata for {repo_id}")

    # Pick a split that has at least 100 rows and likely both classes (prefer 'train' with 'all' or 'default')
    chosen = splits[0]
    for sp_info in splits:
        cfg_name = str(sp_info.get("config", "")).lower()
        sp_name = str(sp_info.get("split", "")).lower()
        if sp_name == "train" and ("all" in cfg_name or cfg_name == "default"):
            chosen = sp_info
            break
        if sp_name == "train" and int(sp_info.get("num_rows", 0)) > int(chosen.get("num_rows", 0)):
            chosen = sp_info

    cfg = chosen["config"]
    sp = chosen["split"]
    total_rows = int(chosen.get("num_rows", 400))
    page_size = 40
    num_pages = 8
    max_start = max(0, total_rows - page_size)
    offsets = sorted({int(i * max_start / max(1, num_pages - 1)) for i in range(num_pages)})

    imgs: list[np.ndarray] = []
    lbls: list[int] = []
    for offset in offsets:
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={repo_id}&config={cfg}&split={sp}&offset={offset}&length={page_size}"
        )
        print(f"  Fetching rows offset={offset} from {repo_id} [{cfg}/{sp}] ...", flush=True)
        r = _get_with_retry(client, url)
        for item in r.json().get("rows", []):
            row = item.get("row", {})
            img_info = row.get("image") or {}
            src = img_info.get("src") if isinstance(img_info, dict) else None
            lbl = row.get("label")
            if src is None or lbl is None:
                continue
            img_r = _get_with_retry(client, src)
            pil = Image.open(io.BytesIO(img_r.content)).convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
            imgs.append(np.asarray(pil, dtype=np.uint8))
            if isinstance(lbl, list):
                lbl = lbl[0]
            lbls.append(int(lbl))

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(imgs))
    return np.stack(imgs, axis=0)[perm], np.array(lbls, dtype=np.int64)[perm]


def _fetch_dataset_npz(
    client: httpx.Client,
    candidate_repos: list[str],
    dest_npz: Path,
) -> None:
    if dest_npz.exists() and dest_npz.stat().st_size > 10_000:
        print(f"[OK] Already cached: {dest_npz} ({dest_npz.stat().st_size / 1e6:.2f} MB)", flush=True)
        return

    for repo_id in candidate_repos:
        try:
            api_url = f"https://datasets-server.huggingface.co/parquet?dataset={repo_id}"
            print(f"Checking Parquet shards for {repo_id} ...", flush=True)
            resp = _get_with_retry(client, api_url)
            files = resp.json().get("parquet_files", [])

            # Group files by config and find configs that actually have a 'train' shard <= MAX_SHARD_BYTES
            by_cfg: dict[str, list[dict]] = {}
            for f in files:
                by_cfg.setdefault(str(f.get("config", "default")), []).append(f)

            valid_cfgs: list[tuple[int, str]] = []
            for cfg_name, flist in by_cfg.items():
                # Skip single-class configs like 'train-normal-...' or 'val-pneumonia-...'
                if any(tok in cfg_name.lower() for tok in ("-normal-", "-pneumonia-")):
                    continue
                train_shards = [
                    f for f in flist
                    if str(f.get("split", "")).lower() == "train"
                    and int(f.get("size", 10**9)) <= MAX_SHARD_BYTES
                ]
                if train_shards:
                    valid_cfgs.append((int(train_shards[0].get("size", 10**9)), cfg_name))

            arrays: dict[str, np.ndarray] = {}
            if valid_cfgs:
                valid_cfgs.sort(key=lambda x: x[0])
                best_cfg = valid_cfgs[0][1]
                for f in by_cfg[best_cfg]:
                    sp = str(f.get("split", "train")).lower()
                    prefix = "val" if sp == "validation" else sp
                    if prefix not in {"train", "val", "test"} or f"{prefix}_images" in arrays:
                        continue
                    if int(f.get("size", 10**9)) > MAX_SHARD_BYTES:
                        continue
                    mb = int(f.get("size", 0)) / 1e6
                    print(f"  Downloading shard {repo_id} [{best_cfg}/{sp}] ({mb:.2f} MB) ...", flush=True)
                    s_resp = _get_with_retry(client, str(f["url"]))
                    im, lb = _parquet_to_arrays(s_resp.content)
                    arrays[f"{prefix}_images"] = im
                    arrays[f"{prefix}_labels"] = lb

            if "train_images" not in arrays or len(np.unique(arrays["train_labels"])) < 2:
                print(f"  Using paginated /rows API for balanced multi-class fetch from {repo_id}...", flush=True)
                all_im, all_lb = _fetch_via_rows_api(client, repo_id)
                cut = int(len(all_im) * 0.8)
                arrays["train_images"], arrays["train_labels"] = all_im[:cut], all_lb[:cut]
                arrays["test_images"], arrays["test_labels"] = all_im[cut:], all_lb[cut:]

            if "train_images" in arrays and "test_images" not in arrays:
                rng = np.random.default_rng(42)
                perm = rng.permutation(len(arrays["train_images"]))
                im_shuf = arrays["train_images"][perm]
                lb_shuf = arrays["train_labels"][perm]
                cut = int(len(im_shuf) * 0.8)
                arrays["train_images"], arrays["train_labels"] = im_shuf[:cut], lb_shuf[:cut]
                arrays["test_images"], arrays["test_labels"] = im_shuf[cut:], lb_shuf[cut:]

            if "train_images" in arrays and "test_images" in arrays:
                dest_npz.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dest_npz, **arrays)
                print(
                    f"[DONE] Saved {dest_npz} from {repo_id} "
                    f"(train={len(arrays['train_images'])}, test={len(arrays['test_images'])}, "
                    f"classes={np.unique(arrays['train_labels']).tolist()}, "
                    f"{dest_npz.stat().st_size / 1e6:.2f} MB)",
                    flush=True,
                )
                return
        except Exception as exc:  # noqa: BLE001
            print(f"  [WARN] {repo_id} failed ({exc}), trying next...", flush=True)

    raise RuntimeError(f"Could not download {dest_npz.name}")


def _fetch_breakhis_samples(client: httpx.Client, breakhis_dir: Path = Path("data/breakhis")) -> None:
    """Pull real BreakHis breast cancer histopathology microscope images via HF Datasets Server."""
    benign_dir = breakhis_dir / "benign"
    malig_dir = breakhis_dir / "malignant"
    if benign_dir.exists() and any(benign_dir.glob("*.png")) and malig_dir.exists() and any(malig_dir.glob("*.png")):
        print(f"[OK] BreakHis samples already present in {breakhis_dir}", flush=True)
        return

    for ds_id in ("chinmaykrishnan/BinaryBreaKHis", "RohithNanda/BreakHis"):
        try:
            size_resp = _get_with_retry(client, f"https://datasets-server.huggingface.co/size?dataset={ds_id}")
            splits_list = size_resp.json().get("size", {}).get("splits", [])
            if not splits_list:
                continue
            cfg = splits_list[0]["config"]
            sp = splits_list[0]["split"]
            total_rows = int(splits_list[0].get("num_rows", 5000))

            benign_saved, malig_saved = 0, 0
            offsets = [0, total_rows // 4, total_rows // 2, (3 * total_rows) // 4, max(0, total_rows - 20)]
            for offset in offsets:
                rows_url = (
                    f"https://datasets-server.huggingface.co/rows?"
                    f"dataset={ds_id}&config={cfg}&split={sp}&offset={offset}&length=10"
                )
                r = client.get(rows_url)
                if r.status_code != 200:
                    continue
                for item in r.json().get("rows", []):
                    row = item.get("row", {})
                    img_info = row.get("image") or {}
                    src = img_info.get("src") if isinstance(img_info, dict) else None
                    lbl = row.get("label")
                    if not src or lbl is None:
                        continue
                    is_malig = str(lbl).lower() in {"1", "malignant"}
                    if is_malig and malig_saved >= 4:
                        continue
                    if not is_malig and benign_saved >= 4:
                        continue
                    img_resp = client.get(src)
                    if img_resp.status_code != 200:
                        continue
                    pil = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                    target_sub = malig_dir if is_malig else benign_dir
                    target_sub.mkdir(parents=True, exist_ok=True)
                    idx_num = malig_saved + 1 if is_malig else benign_saved + 1
                    tag = "malignant" if is_malig else "benign"
                    pil.save(target_sub / f"breakhis_{tag}_{idx_num:02d}.png")
                    if is_malig:
                        malig_saved += 1
                    else:
                        benign_saved += 1
                if benign_saved >= 3 and malig_saved >= 3:
                    break
            if benign_saved > 0 or malig_saved > 0:
                print(
                    f"[DONE] Saved BreakHis samples from {ds_id}: benign={benign_saved}, malignant={malig_saved}",
                    flush=True,
                )
                return
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] Optional BreakHis fetch from {ds_id} skipped: {exc}", flush=True)


def download_medmnist(target_dir: Path = Path("data/medmnist")) -> None:
    headers = {"User-Agent": "med-assistant-educational/0.1"}
    with httpx.Client(follow_redirects=True, timeout=30.0, headers=headers) as client:
        _fetch_dataset_npz(
            client,
            ["adrianrm/pneumoniamnist"],
            target_dir / "pneumoniamnist.npz",
        )
        _fetch_dataset_npz(
            client,
            ["Trickxter/PathMNIST", "adrianrm/breastmnist"],
            target_dir / "histologymnist.npz",
        )
        _fetch_breakhis_samples(client, Path("data/breakhis"))


if __name__ == "__main__":
    download_medmnist()
