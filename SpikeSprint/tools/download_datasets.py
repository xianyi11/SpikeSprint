#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import tarfile
import zipfile
from pathlib import Path


def download_nexar(root: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id="nexar-ai/nexar_collision_prediction",
        repo_type="dataset",
        local_dir=root / "nexar" / "raw",
        max_workers=8,
    )


def download_near_collision(root: Path) -> None:
    import gdown

    gdown.download_folder(
        url="https://drive.google.com/drive/folders/1uJ3AEIyaUTtOY4t8w4N0eAbiw7PJkOOl",
        output=str(root / "nearcollision" / "h5"),
        quiet=False,
    )
    # The upstream raw-data share currently resolves to HDF5 and released-model
    # subfolders. Keep it separate so provenance remains visible.
    gdown.download_folder(
        url="https://drive.google.com/drive/folders/1tAywlmXA3iDJtggUIP3FFh0RoBXtH1Qu",
        output=str(root / "nearcollision" / "raw"),
        quiet=False,
    )


VITFLY_FILES = {
    "pretrained_models.tar": ("1494016813999", 51_343_360),
    "flightrender.tar": ("1598393523849", 465_807_360),
    "environments.tar": ("1598392417393", 1_091_266_560),
    "data.zip": ("1503253962839", 2_656_185_217),
}


def download_vitfly(root: Path) -> None:
    import requests
    from tqdm import tqdm

    destination = root / "vitfly" / "downloads"
    destination.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    share_url = "https://upenn.app.box.com/v/ViT-quad-datashare"
    first = session.get(share_url, timeout=60)
    first.raise_for_status()
    unlocked = session.post(share_url, data={"password": "vitfly2025"}, timeout=60)
    unlocked.raise_for_status()
    match = re.search(r'"sharedName"\s*:\s*"([^"]+)"', unlocked.text)
    if match is None:
        raise RuntimeError("Box share did not unlock or sharedName could not be parsed")
    shared_name = match.group(1)
    for name, (file_id, expected_size) in VITFLY_FILES.items():
        output = destination / name
        existing = output.stat().st_size if output.exists() else 0
        if existing == expected_size:
            continue
        if existing > expected_size:
            raise RuntimeError(f"oversized partial archive: {output}")
        url = (
            "https://upenn.app.box.com/index.php?rm=box_download_shared_file"
            f"&shared_name={shared_name}&file_id=f_{file_id}"
        )
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        response = session.get(url, headers=headers, stream=True, timeout=120)
        response.raise_for_status()
        mode = "ab" if existing and response.status_code == 206 else "wb"
        if mode == "wb":
            existing = 0
        with output.open(mode) as stream, tqdm(
            total=expected_size,
            initial=existing,
            unit="B",
            unit_scale=True,
            desc=name,
        ) as progress:
            for chunk in response.iter_content(4 << 20):
                if chunk:
                    stream.write(chunk)
                    progress.update(len(chunk))
        if output.stat().st_size != expected_size:
            raise RuntimeError(
                f"ViTFly archive size mismatch for {name}: "
                f"{output.stat().st_size} != {expected_size}"
            )
    extract_vitfly_archives(root)


def _validate_archive_members(destination: Path, names: list[str]) -> None:
    destination = destination.resolve()
    for name in names:
        candidate = (destination / name).resolve()
        if destination not in candidate.parents and candidate != destination:
            raise ValueError(f"archive member escapes destination: {name}")


def extract_vitfly_archives(root: Path) -> None:
    downloads = root / "vitfly" / "downloads"
    project = root.parents[0] / "third_party" / "vitfly"
    tar_targets = {
        "pretrained_models.tar": project / "models",
        "flightrender.tar": project / "flightmare" / "flightrender",
        "environments.tar": project / "flightmare" / "flightpy" / "configs" / "vision",
    }
    for name, destination in tar_targets.items():
        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(downloads / name) as archive:
            members = archive.getmembers()
            _validate_archive_members(destination, [member.name for member in members])
            archive.extractall(destination)
    destination = project / "training" / "datasets" / "data"
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(downloads / "data.zip") as archive:
        _validate_archive_members(destination, archive.namelist())
        archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("nexar", "nearcollision", "vitfly", "all"))
    parser.add_argument(
        "--root",
        type=Path,
        default=Path("/home/kang_you/binary_neuron/SpikeSprint/data"),
    )
    args = parser.parse_args()
    tasks = ("nexar", "nearcollision", "vitfly") if args.task == "all" else (args.task,)
    for task in tasks:
        globals()[f"download_{'near_collision' if task == 'nearcollision' else task}"](args.root)


if __name__ == "__main__":
    main()
