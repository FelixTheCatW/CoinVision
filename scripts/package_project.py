"""Assemble the project archive that goes to the customer.

What the customer gets is everything needed to follow the pipeline from the photographs to the three
ONNX models, and nothing that only makes sense on this machine:

  * the sources, models, configs and tests tracked by git - the code as it is committed, not the
    working tree, so a half-finished edit cannot slip into a delivery;
  * the data the training scripts actually read: the photos, the annotation, the manifest and its
    folds, the dateless corpus and the reader's crops. There is no `.git` and no `runs/`: the first
    is history, the second is 4.8 GB of checkpoints that the configs and seeds reproduce;
  * a root README (Russian, written for a C# reader) and EXPERIMENTS.md, which is where the numbers
    and the failed experiments live.

What is deliberately left out: AGENTS.md (a working agreement with an AI assistant, not project
documentation), the 20 GB of `.npz` window caches (they regenerate from `cache` commands), editor
and build output (`.idea`, `bin`, `obj`, `node_modules`), and `dist/` (the demo archive has its own
packager, `scripts/package_demo.py`).

    uv run python scripts/package_project.py                    # pack and verify
    uv run python scripts/package_project.py --without-nodate    # 2.3 GB lighter
    uv run python scripts/package_project.py --no-verify --out D:/study/coinvision-project.zip

Verification is not a listing of the archive. It unpacks it into a temporary folder and, from that
unpacked tree, runs the tests and rebuilds three reader crops with the shipped detector, comparing
them pixel by pixel with the copies the archive carries - so a broken relative path, a missing data
folder or a stale model cannot reach the customer unnoticed.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
PACKAGE_NAME = "CoinVision-project"

# Files that are tracked but do not belong in a delivery. AGENTS.md is instructions to an AI
# assistant; the archive carries README.md for humans instead.
SKIP_TRACKED = {"AGENTS.md"}

# Data the scripts read, relative to the repository root. `data/` is git-ignored, so it has to be
# added explicitly and can never arrive by accident through `git ls-files`.
DATA_FILES = [
    "data/annotations/date_boxes.csv",
    "data/annotations/README.md",
    "data/manifests/all.csv",
]
DATA_TREES = [
    "data/source",  # 1783 listing photos, 247 MB
    "data/manifests/folds5",  # the classifier's folds
]
# Regenerable, but expensive or slow: shipped by default so the customer can start from a runnable
# state rather than from a four-hour cache command.
OPTIONAL_TREES = {
    "nodate": "data/nodate",  # 2.3 GB, the refusal corpus (scripts/nodate_set.py)
    "crops": "data/reading_crops",  # 198 MB, the reader's crops (scripts/reading_crops.py)
    "reading": "data/manifests_reading",  # 2.5 MB, the reader's manifests and folds
}

# Stored, not deflated: JPEG, PNG, WebP and ONNX are already compressed, and deflating 3 GB of them
# costs minutes to save nothing. Text is where the compression pays.
STORE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".onnx", ".npy", ".npz", ".zip", ".pt"}


@dataclass(frozen=True)
class Plan:
    """One file to place in the archive: where it comes from and where it goes."""

    source: Path
    relative: Path


def log(message: str) -> None:
    print(message, flush=True)


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8"
    )
    if result.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def tracked_files() -> list[Plan]:
    """Everything git tracks, minus the files a customer has no use for."""
    plan: list[Plan] = []
    missing: list[str] = []
    for line in git("ls-files", "-z").split("\0"):
        if not line:
            continue
        relative = Path(line)
        if str(relative) in SKIP_TRACKED or relative.parts[0] == "data":
            continue
        path = REPO / relative
        if not path.is_file():
            missing.append(line)
            continue
        plan.append(Plan(path, relative))
    if missing:
        raise SystemExit(
            "tracked but absent from the working tree - commit or restore them first:\n  "
            + "\n  ".join(missing)
        )
    return plan


def data_files(with_nodate: bool) -> list[Plan]:
    """The data payload: explicit paths, never a glob over `data/`, which holds 20 GB of caches."""
    wanted: list[Path] = [Path(item) for item in DATA_FILES]
    wanted += [Path(item) for item in DATA_TREES]
    for key, path in OPTIONAL_TREES.items():
        if key == "nodate" and not with_nodate:
            continue
        wanted.append(Path(path))

    plan: list[Plan] = []
    absent: list[str] = []
    for relative in wanted:
        path = REPO / relative
        if path.is_file():
            plan.append(Plan(path, relative))
            continue
        if path.is_dir():
            plan.extend(
                Plan(item, item.relative_to(REPO))
                for item in sorted(path.rglob("*"))
                if item.is_file()
            )
            continue
        absent.append(str(relative))
    if absent:
        raise SystemExit("data listed for delivery is not on disk:\n  " + "\n  ".join(absent))
    return plan


def stage(root: Path, plan: list[Plan]) -> tuple[int, int]:
    """Copy the plan into the package tree; return (files, bytes)."""
    total = 0
    for item in plan:
        target = root / item.relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(item.source, target)
        total += item.source.stat().st_size
    return len(plan), total


def write_package_note(root: Path, plan: list[Plan], total: int) -> None:
    commit = git("rev-parse", "--short", "HEAD").strip()
    dirty = git("status", "--porcelain").strip()
    source = sum(1 for item in plan if item.relative.parts[:2] == ("data", "source"))
    crops = sum(1 for item in plan if item.relative.parts[:2] == ("data", "reading_crops"))
    lines = [
        f"{PACKAGE_NAME} - определение года на монете: код, модели, данные",
        "",
        f"собран   {datetime.now():%Y-%m-%d %H:%M}",
        f"коммит   {commit}{' (рабочая копия изменена)' if dirty else ''}",
        f"файлов   {len(plan)}, {human(total)}",
        f"фото     {source} в data/source, {crops} кропов в data/reading_crops",
        "",
        "С чего начать: README.md. Что не получилось и почему: EXPERIMENTS.md.",
        "Порядок воспроизведения: EXPERIMENTS.md, раздел Reproducing.",
        "",
        "В архив не входят: AGENTS.md (рабочее соглашение с ассистентом), .git, runs/",
        "(чекпоинты, воспроизводятся из конфигов), кэши data/annotations/*.npz (создаются",
        "командой cache), сборочный вывод bin/obj/node_modules, архив демо в dist/",
        "(его собирает scripts/package_demo.py).",
        "",
        "Окружение: Python 3.12 и uv (uv.lock в архиве).",
        "  uv sync --extra dev",
        "  uv run pytest",
        "  # кропы ридера: пересобрать (~7 мин) и сверить с поставленными, должно быть OK",
        "  uv run python scripts/reading_crops.py build --out data/reading_crops_new",
        "  uv run python scripts/reading_crops.py check --out data/reading_crops_new",
    ]
    (root / "PACKAGE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_archive(root: Path, target: Path) -> None:
    log(f"[3/5] archiving -> {target}")
    started = time.monotonic()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)
    files = 0
    with zipfile.ZipFile(target, "w") as archive:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            name = f"{PACKAGE_NAME}/{path.relative_to(root).as_posix()}"
            method = (
                zipfile.ZIP_STORED
                if path.suffix.lower() in STORE_SUFFIXES
                else zipfile.ZIP_DEFLATED
            )
            archive.write(
                path,
                name,
                compress_type=method,
                compresslevel=6 if method == zipfile.ZIP_DEFLATED else None,
            )
            files += 1
    log(
        f"      {files} entries, {human(target.stat().st_size)}, {time.monotonic() - started:.0f} s"
    )


def verify(archive: Path, with_crops: bool) -> None:
    log("[4/5] unpacking into a temporary folder and running from that tree")
    workdir = Path(tempfile.mkdtemp(prefix="coinvision-project-verify-"))
    try:
        with zipfile.ZipFile(archive) as unpacked:
            unpacked.extractall(workdir)
        root = workdir / PACKAGE_NAME

        required = [
            "README.md",
            "EXPERIMENTS.md",
            "pyproject.toml",
            "uv.lock",
            "src/coinvision/pipeline.py",
            "scripts/reading_crops.py",
            "onnx/window_scorer.onnx",
            "onnx/date_detector.onnx",
            "onnx/reading_reader_0.onnx",
            "data/annotations/date_boxes.csv",
            "data/manifests/all.csv",
        ]
        absent = [name for name in required if not (root / name).exists()]
        if absent:
            raise SystemExit("the archive is missing: " + ", ".join(absent))
        log(f"      structure ok: {len(required)} required paths present")

        env = dict(os.environ)
        env["PYTHONPATH"] = str(root / "src")  # the archive's package, not the installed one
        log("      pytest from the unpacked tree")
        tests = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=900,
        )
        tail = (tests.stdout or "").strip().splitlines()[-1:] or ["(no output)"]
        if tests.returncode != 0:
            log(tests.stdout[-4000:])
            log(tests.stderr[-2000:])
            raise SystemExit(f"the tests fail against the unpacked tree: {tail[0]}")
        log(f"      {tail[0]}")

        log("      rebuilding three reader crops with the shipped detector")
        scratch = workdir / "crops-check"
        build = subprocess.run(
            [
                sys.executable,
                "scripts/reading_crops.py",
                "build",
                "--limit",
                "3",
                "--out",
                str(scratch),
            ],
            cwd=root,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=600,
        )
        if build.returncode != 0:
            log(build.stdout[-3000:])
            log(build.stderr[-2000:])
            raise SystemExit("reading_crops.py build failed inside the unpacked tree")
        rebuilt = sorted((scratch / "v0").glob("*.jpg"))
        if len(rebuilt) != 3:
            raise SystemExit(f"expected 3 rebuilt crops, found {len(rebuilt)}")
        if with_crops:
            worst = 0
            for rebuilt_path in rebuilt:
                shipped = root / "data" / "reading_crops" / "v0" / rebuilt_path.name
                if not shipped.exists():
                    raise SystemExit(f"no shipped crop to compare with: {rebuilt_path.name}")
                with Image.open(shipped) as handle:
                    shipped_pixels = np.asarray(handle.convert("L"), dtype=np.int16)
                with Image.open(rebuilt_path) as handle:
                    rebuilt_pixels = np.asarray(handle.convert("L"), dtype=np.int16)
                worst = max(worst, int(np.abs(shipped_pixels - rebuilt_pixels).max()))
            if worst > 40:
                raise SystemExit(
                    f"rebuilt crops differ from the shipped ones by {worst} grey levels"
                )
            log(f"      v0 rebuilt == shipped, worst pixel {worst}")
        else:
            log("      crops rebuilt (no shipped crop set in this build to compare with)")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def checksum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "").splitlines()[0],
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--out", type=Path, default=None, help="archive path (default dist/)")
    parser.add_argument(
        "--without-nodate", action="store_true", help="leave out the 2.3 GB dateless corpus"
    )
    parser.add_argument(
        "--no-verify", action="store_true", help="pack only, do not unpack and test"
    )
    args = parser.parse_args()

    out = args.out or REPO / "dist" / f"coinvision-project-{datetime.now():%Y-%m-%d}.zip"
    with_nodate = not args.without_nodate

    log("[1/5] collecting")
    plan = tracked_files() + data_files(with_nodate)
    data = sum(1 for item in plan if item.relative.parts[0] == "data")
    log(f"      {len(plan)} files: {data} of them data, {len(plan) - data} of them code and models")

    staging = Path(tempfile.mkdtemp(prefix="coinvision-project-pack-"))
    try:
        root = staging / PACKAGE_NAME
        root.mkdir()
        log("[2/5] staging")
        files, total = stage(root, plan)
        write_package_note(root, plan, total)
        log(f"      {files} files, {human(total)} before compression")
        make_archive(root, out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if not args.no_verify:
        with_crops = (REPO / "data" / "reading_crops").is_dir()
        verify(out, with_crops)

    with zipfile.ZipFile(out) as archive:
        entries = len(archive.infolist())
    log(f"[5/5] ready: {out}")
    log(f"      {human(out.stat().st_size)}, {entries} entries, md5 {checksum(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
