"""Assemble the demo archive that goes to the customer.

Everything that leaves this repository is built here, in one command: the
self-contained publish of the ASP.NET service (no .NET on the customer's
machine), the C# and Vue sources next to it, the demo photos named by the
answer they must produce, the README and the launch note. The archive is then
unpacked into a temporary folder and every demo photo is sent to the unpacked
build over HTTP, so a packaging mistake cannot reach the customer unnoticed.

Usage:

    uv run python scripts/package_demo.py                  # publish, pack, verify
    uv run python scripts/package_demo.py --skip-publish   # reuse bin/.../publish
    uv run python scripts/package_demo.py --no-verify      # pack only
    uv run python scripts/package_demo.py --out D:/study/coinvision-demo.zip

The photo set and the answers it must produce live in date-demo/demo-photos.tsv,
not in this script: edit that file when the set changes.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEMO = REPO / "date-demo"
API = DEMO / "api" / "CoinVision.DateApi"
FRONTEND = DEMO / "frontend"
PUBLISH = API / "bin" / "Release" / "net10.0" / "win-x64" / "publish"
PHOTOS_TSV = DEMO / "demo-photos.tsv"
LAUNCH_NOTE = DEMO / "ЗАПУСК.txt"
PACKAGE_NAME = "CoinVision-date-demo"
RUNTIME = "win-x64"

# The 5 x 44 MB reader models are gitignored; the demo cannot answer without them.
READER_MODELS = ["reading_reader.json"] + [f"reading_reader_{fold}.onnx" for fold in range(5)]
# Debug symbols and import libraries: a third of the file count, none of the function.
TRIMMED_SUFFIXES = {".pdb", ".lib"}


@dataclass(frozen=True)
class DemoPhoto:
    """One photo of the set, with the answer the pipeline must give for it."""

    source: Path
    name: str
    expected_year: str | None

    def accepts(self, answer: dict) -> bool:
        if self.expected_year is None:
            return not answer.get("hasDate") and not answer.get("year")
        return bool(answer.get("hasDate")) and answer.get("year") == self.expected_year


def log(message: str) -> None:
    print(message, flush=True)


def run(command: list[str], workdir: Path) -> str:
    result = subprocess.run(command, cwd=workdir, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        log(result.stdout)
        log(result.stderr)
        raise SystemExit(f"failed: {' '.join(command)}")
    return result.stdout


def read_photos(tsv: Path) -> list[DemoPhoto]:
    photos: list[DemoPhoto] = []
    missing: list[str] = []
    for line in tsv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        source, name, expected = line.split("\t")
        path = REPO / source
        if not path.exists():
            missing.append(source)
            continue
        photos.append(DemoPhoto(path, name, None if expected.strip() == "-" else expected.strip()))
    if missing:
        raise SystemExit(
            "these demo photos are not on disk, fix date-demo/demo-photos.tsv:\n  "
            + "\n  ".join(missing)
        )
    if not photos:
        raise SystemExit("date-demo/demo-photos.tsv lists no photos")
    return photos


def check_models() -> None:
    absent = [name for name in READER_MODELS if not (API / "models" / name).exists()]
    if absent:
        raise SystemExit(
            f"{len(absent)} reader model(s) missing from {API / 'models'}: {', '.join(absent)}\n"
            "copy them once: cp onnx/reading_reader_*.onnx onnx/reading_reader.json "
            "date-demo/api/CoinVision.DateApi/models/"
        )


def publish() -> None:
    log("[1/5] dotnet publish (self-contained, win-x64)")
    started = time.monotonic()
    output = run(
        ["dotnet", "publish", "-c", "Release", "-r", RUNTIME, "--self-contained", "--nologo"],
        API,
    )
    warnings = sum(1 for line in output.splitlines() if ": warning " in line)
    log(f"      {time.monotonic() - started:.0f} s, {warnings} warning(s), -> {PUBLISH}")
    if warnings:
        for line in output.splitlines():
            if ": warning " in line:
                log("      " + line.strip())


def copy_tree(source: Path, target: Path, ignore: tuple[str, ...], skip_onnx: bool = False) -> None:
    def ignore_entries(directory: str, names: list[str]) -> set[str]:
        dropped = set()
        for name in names:
            path = Path(directory) / name
            if name in ignore:
                dropped.add(name)
            elif skip_onnx and path.suffix == ".onnx":
                dropped.add(name)
        return dropped

    shutil.copytree(source, target, ignore=ignore_entries)


def trim(publish_dir: Path) -> None:
    for path in publish_dir.rglob("*"):
        if path.is_file() and path.suffix in TRIMMED_SUFFIXES:
            path.unlink()


def stage(root: Path, photos: list[DemoPhoto]) -> None:
    log("[2/5] staging the package tree")
    app = root / "app"
    copy_tree(PUBLISH, app, ignore=())
    trim(app)
    copy_tree(API, root / "src" / "api", ignore=("bin", "obj"), skip_onnx=True)
    copy_tree(FRONTEND, root / "src" / "frontend", ignore=("node_modules",))
    for photo in photos:
        target = root / "demo-photos" / photo.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(photo.source, target)
    shutil.copy2(DEMO / "README.md", root / "README.md")
    shutil.copy2(LAUNCH_NOTE, root / LAUNCH_NOTE.name)

    description = run(["git", "rev-parse", "--short", "HEAD"], REPO).strip()
    dirty = run(["git", "status", "--porcelain"], REPO).strip()
    lines = [
        f"{PACKAGE_NAME} — демонстрация определения года на монете",
        "",
        f"собран   {datetime.now():%Y-%m-%d %H:%M}",
        f"коммит   {description}{' (рабочая копия изменена)' if dirty else ''}",
        f"сборка   self-contained {RUNTIME}, .NET ставить не нужно",
        "",
        "Как запустить и что смотреть — ЗАПУСК.txt. Ответы на каждое демо-фото",
        "перечислены в его имени: dated_<год> / no_date_<почему>.",
    ]
    (root / "PACKAGE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"      app {_human(du(app))}, src {_human(du(root / 'src'))}, {len(photos)} photo(s)")


def du(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _human(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}"
        value /= 1024
    return f"{value:.0f} GB"


def find_7z() -> str | None:
    found = shutil.which("7z") or shutil.which("7za")
    if found:
        return found
    for candidate in ("C:/Program Files/7-Zip/7z.exe", "C:/Program Files (x86)/7-Zip/7z.exe"):
        if Path(candidate).exists():
            return candidate
    return None


def make_archive(root: Path, target: Path) -> str:
    log(f"[3/5] archiving -> {target}")
    started = time.monotonic()
    target.unlink(missing_ok=True)
    seven = find_7z()
    if seven:
        run([seven, "a", "-tzip", "-mx=5", str(target), PACKAGE_NAME], root.parent)
        tool = "7z"
    else:
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
            for path in sorted(root.rglob("*")):
                archive.write(path, Path(PACKAGE_NAME) / path.relative_to(root))
        tool = "zipfile"
    log(f"      {tool}, {_human(target.stat().st_size)}, {time.monotonic() - started:.0f} s")
    return tool


def free_port() -> int:
    with contextlib.closing(socket.socket()) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def post_photo(url: str, path: Path, timeout: float) -> dict:
    suffix = path.suffix.lower()
    mime = {".png": "image/png", ".webp": "image/webp"}.get(suffix, "image/jpeg")
    boundary = f"----coinvision{uuid.uuid4().hex}"
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'.encode(),
            f"Content-Type: {mime}\r\n\r\n".encode(),
            path.read_bytes(),
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return dict(json.loads(response.read().decode("utf-8")))


def wait_for_health(base: str, seconds: float = 90.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=2) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, OSError):
            time.sleep(0.5)
    return False


def verify(archive: Path, photos: list[DemoPhoto]) -> None:
    log("[4/5] unpacking the archive into a temporary folder and asking it")
    workdir = Path(tempfile.mkdtemp(prefix="coinvision-verify-"))
    process = None
    try:
        with zipfile.ZipFile(archive) as unpacked:
            unpacked.extractall(workdir)
        root = workdir / PACKAGE_NAME
        app = root / "app"
        if not (app / "CoinVision.DateApi.exe").exists():
            raise SystemExit("the archive carries no app/CoinVision.DateApi.exe")
        port = free_port()
        base = f"http://127.0.0.1:{port}"
        process = subprocess.Popen(  # noqa: S603 - fixed argv, our own binary
            [str(app / "CoinVision.DateApi.exe"), "--urls", base],
            cwd=app,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if not wait_for_health(base):
            raise SystemExit("the unpacked build did not answer /api/health within 90 s")

        failures = 0
        for photo in photos:
            try:
                answer = post_photo(f"{base}/api/detect", root / "demo-photos" / photo.name, 180)
            except (urllib.error.URLError, OSError) as error:
                log(f"      FAIL {photo.name:<28} {error}")
                failures += 1
                continue
            ok = photo.accepts(answer)
            failures += 0 if ok else 1
            wanted = photo.expected_year or "no date"
            log(
                f"      {'ok  ' if ok else 'FAIL'} {photo.name:<28} "
                f"hasDate={answer.get('hasDate')!s:5} p={answer.get('bestScore', 0):.3f} "
                f"year={answer.get('year')} (want {wanted})"
            )
        if failures:
            raise SystemExit(f"{failures} of {len(photos)} demo photos answered wrong")
        log(f"      {len(photos)}/{len(photos)} answers as expected")
    finally:
        if process is not None:
            process.terminate()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=15)
            if process.poll() is None:
                process.kill()
        shutil.rmtree(workdir, ignore_errors=True)


def checksum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=None, help="archive path (default dist/)")
    parser.add_argument("--skip-publish", action="store_true", help="reuse the last publish output")
    parser.add_argument(
        "--no-verify", action="store_true", help="do not unpack and probe the archive"
    )
    args = parser.parse_args()

    check_models()
    photos = read_photos(PHOTOS_TSV)
    out = args.out or REPO / "dist" / f"coinvision-date-demo-{datetime.now():%Y-%m-%d}.zip"
    out.parent.mkdir(parents=True, exist_ok=True)

    if args.skip_publish:
        if not PUBLISH.exists():
            raise SystemExit(f"no publish output at {PUBLISH}; drop --skip-publish")
        log("[1/5] dotnet publish skipped, reusing the last output")
    else:
        publish()

    staging = Path(tempfile.mkdtemp(prefix="coinvision-pack-"))
    try:
        root = staging / PACKAGE_NAME
        root.mkdir()
        stage(root, photos)
        make_archive(root, out)
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    if not args.no_verify:
        verify(out, photos)

    files = 0
    with zipfile.ZipFile(out) as archive:
        files = len(archive.infolist())
    log(f"[5/5] ready: {out}")
    log(f"      {_human(out.stat().st_size)}, {files} entries, md5 {checksum(out)}")


if __name__ == "__main__":
    sys.exit(main())
