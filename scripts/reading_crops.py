"""Build the crop set the year reader is trained on.

The reader shipped as `onnx/reading_reader_{0..4}.onnx` is a four-digit classifier fed a detector
crop, not a whole photo. The whole-frame reader in `api/CoinVision.Api` reads a full frame at 0.876
out of fold and collapses to 6 of 40 on tight crops, because what carries it is the layout of the
photo rather than the legibility of the digits (`EXPERIMENTS.md`, "Locating does not feed reading").
A reader that does read crops has to be trained on the crops the pipeline actually produces, and
this script produces them.

For every annotated photo it writes four 448x224 crops under one identical filename:

    v0  the detector's quad that holds the whole year - the serving crop, cut as the demo cuts it
    v1  the same quad jittered: rotation +-5 degrees, scale 0.92-1.08, shift +-3% of its width
    v2  a second jitter with its own random draw
    v3  the annotated box itself - the oracle crop, cut with the same aspect fitting

One crop per photo would be 1643 training images, thin for a four-digit classifier. The jitters
multiply the set without photographing anything again, and the annotated box gives the model one
crop per coin that is right by hand rather than by prediction.

Two conventions that are easy to lose and expensive to lose:

  * A crop keeps the photo's stem and always carries the `.jpg` extension, whatever the source was
    (`.webp` in 1261 of the 1643). The manifests are built from these paths and the fold split
    groups by `listing_id`, which reads the stem and ignores the extension - that is what keeps the
    four variants of one photo, and every shot of one listing, inside the same fold.
  * Every crop is written as JPEG at quality 90, the format the shipped set used. Against an
    in-memory render the difference is about 1 grey level out of 255, i.e. re-encoding noise, not
    geometry.

Containment is the rule the whole stage is tuned against: a crop counts as a positive only if the
annotated year lies inside it (>= 90% of the year's area). A jitter that would push the year out of
the frame is redrawn with half its magnitude instead of being written - a crop holding three and a
half digits teaches the reader to guess.

    uv run python scripts/reading_crops.py build --out data/reading_crops_new
    uv run python scripts/reading_crops.py check --out data/reading_crops_new

`build` writes `{v0,v1,v2,v3}/` plus `all.csv` (the manifest of all four variants, columns
`image,year`) under `--out`, default `data/reading_crops`. `check` compares a built set against a
reference set, so a regenerated set can be proved equivalent to the one the shipped reader was
trained on instead of eyeballed. What consumes the output is the next stage of the chain:

    uv run coinvision split data/reading_crops/all.csv --folds 5 \\
        --out-dir data/manifests_reading/folds5
    uv run coinvision train --config configs/reading_crops.toml

`--out` is defaulted so that overwriting the shipped set is an explicit choice: build into a new
directory first, `check` it against `data/reading_crops`, then replace what you want to replace.
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from coinvision.date_detector import DateDetector, containment  # noqa: E402
from coinvision.pipeline import _fit_aspect, crop_corners  # noqa: E402

# The reader's input size as (width, height), the order PIL uses. 448x224 is 2:1, the aspect the
# shipped classifier was trained on and the one the serving path fits every quad to.
READ_SIZE = (448, 224)

# JPEG quality of the stored crops. Training data, so it only has to be high enough that the
# compression noise sits well below the variation the jitters introduce.
JPEG_QUALITY = 90

# Share of the annotated year that must fall inside a quad for it to be worth cropping. This is the
# containment the detector and the ranker are scored against - never IoU, which would punish a quad
# for being wider than the year, and a crop is allowed to be wider.
CONTAIN = 0.9

# How many heat-map peaks the detector may propose. Three is what the serving path asks for.
TOP_K = 3

VARIANTS = ("v0", "v1", "v2", "v3")

# Jitter magnitude, in the units the detector itself works in: degrees of rotation about the quad's
# centre, a multiplier on its size, and a shift along each axis as a fraction of the quad's width.
# A draw inside these bounds stands in for a second photograph of the same coin. The draw is seeded
# per photo, so two runs write the same bytes.
JITTER_ANGLE_DEGREES = 5.0
JITTER_SCALE = (0.92, 1.08)
JITTER_SHIFT = 0.03
JITTER_ATTEMPTS = 12  # redraws allowed before the magnitude is halved

# Resampling for these crops: bicubic, which is how both the detector quad and the annotated box in
# the shipped set were cut. (The ranker's windows use a per-source filter instead - see CROP_FILTER
# in `coinvision.pipeline` - and that difference is deliberate, not an oversight.)
RESAMPLE = Image.Resampling.BICUBIC

# Tolerances for `check`, in grey levels out of 255. Re-encoding an already-JPEG crop costs ~1 level
# on average; anything above this is a different crop, not the same one compressed twice.
PIXEL_TOLERANCE = 6.0
PIXEL_MAX_TOLERANCE = 40


class Annotated:
    """One annotated photo: the file on disk, the corners of its year boxes, and its year.

    A box is a 4x2 array of (x, y) pairs, clockwise from the year's top-left as it is read - the
    closest thing Python has to four `Vector2` values in a row.
    """

    __slots__ = ("boxes", "path", "year")

    def __init__(self, path: Path, boxes: list[np.ndarray], year: str) -> None:
        self.path = path
        self.boxes = boxes
        self.year = year


def read_annotations(csv_path: Path) -> list[Annotated]:
    """Group `date_boxes.csv` into one entry per photo.

    A photo may carry two annotated years (an obverse and a reverse shot of the same coin), so the
    boxes are a list. Rows whose `kind` is `slab` are skipped: there the year is printed on the
    label, outside the coin the detector looks at. Rows with no coordinates are skipped too - an
    empty row is the record of "no legible year in this photo", i.e. a dateless sample.
    """
    grouped: dict[str, tuple[list[np.ndarray], str]] = {}
    with csv_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["kind"].strip().lower() == "slab" or not row["x1"].strip():
                continue
            corners = np.array(
                [[float(row[f"x{i}"]), float(row[f"y{i}"])] for i in range(1, 5)],
                dtype=np.float64,
            )
            if row["image"] not in grouped:
                grouped[row["image"]] = ([], row["year"].strip())
            grouped[row["image"]][0].append(corners)

    return [
        Annotated(ROOT / image_path, boxes, year)
        for image_path, (boxes, year) in sorted(grouped.items())
    ]


def find_source(path: Path, source_dir: Path) -> Path | None:
    """The photo as it sits on disk, whatever its extension.

    `date_boxes.csv` stores the path the photo had when it was annotated; a crop is written under
    the stem alone, so a `.webp` source has to be found by stem as well as by name.
    """
    if path.is_file():
        return path
    for candidate in sorted(source_dir.glob(f"{path.stem}.*")):
        return candidate
    return None


def crop(image: Image.Image, corners: np.ndarray) -> Image.Image:
    """The 448x224 crop of one quad, fitted to the reader's aspect without stretching the digits.

    `_fit_aspect` grows the shorter side until the quad is 2:1, then `crop_corners` applies the
    affine map that takes those four corners onto the crop - the Python counterpart of the
    `SKMatrix` draw in `DatePipeline`. Resizing a 1.4:1 quad straight to 2:1 instead would squeeze
    the digits horizontally, and the reader has never seen squeezed digits.
    """
    fitted = _fit_aspect(np.asarray(corners, dtype=np.float64), READ_SIZE[0] / READ_SIZE[1])
    return crop_corners(image, fitted, READ_SIZE, RESAMPLE)


def encode(image: Image.Image) -> bytes:
    """Encode through an in-memory JPEG, so what is written is what training reads back."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=JPEG_QUALITY)
    return buffer.getvalue()


def jitter(corners: np.ndarray, rng: np.random.Generator, magnitude: float = 1.0) -> np.ndarray:
    """Rotate, scale and shift a quad about its own centre.

    `magnitude` scales the whole perturbation down; the caller halves it when a draw pushes the year
    out of the crop. The rotation is a 2x2 matrix applied to the corner offsets, which is the same
    operation as rotating a pair of points about a pivot with `SKMatrix.SetSinCos` in SkiaSharp.
    """
    centre = corners.mean(axis=0)
    angle = np.radians(float(rng.uniform(-JITTER_ANGLE_DEGREES, JITTER_ANGLE_DEGREES)) * magnitude)
    scale = float(rng.uniform(*JITTER_SCALE)) ** magnitude
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    width = float(np.linalg.norm(corners[1] - corners[0]))
    shift = np.array(
        [
            float(rng.uniform(-JITTER_SHIFT, JITTER_SHIFT)) * width * magnitude,
            float(rng.uniform(-JITTER_SHIFT, JITTER_SHIFT)) * width * magnitude,
        ]
    )
    return (corners - centre) @ rotation.T * scale + centre + shift


def seeded(stem: str, variant: str) -> np.random.Generator:
    """A generator whose draws depend only on the photo and the variant, never on run order.

    Python's own `hash()` is salted per process, so `crc32` is used: it is stable across runs and
    machines, which is what makes the crop set reproducible byte for byte.
    """
    return np.random.default_rng(zlib.crc32(f"{stem}|{variant}".encode()))


def choose_quad(
    proposals: Sequence[np.ndarray], boxes: Sequence[np.ndarray]
) -> tuple[np.ndarray, np.ndarray] | None:
    """The highest-ranked detector quad that holds a whole year, with the box it holds.

    The detector returns its peaks best first, and the top one is usually - but not always - the one
    holding the year: over the 1643 photos the usable quad was the second peak on 37 and the third
    on 11. Ranking is not containment, so the choice is made by measuring every box against every
    quad and taking the first quad that covers one of them.
    """
    for proposal in proposals:
        shares = [containment(proposal, box) for box in boxes]
        best = int(np.argmax(shares))
        if shares[best] >= CONTAIN:
            return np.asarray(proposal, dtype=np.float64), boxes[best]
    return None


def build_one(
    detector: DateDetector, photo: Annotated, source: Path
) -> dict[str, Image.Image] | None:
    """The four crops of one photo, or None when no detector quad holds the year."""
    with Image.open(source) as handle:
        image = handle.convert("RGB")

    proposals = detector.quads(image, top_k=TOP_K)
    if not proposals:
        return None
    picked = choose_quad(proposals, photo.boxes)
    if picked is None:
        return None
    quad, box = picked

    crops = {"v0": crop(image, quad)}

    # Redraw a jitter until the year is still inside the crop, then halve the magnitude if the draw
    # keeps missing. Keeping the photo with a weaker jitter beats dropping it - it is still a second
    # view of the same coin - and only the very last resort reuses the unjittered quad.
    for variant in ("v1", "v2"):
        rng = seeded(source.stem, variant)
        magnitude = 1.0
        for attempt in range(JITTER_ATTEMPTS + 1):
            candidate = jitter(quad, rng, magnitude)
            if max(containment(candidate, year_box) for year_box in photo.boxes) >= CONTAIN:
                crops[variant] = crop(image, candidate)
                break
            if attempt == JITTER_ATTEMPTS // 2:
                magnitude = 0.5
            if attempt == JITTER_ATTEMPTS:
                crops[variant] = crop(image, quad)
                break

    crops["v3"] = crop(image, box)
    return crops


def build(args: argparse.Namespace) -> int:
    annotations = read_annotations(Path(args.annotations))
    detector = DateDetector(
        ROOT / "onnx" / "date_detector.onnx", ROOT / "onnx" / "date_detector.json"
    )
    out = Path(args.out)
    for variant in VARIANTS:
        (out / variant).mkdir(parents=True, exist_ok=True)

    written: list[tuple[str, str]] = []  # (path inside the output, stem)
    years: dict[str, str] = {}
    missing_source: list[str] = []
    no_quad: list[str] = []
    for index, photo in enumerate(annotations[: args.limit] if args.limit else annotations):
        stem = photo.path.stem
        source = find_source(photo.path, ROOT / "data" / "source")
        if source is None:
            missing_source.append(stem)
            continue
        crops = build_one(detector, photo, source)
        if crops is None:
            no_quad.append(stem)
            continue
        years[stem] = photo.year
        for variant, image in crops.items():
            (out / variant / f"{stem}.jpg").write_bytes(encode(image))
            written.append((f"{variant}/{stem}.jpg", stem))
        if index % 100 == 0:
            print(f"  {index}/{len(annotations)} photos, {len(written)} crops", flush=True)

    # The manifest lists every variant of every photo in a stable order. The split groups by stem,
    # so the order only has to be reproducible, not meaningful.
    manifest = out / "all.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "year"])
        for relative, stem in sorted(written, key=lambda item: (item[1], item[0])):
            writer.writerow([f"{out.as_posix()}/{relative}", years[stem]])

    photos = len({stem for _relative, stem in written})
    print(f"\n{len(annotations)} annotated photos -> {photos} in the crop set")
    print(f"  {len(written)} crops written under {out}")
    print(f"  {len(missing_source)} photos had no file under data/source")
    print(f"  {len(no_quad)} photos had no detector quad holding the year")
    for stem in (missing_source + no_quad)[:5]:
        print(f"    skipped {stem}")
    print(f"  manifest {manifest}")
    return 0


def load_grey(path: Path) -> np.ndarray:
    """One crop as a 2-D array of grey levels - enough to compare two crops cheaply."""
    with Image.open(path) as handle:
        return np.asarray(handle.convert("L"), dtype=np.int16)


def check(args: argparse.Namespace) -> int:
    """Compare a built set with a reference set: names first, then pixels, then jitter strength."""
    built = Path(args.out)
    reference = Path(args.reference)
    problems = 0

    for variant in VARIANTS:
        built_names = {p.name for p in (built / variant).glob("*.jpg")}
        reference_names = {p.name for p in (reference / variant).glob("*.jpg")}
        missing, extra = reference_names - built_names, built_names - reference_names
        problems += len(missing) + len(extra)
        print(
            f"{variant}: {len(built_names)} built, {len(reference_names)} reference, "
            f"{len(missing)} missing, {len(extra)} extra"
        )
        for name in sorted(missing)[:3]:
            print(f"    missing {name}")
        for name in sorted(extra)[:3]:
            print(f"    extra   {name}")

    shared = sorted(
        {p.name for p in (built / "v0").glob("*.jpg")}
        & {p.name for p in (reference / "v0").glob("*.jpg")}
    )
    if not shared:
        print("\nno photo names in common - nothing to compare")
        return 1
    sample = shared[:: max(len(shared) // args.sample, 1)][: args.sample]
    print(f"\npixel comparison on {len(sample)} photos")

    distances: dict[str, list[float]] = {variant: [] for variant in VARIANTS}
    worst = {variant: 0 for variant in VARIANTS}
    for name in sample:
        for variant in VARIANTS:
            difference = np.abs(
                load_grey(built / variant / name) - load_grey(reference / variant / name)
            )
            distances[variant].append(float(difference.mean()))
            worst[variant] = max(worst[variant], int(difference.max()))

    for variant in VARIANTS:
        values = np.asarray(distances[variant])
        print(
            f"  {variant} vs reference: mean {values.mean():.2f} (worst photo {values.max():.2f}), "
            f"worst pixel {worst[variant]}"
        )
        if variant in ("v0", "v3"):
            # v0 and v3 have the same geometry as the reference set, so a real difference is
            # re-encoding noise; a larger one means the quad or the crop path changed.
            if values.max() > PIXEL_TOLERANCE or worst[variant] > PIXEL_MAX_TOLERANCE:
                problems += 1
                print(
                    f"    FAIL: {variant} differs from the reference by more than re-encoding noise"
                )

    # A jitter has to land in the same regime as the reference set's: far enough from v0 to be a
    # second view, close enough to still be the same coin. Both sets are measured the same way.
    print("\njitter strength, mean |difference| against v0 of the same set")
    for variant in ("v1", "v2"):
        built_gap = np.asarray(
            [
                float(
                    np.abs(
                        load_grey(built / variant / name) - load_grey(built / "v0" / name)
                    ).mean()
                )
                for name in sample
            ]
        )
        reference_gap = np.asarray(
            [
                float(
                    np.abs(
                        load_grey(reference / variant / name) - load_grey(reference / "v0" / name)
                    ).mean()
                )
                for name in sample
            ]
        )
        print(
            f"  {variant}: built median {np.median(built_gap):.1f}, "
            f"reference median {np.median(reference_gap):.1f}"
        )

    print(f"\n{'FAILED' if problems else 'OK'}: {problems} problem(s)")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    subparsers = parser.add_subparsers(dest="command", required=True)

    builder = subparsers.add_parser("build", help="write the four crops of every annotated photo")
    builder.add_argument("--annotations", default="data/annotations/date_boxes.csv")
    builder.add_argument("--out", default="data/reading_crops_new")
    builder.add_argument(
        "--limit", type=int, default=0, help="stop after N photos, for a smoke test"
    )
    builder.set_defaults(func=build)

    checker = subparsers.add_parser("check", help="compare a built set with a reference set")
    checker.add_argument("--out", default="data/reading_crops_new")
    checker.add_argument("--reference", default="data/reading_crops")
    checker.add_argument("--sample", type=int, default=40, help="photos compared pixel by pixel")
    checker.set_defaults(func=check)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
