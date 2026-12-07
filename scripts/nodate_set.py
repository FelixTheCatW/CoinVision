"""Build a set of coin photos with no readable date, for the refusal class.

Three sources, all derived from data/annotations/date_boxes.csv so nothing has to be photographed
again:

    second face  the other coin in a two-coin photo. 1633 photos carry exactly one annotated face,
                 and on these coins the dated face is the reverse while the obverse has no year at
                 all, so the other coin is a real coin, in a real photo, with no date anywhere.
                 Cropping to it uses the circles the localiser already finds.
    control      the same crop around the DATED coin. Without it the model can learn "small square
                 frame = no date" and the threshold then fires on real product photos.
    degraded     the whole photo shrunk until the annotated glyphs are about 8 px tall, and a second
                 variant at ~14 px with a blur. This is the class that actually occurs - "small,
                 blurred, glared" - and it is the only way to get it from photos that all have a
                 legible year. Label it by construction (glyph height), and record what the reader
                 still says, as a diagnostic rather than as the label.

Usage:

    uv run python scripts/nodate_set.py build --out data/nodate
    uv run python scripts/nodate_set.py baseline --out data/nodate
    uv run python scripts/nodate_set.py hard --out data/nodate
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageFilter

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from coinvision.localize import detect_coins, to_gray  # noqa: E402

# Shrink until the year's glyphs are this tall, in pixels of the saved frame. The reader was trained
# on 448x224 crops of the detector's quad, where a year is tens of pixels high; below ~10 px the
# digits stop being resolvable and the honest answer is "no date".
DEGRADED_GLYPH_PX = 8.0
BLURRED_GLYPH_PX = 14.0
BLUR_SIGMA = 1.5
CROP_MARGIN = 1.06  # around the coin's own circle
MAX_CLIPPED = 0.25  # skip a frame whose coin is cut off by more than this share of its box


class Slot(NamedTuple):
    """One annotated face: where its year sits, how tall the glyphs are, what kind it is."""

    cx: float
    cy: float
    glyph: float
    kind: str


def read_boxes(annotations: Path) -> dict[str, list[Slot]]:
    """image -> every annotated face of that image.

    Faces of every kind are read, not just engraved: a photo with an engraved face and a slab face
    must not look like "one dateless face left over", because the other face there carries a printed
    year. The caller decides, from the full row count.
    """
    boxes: dict[str, list[Slot]] = defaultdict(list)
    with annotations.open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            key = row["image"].strip()
            if not key or not (row["x1"] or "").strip():
                continue
            quad = [(float(row[f"x{i}"]), float(row[f"y{i}"])) for i in range(1, 5)]
            boxes[key].append(Slot(
                cx=sum(p[0] for p in quad) / 4,
                cy=sum(p[1] for p in quad) / 4,
                glyph=math.dist(quad[0], quad[3]),
                kind=row["kind"].strip(),
            ))
    return boxes


def square_box(
    cx: float, cy: float, radius: float, size: tuple[int, int]
) -> tuple[int, int, int, int]:
    half = radius * CROP_MARGIN
    return (
        max(0, int(round(cx - half))),
        max(0, int(round(cy - half))),
        min(size[0], int(round(cx + half))),
        min(size[1], int(round(cy + half))),
    )


def clipped_share(box: tuple[int, int, int, int], cx: float, cy: float, radius: float) -> float:
    """How much of the coin's square is outside the photo."""
    full = (2 * radius * CROP_MARGIN) ** 2
    return 1.0 - ((box[2] - box[0]) * (box[3] - box[1])) / full


def cmd_build(args: argparse.Namespace) -> int:
    out = Path(args.out)
    (out / "second_face").mkdir(parents=True, exist_ok=True)
    (out / "control").mkdir(parents=True, exist_ok=True)
    (out / "degraded").mkdir(parents=True, exist_ok=True)

    boxes = read_boxes(REPO / "data/annotations/date_boxes.csv")
    # Exactly one face in the whole file, and that face engraved: anything else either has a second
    # dated face (so no dateless coin is left in the frame) or an unknown kind.
    pool = [
        key for key, value in boxes.items()
        if len(value) == 1 and value[0].kind == "engraved"
    ]
    print(f"photos with exactly one engraved face and no other row: {len(pool)}")
    if args.limit:
        pool = pool[: args.limit]

    rng = np.random.default_rng(0)
    degrade_pool = set(rng.permutation(pool)[: args.degrade].tolist())

    rows: list[dict[str, object]] = []
    skipped: Counter[str] = Counter()
    for number, key in enumerate(pool, start=1):
        path = REPO / key
        if not path.is_file():
            skipped["missing file"] += 1
            continue
        year = Path(key).stem.rsplit("-", 1)[-1]
        with Image.open(path) as handle:
            image = handle.convert("RGB")
        slot = boxes[key][0]
        cx, cy, glyph = slot.cx, slot.cy, slot.glyph
        circles = detect_coins(to_gray(image), max_coins=args.max_coins)
        if len(circles) < 2:
            skipped[f"coins={len(circles)}"] += 1
            continue
        home = next(
            (index for index, circle in enumerate(circles)
             if math.dist((cx, cy), (circle.cx, circle.cy)) <= circle.radius * 1.1),
            None,
        )
        if home is None:
            skipped["dated face not matched to a circle"] += 1
            continue
        dated = circles[home]
        other = circles[1 - home]

        # control first: a frame of the same size and shape, but holding the date
        box = square_box(dated.cx, dated.cy, dated.radius, image.size)
        share = clipped_share(box, dated.cx, dated.cy, dated.radius)
        if share <= MAX_CLIPPED:
            name = f"{Path(key).stem}_ctrl.png"
            image.crop(box).save(out / "control" / name)
            rows.append({
                "image": str(out / "control" / name), "label": 1, "source": "control",
                "source_image": key, "year": year,
                "why": f"same crop around the dated coin, clip {share:.2f}",
                "glyph_px": round(glyph, 1),
            })

        box = square_box(other.cx, other.cy, other.radius, image.size)
        share = clipped_share(box, other.cx, other.cy, other.radius)
        if share > MAX_CLIPPED:
            skipped["second coin cut off"] += 1
            continue
        name = f"{Path(key).stem}_a.png"
        image.crop(box).save(out / "second_face" / name)
        rows.append({
            "image": str(out / "second_face" / name), "label": 0, "source": "second_face",
            "source_image": key, "year": "", "why": "the other coin: obverse carries no year",
            "glyph_px": "",
        })

        if key in degrade_pool:
            scale = min(1.0, DEGRADED_GLYPH_PX / max(glyph, 1e-6))
            small = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            )
            name = f"{Path(key).stem}_b1.png"
            small.save(out / "degraded" / name)
            rows.append({
                "image": str(out / "degraded" / name), "label": 0, "source": "degraded_small",
                "source_image": key, "year": year,
                "why": f"glyphs {DEGRADED_GLYPH_PX:.0f}px after x{scale:.3f} downscale",
                "glyph_px": round(glyph * scale, 1),
            })

            scale = min(1.0, BLURRED_GLYPH_PX / max(glyph, 1e-6))
            soft = image.resize(
                (max(1, int(image.width * scale)), max(1, int(image.height * scale))),
                Image.LANCZOS,
            ).filter(ImageFilter.GaussianBlur(BLUR_SIGMA))
            name = f"{Path(key).stem}_b2.png"
            soft.save(out / "degraded" / name)
            rows.append({
                "image": str(out / "degraded" / name), "label": 0, "source": "degraded_blur",
                "source_image": key, "year": year,
                "why": f"glyphs {BLURRED_GLYPH_PX:.0f}px after x{scale:.3f} plus blur {BLUR_SIGMA}",
                "glyph_px": round(glyph * scale, 1),
            })

        if number % 50 == 0 or number == len(pool):
            print(f"[{number}/{len(pool)}] frames {len(rows)}, skipped {dict(skipped)}", flush=True)

    table = out / "all.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    by_source = Counter(str(row["source"]) for row in rows)
    print()
    print(f"frames written: {len(rows)} -> {table}")
    for source, count in sorted(by_source.items()):
        print(f"  {source}: {count}")
    print(f"skipped: {dict(skipped)}")
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """What the shipped pipeline says today - the number a refusal has to beat."""
    import onnxruntime as ort

    from coinvision.date_detector import DateDetector
    from coinvision.pipeline import run

    out = Path(args.out)
    session = ort.InferenceSession(
        str(REPO / "onnx/window_scorer.onnx"), providers=["CPUExecutionProvider"]
    )
    detector = DateDetector(REPO / "onnx/date_detector.onnx", REPO / "onnx/date_detector.json")
    meta = json.loads((REPO / "onnx/window_scorer.json").read_text(encoding="utf-8"))
    threshold = float(meta.get("threshold", 0.1))

    with (out / "all.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if args.per_source:
        rng = np.random.default_rng(0)
        kept: list[dict[str, str]] = []
        for source in sorted({row["source"] for row in rows}):
            subset = [row for row in rows if row["source"] == source]
            take = min(args.per_source, len(subset))
            kept.extend(subset[i] for i in rng.permutation(len(subset))[:take])
        print(f"sampled {len(kept)} of {len(rows)} frames, {args.per_source} per source")
        rows = kept

    results = []
    for number, row in enumerate(rows, start=1):
        with Image.open(row["image"]) as handle:
            image = handle.convert("RGB")
        answer = run(image, session, detector=detector, meta=meta, threshold=threshold)
        results.append({
            "image": row["image"], "label": row["label"], "source": row["source"],
            "source_image": row["source_image"], "year": row["year"],
            "score": round(answer.score, 6), "has_date": answer.has_date,
            "windows": len(answer.candidates),
            "detector_windows": sum(1 for c in answer.candidates if c.source == "detector"),
            "best_source": answer.best.source if answer.best else "",
        })
        if number % 50 == 0 or number == len(rows):
            name = Path(row["image"]).name
            print(f"[{number}/{len(rows)}] {name} score {answer.score:.3f}", flush=True)

    with (out / "baseline.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print()
    for source in sorted({row["source"] for row in results}):
        subset = [row for row in results if row["source"] == source]
        scores = np.array([row["score"] for row in subset])
        said_yes = sum(1 for row in subset if row["has_date"])
        no_windows = sum(1 for row in subset if not row["windows"])
        print(
            f"{source:<14} n={len(subset):<5} says 'date yes' {said_yes:<5} "
            f"({said_yes / len(subset):.3f})  median p {np.median(scores):.3f}  "
            f"no windows {no_windows}"
        )
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    """Record what the shipped reader says on each frame.

    The degraded frames need this most: their label rests on "the glyphs are ~8 px", and if the
    reader still returns the true year the frame is a hard positive, not a negative. The same pass
    on the obverses shows the other half of the problem - how often the reader invents a year.
    """
    import onnxruntime as ort
    from PIL import Image as PILImage

    from coinvision.date_detector import DateDetector
    from coinvision.pipeline import (
        _fit_aspect,  # noqa: PLC2701 - the demo's aspect rule, kept in one place
        crop_corners,
        run,
    )

    out = Path(args.out)
    reader_meta = json.loads((REPO / "onnx/reading_reader.json").read_text(encoding="utf-8"))
    readers = [
        ort.InferenceSession(str(REPO / f"onnx/reading_reader_{fold}.onnx"),
                             providers=["CPUExecutionProvider"])
        for fold in range(5)
    ]
    width = int(reader_meta["input"]["width"])
    height = int(reader_meta["input"]["height"])
    scorer = ort.InferenceSession(
        str(REPO / "onnx/window_scorer.onnx"), providers=["CPUExecutionProvider"]
    )
    detector = DateDetector(REPO / "onnx/date_detector.onnx", REPO / "onnx/date_detector.json")
    meta = json.loads((REPO / "onnx/window_scorer.json").read_text(encoding="utf-8"))

    with (out / "all.csv").open(newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle)
                if not args.sources or row["source"] in args.sources.split(",")]
    if args.limit:
        rows = rows[: args.limit]

    results = []
    for number, row in enumerate(rows, start=1):
        with PILImage.open(row["image"]) as handle:
            image = handle.convert("RGB")
        answer = run(image, scorer, detector=detector, meta=meta)
        candidates = answer.candidates
        # the demo's rule: read the winner if it is a detector quad, else the best detector proposal
        # identity, not equality: a candidate holds a numpy quad, so == is not a usable test
        index = next(
            (i for i, candidate in enumerate(candidates) if candidate is answer.best), None
        )
        if index is None or candidates[index].source != "detector":
            detector_windows = [i for i, c in enumerate(candidates) if c.source == "detector"]
            index = (
                max(detector_windows, key=lambda i: candidates[i].score)
                if detector_windows else None
            )

        year, confidence = "", 0.0
        if index is not None:
            box = _fit_aspect(candidates[index].corners, width / height)
            crop = crop_corners(image, box, (width, height), PILImage.Resampling.BILINEAR)
            batch = np.asarray(crop, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
            average = np.zeros((4, 10), dtype=np.float64)
            for session in readers:
                output = session.run(None, {reader_meta["input"]["name"]: batch})[0]
                logits = np.asarray(output, dtype=np.float64)[0]
                shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
                average += shifted / shifted.sum(axis=1, keepdims=True) / len(readers)
            winners = average.argmax(axis=1)
            year = "".join(str(int(digit)) for digit in winners)
            confidence = float(np.prod(average[np.arange(4), winners]))

        results.append({
            "image": row["image"], "label": row["label"], "source": row["source"],
            "source_image": row["source_image"], "true_year": row["year"],
            "reader_year": year, "reader_confidence": round(confidence, 4),
            "score": round(answer.score, 6),
        })
        if number % 50 == 0 or number == len(rows):
            print(f"[{number}/{len(rows)}] {Path(row['image']).name} {year or '-'} "
                  f"{confidence:.3f}", flush=True)

    with (out / "reader.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    print()
    for source in sorted({row["source"] for row in results}):
        subset = [row for row in results if row["source"] == source]
        invented = sum(1 for row in subset if row["reader_year"])
        right = sum(1 for row in subset
                    if row["true_year"] and row["reader_year"] == row["true_year"])
        print(f"{source:<15} n={len(subset):<5} reader said something {invented:<5} "
              f"({invented / len(subset):.3f})  matched truth {right}")
    return 0


def cmd_labels(args: argparse.Namespace) -> int:
    """Merge the frames, the mined windows and the reader's answers into one label file.

    The rule is the reader's, not the transform's: a degraded frame whose year the pipeline still
    reads correctly is a readable frame, so it is a hard positive - teaching "no date" there would
    teach the model to disbelieve its own reading. Everything else the reader invents a year on, or
    stays silent on, is a negative, and the two are kept apart because they are not equally hard.
    """
    out = Path(args.out)
    with (out / "all.csv").open(newline="", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))

    reader: dict[str, dict[str, str]] = {}
    reader_path = out / "reader.csv"
    if reader_path.is_file():
        with reader_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                reader[row["image"]] = row

    hard_path = out / "hard.csv"
    hard = []
    if hard_path.is_file():
        with hard_path.open(newline="", encoding="utf-8") as handle:
            hard = list(csv.DictReader(handle))

    labels: list[dict[str, object]] = []
    for row in frames:
        said = reader.get(row["image"], {})
        year = said.get("reader_year", "")
        correct = bool(row["year"]) and year == row["year"]
        if row["source"] == "control":
            label, why = 1, "dated frame, kept as the control"
        elif row["source"] == "second_face":
            label, why = 0, "obverse: no year in the frame at all"
        elif correct:
            label, why = 1, f"{row['source']}: the reader still reads {year}, so it is readable"
        else:
            label = 0
            why = (f"{row['source']}: reader said {year or 'nothing'}"
                   + (f" instead of {row['year']}" if year else ""))
        difficulty = ""
        if label == 0:
            difficulty = "hard" if year else "easy"
        labels.append({
            "image": row["image"], "label": label, "source": row["source"],
            "source_image": row["source_image"], "difficulty": difficulty, "why": why,
            "reader_year": year, "reader_confidence": said.get("reader_confidence", ""),
        })

    for row in hard:
        labels.append({
            "image": row["image"], "label": 0, "source": "hard_window",
            "source_image": row["source_image"], "difficulty": "hard",
            "why": row["why"], "reader_year": "", "reader_confidence": "",
        })

    with (out / "labels.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(labels[0].keys()))
        writer.writeheader()
        writer.writerows(labels)

    print(f"labels written: {len(labels)} -> {out / 'labels.csv'}")
    print()
    print(f"{'source':<15} {'label 1':>8} {'label 0':>8} {'hard 0':>8} {'easy 0':>8}")
    for source in sorted({str(row["source"]) for row in labels}):
        subset = [row for row in labels if row["source"] == source]
        ones = sum(1 for row in subset if row["label"] == 1)
        zeros = sum(1 for row in subset if row["label"] == 0)
        hard_zero = sum(1 for row in subset if row["label"] == 0 and row["difficulty"] == "hard")
        easy_zero = sum(1 for row in subset if row["label"] == 0 and row["difficulty"] == "easy")
        print(f"{source:<15} {ones:>8} {zeros:>8} {hard_zero:>8} {easy_zero:>8}")
    positives = sum(1 for row in labels if row["label"] == 1)
    print()
    print(f"positives {positives}, negatives {len(labels) - positives}")
    return 0


def cmd_hard(args: argparse.Namespace) -> int:
    """The windows that already score ~1.0 without overlapping the year - the saturation fix."""
    import onnxruntime as ort
    from PIL import Image as PILImage

    out = Path(args.out)
    (out / "hard").mkdir(parents=True, exist_ok=True)
    cache = np.load(REPO / args.cache, allow_pickle=True)
    crops = cache["crops"]
    containment = cache["containment"]
    images = cache["image"]
    years = cache["year"]
    photo = cache["photo"]

    session = ort.InferenceSession(
        str(REPO / "onnx/window_scorer.onnx"), providers=["CPUExecutionProvider"]
    )
    scores = np.empty(len(crops), dtype=np.float32)
    batch = 1024
    for start in range(0, len(crops), batch):
        chunk = crops[start:start + batch].astype(np.float32).transpose(0, 3, 1, 2) / 255.0
        logits = session.run(None, {"windows": chunk})[0].reshape(-1)
        scores[start:start + batch] = 1.0 / (1.0 + np.exp(-logits))
        print(f"scored {min(start + batch, len(crops))}/{len(crops)}", flush=True)

    picked = np.where((containment < args.containment) & (scores >= args.score))[0]
    print(f"candidates: {len(crops)}, score >= {args.score} without overlap: {len(picked)}")

    # The saturation is per photo as much as per crop, so cap how many one photo may contribute and
    # keep the worst offenders first: a few hundred images times two is enough to teach the class.
    order = picked[np.argsort(-scores[picked])]
    per_photo: Counter[int] = Counter()
    chosen: list[int] = []
    for index in order:
        owner = int(photo[index])
        if per_photo[owner] >= args.per_photo:
            continue
        per_photo[owner] += 1
        chosen.append(int(index))
        if len(chosen) >= args.limit:
            break
    print(f"kept {len(chosen)} from {len(per_photo)} photos")

    rows = []
    for rank, index in enumerate(chosen):
        name = f"hard/{rank:05d}.png"
        PILImage.fromarray(crops[index]).save(out / name)
        rows.append({
            "image": str(out / name), "label": 0, "source": "hard_window",
            "source_image": str(images[photo[index]]), "year": str(years[photo[index]]),
            "why": f"score {scores[index]:.4f}, containment {containment[index]:.3f}",
            "glyph_px": "",
        })

    with (out / "hard.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"written: {len(rows)} crops -> {out / 'hard.csv'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", default="data/nodate", help="output directory")
    sub = parser.add_subparsers(dest="command", required=True)

    build = sub.add_parser("build", help="cut the frames and write all.csv")
    build.add_argument("--limit", type=int, default=0, help="only the first N photos, for a pilot")
    build.add_argument("--degrade", type=int, default=800, help="how many photos to degrade")
    build.add_argument("--max-coins", type=int, default=2)
    build.set_defaults(func=cmd_build)

    baseline = sub.add_parser("baseline", help="run the shipped pipeline over the frames")
    baseline.add_argument("--per-source", type=int, default=0,
                          help="sample this many frames per source instead of all of them")
    baseline.set_defaults(func=cmd_baseline)

    read = sub.add_parser("read", help="record the shipped reader's answer on every frame")
    read.add_argument("--sources", default="", help="comma separated sources, empty for all")
    read.add_argument("--limit", type=int, default=0)
    read.set_defaults(func=cmd_read)

    labels = sub.add_parser("labels", help="merge frames, mined windows and reader answers")
    labels.set_defaults(func=cmd_labels)

    hard = sub.add_parser("hard", help="mine high-scoring windows that do not hold the year")
    hard.add_argument("--cache", default="data/annotations/windows_cache_mixed.npz")
    hard.add_argument("--score", type=float, default=0.9)
    hard.add_argument("--containment", type=float, default=0.1)
    hard.add_argument("--limit", type=int, default=3000, help="how many crops to keep")
    hard.add_argument("--per-photo", type=int, default=2)
    hard.set_defaults(func=cmd_hard)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
