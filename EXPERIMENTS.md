# Experiment log

Every number below was produced by a real run on the GTX 1050 Ti in this repository and lives in
`runs/` (git-ignored). "Last-digit accuracy" is the metric that matters: years 1830-1837 share the
prefix `183`, so the task is a 7-way classification of the final digit.

## Dataset

| year | source | manifest | train | val |
|---|---|---|---|---|
| 1830 | 26 | 26 | 21 | 5 |
| 1831 | 240 | 240 | 192 | 48 |
| 1832 | 599 | 587 | 470 | 117 |
| 1833 | 181 | 178 | 142 | 36 |
| 1835 | 142 | 140 | 112 | 28 |
| 1836 | 277 | 274 | 219 | 55 |
| 1837 | 318 | 311 | 249 | 62 |
| total | 1783 | 1756 | 1405 | 351 |

27 images were dropped as pixel duplicates; there is no 1834. The photos are a mixture of NGC slabs
(the year is printed on the label) and raw obverse/reverse pairs (the year is engraved, a few dozen
pixels high in the original 1600x800 frame).

## Protocol

- `coinvision split data/manifests/all.csv --folds 5` writes five folds that are stratified by year
  and never split the shots of one listing across train/val (42 of 351 val images used to share a
  listing with train).
- All comparisons run all five folds, `--deterministic`, with the in-memory pixel cache.
- Determinism is verified: two runs of the same config reproduce the loss to nine decimal places.

## Results

| # | change | last-digit acc | macro F1 | scope |
|---|---|---|---|---|
| 1 | from scratch, 30 ep | 0.516 | 0.380 | single split |
| 2 | + ImageNet init, 30 ep | 0.8376 | 0.7973 | single split |
| 3 | + grouping, deterministic, 30 ep | 0.8519 +- 0.0178 | 0.8115 | 5 folds, pooled 1496/1756 |
| 4 | balanced class weights | 0.7927 +- 0.0116 | 0.7285 | 5 folds |
| 5 | 60 epochs | 0.8588 +- 0.0154 | 0.8203 | 5 folds |
| 6 | input 896x448, batch 8, 30 ep | 0.8079 | 0.6810 | fold0 |
| 7 | crops of the native photo, 30 ep | 0.6300 | 0.4070 | fold0 |
| 8 | stacked views (frame+label+date, 9 ch) | 0.7542 | 0.6264 | fold0 |
| 9 | test-time views (3 flip-free) | 0.8475 / 0.8409 / 0.8262 | - | folds 0-2 |
| 10 | **augment + 60 ep + smoothing + cosine** | **0.8758 +- 0.0199** | **0.8149** | 5 folds, pooled 1538/1756 |
| 11 | + bag of two seeds | 0.8833 | 0.8386 | 5 folds, pooled 1551/1756 |

Reference points for rows 6-9: the plain fold0 model scores 0.8616 there.

### Row 10, the recipe now in `configs/default.toml`

Screen on fold0 first: baseline 0.8616 / macro F1 0.7999, augment+60 ep 0.8898 / 0.8609, label
smoothing alone 0.8362 / 0.7535, cosine alone 0.8616 / 0.8420, combination 0.9068 / 0.8721.
Full cross-validation of the combination: +2.39 pp paired over the folds (sd 1.68, t = 3.17).
Best epochs land at 39-57 of 60, so the old 30-epoch budget was cutting training short.

Per digit, pooled over the folds (30-epoch baseline -> recipe):

| digit | n | recall | F1 |
|---|---|---|---|
| 0 | 26 | 0.615 -> 0.462 | 0.762 -> 0.600 |
| 1 | 240 | 0.942 -> 0.950 | 0.917 -> 0.929 |
| 2 | 587 | 0.917 -> 0.934 | 0.895 -> 0.904 |
| 3 | 178 | 0.697 -> 0.725 | 0.740 -> 0.777 |
| 5 | 140 | 0.650 -> 0.700 | 0.674 -> 0.745 |
| 6 | 274 | 0.807 -> 0.869 | 0.807 -> 0.847 |
| 7 | 311 | 0.900 -> 0.916 | 0.900 -> 0.931 |

Everything improved except 1830, which label smoothing and augmentation squeeze further; bagging two
seeds brings it back to 0.577 recall (F1 0.698) and is the only thing that measurably helps it.

## Finding the date before classifying it

`src/coinvision/localize.py` is the label-free pre-step: coin circle, ring unwrap, upright crops. It
exists because the classifier cannot rescue a frame in which the year is a few pixels high, and it
answers confidently on frames it has never seen (a blank white canvas scores 0.66 on 1836).

What works, measured:

| step | evidence |
|---|---|
| circle detection (gradient voting + rim profile) | synthetic disc: radius within 12%, centre within 25 px; a two-coin frame: both circles found, radius within 15% |
| ring unwrap and upright crop | a candidate at -90 deg turns vertical stripes horizontal and the reverse; crops are resampled with an explicit affine, so the orientation is testable |
| coverage | 31 windows per band, two bands, 46 deg wide at an 11.5 deg step: any run of four digits spans far less than 46 deg, so it lies inside at least one window by construction |

The rim radius is now the outermost strong ring of the radial gradient profile, not the tallest one:
a shield or a portrait closes its own contour inside the rim and used to win the peak, which put the
year outside the circle on two photos out of five. Measured over the 271 `engraved` annotations (the
quad is assigned to the circle whose rim is nearest to it):

| rim radius | p50 | p75 | p90 | year outside the circle | a window holds the year |
|---|---|---|---|---|---|
| tallest peak (before) | 0.99 | 1.04 | 1.80 | 117/271 = 43% | 83% |
| outermost strong peak (now) | 0.97 | 1.01 | 1.18 | 76/271 = 28% | 91% |

The last column is the demo's geometry - 110 deg arc, 12 deg step, one band 0.32-1.02 R - counted as
containment of the whole quad at >= 0.99. Both columns are the share of photos, not of quads.

A circle whose rim is not visible round the whole arc is not a coin, and the accumulator does find
such circles: on `6a5efac8ba5568d05aa7c8d6-1-1837.webp` it returned (848, 549, r=162) on the caption
beside the coin. Candidates are now scored by their rim - the 10th percentile of the per-angle
gradient peak in a +-10% band, over its median - and skipped below 0.12, with the next peak tried
instead: a real rim scores 0.50-0.85, a caption 0.00. The filter drops 36 of 271 circles, 32 of them
junk and 4 that happened to hold the year, so "year outside the circle" stays at 28% while "a circle
smaller than the coin" disappears from the previews. Two circles are found on 251 of 270 photos
instead of 268; the rest keep the one circle that passed.

The sweep step is 24 deg, not 12: neighbouring windows used to overlap by 89%, nine copies of one arc.
At 15 windows per coin (30 per frame instead of 60) the share of years inside a single window is
90.8% against 91.1% at step 12, and a request drops from ~1.2 s to ~0.8 s.

The ranker was retrained on that grid: recall@1@0.9 0.912 +- 0.052 over five folds, up from 0.821,
recall@5@0.9 0.936, median top-1 containment 1.000, ceiling 94% (15 photos have no window holding the
whole year). It takes three negatives per positive window now, not six: at 1:6 sigmoid sat at 0.43 on
true windows, so the demo's 0.5 threshold rejected half of the photos whose top window did hold the
year. At 1:3 positives score 0.98 and 98% of photos pass, 94% of them with the year in the top window.
That grid is superseded by the two-band one below: recall@1@0.9 0.907 +- 0.056 at a 97.2% ceiling.

What does not work yet:

- **Choosing the window by the classifier's own confidence.** Two runs, both ranked by the product of
  the digit probabilities:
  - glyph runs only (five candidates per coin, 16 photos): 2/16 correct, while the same model on the
    same 16 photos scores 16/16 on the full frame, and some candidate was right in 6/16;
  - the full ring sweep (124 candidates per photo, 12 photos): 1/12 correct. The fraction of runs
    where some candidate is right is not usable evidence here - with 124 guesses per photo, a model
    biased towards the common classes hits the right one by chance.
  In both cases the confidence peaks on windows holding shield detail or legend letters, so it is an
  anti-selector, not a selector.
- **Glyph grouping.** After unwrapping, dark blobs are grouped into runs of four glyphs of similar
  height at one radius. On a real photo the filter keeps 131 glyphs per coin (legend letters plus the
  beaded border, which starts around 0.95R) and the top-scoring run lands on "REX" of the legend -
  confirmed by eye on the six best crops of one photo: none contained the year.

Consequence: the localiser can generate candidates and upright crops, but deciding which one is the
year needs supervision - either boxes for a detector, or a classifier trained on crop labels. Until
one of those exists, the whole-frame model stays the thing that answers.

## The grid was the ceiling: 26 misses and a second band

Measured over the 270 engraved annotations, with the year counted as covered when at least 90% of
the annotated quad falls inside a window - through the same affine that builds the crop, sampling a
64x64 grid inside the quad, not through the training cache:

| grid | photos | covered | windows per frame |
|---|---|---|---|
| one band 0.32-1.02, step 24 (before) | 270 | 0.904 | 29 |
| one band to 1.10 | 270 | 0.907 | 29 |
| one band to 1.14 | 270 | 0.915 | 29 |
| step 12 instead of 24 | 270 | 0.904 | 58 |
| arc 120 + band to 1.12 | 270 | 0.915 | 29 |
| two bands 0.30-1.10 + 0.60-1.25 (now) | 270 | 0.933 | 58 |

Every one of the 26 photos the single band misses has the year's centre outside the detected circle.
Eight of them are at 1.12-1.32 R with the year reaching 1.23-1.50 R: just past the outer edge of the
band, on circles whose rim score is a real 0.39-0.78, so the circle is right and only the band is
too narrow. The other 18 are 1.6-3.8 R away, i.e. the detected circle is not the coin at all - 19 of
those photos also carry a slab annotation, and a contact sheet of the 18 quads showed 17 of them with
the year engraved in metal: the coin is simply small in the frame and the detector found something
else.

Rejected: raising `max_coins` to 3, which "recovered" 24 of the 26. The rim-score probe shows why that
number is empty - of the 34 candidate circles that do cover a year, the median rim score is 0.006 and
23 of them score below the 0.12 filter, i.e. they are exactly the peaks the filter throws away. A
circle whose centre is off by two radii makes windows all over the frame, and one of them lands on
the year by accident. Proposals got sprayed; the coin was not found.

Adopted: the second band. Same 269 photos, same code, only the grid changed:

| | one band | two bands |
|---|---|---|
| windows per frame | 30 | 58 |
| crops in the cache | 7815 | 14880 |
| windows positive at containment 0.9 | 500 | 924 |
| ceiling, cache metric | 94% (15 photos) | 97.2% (7 photos) |
| ceiling, crop-affine metric | 0.904 | 0.937 |
| recall@1@0.9, five folds | 0.912 +- 0.052 | 0.907 +- 0.056 |
| recall@5@0.9, five folds | 0.936 | 0.964 |
| recall@1@0.9 on photos that have a good window | ~0.97 | 1.000 +- 0.000 |
| verdict passes, end to end | 0.956 | 0.996 |
| of passes, top-1 holds the year | 0.903 | 0.877 |
| seconds per photo, CPU | 0.47 | 0.44 |

The read: the ceiling moved 3.3 pp and the verdict now passes nearly every photo that has a date,
while recall@1 did not move at all - the ranker was already at the ceiling of the old grid, and is
now perfect on every photo whose proposals contain a good window. What got worse is precision at the
0.5 threshold (0.903 -> 0.877): the wider band lets borderline windows through, so the threshold is
the next thing to look at, not the model.

Two data notes from the same pass:

- One photo (`6708f0b96213d00cabaee8c4-2-1832.webp`, a quad at 0.9 deg with the digits on white stock)
  was reclassified `engraved` -> `slab`: its crop shows printed text, not metal.
- 22 photos carry both an `engraved` and a `slab` row (a slab photo that shows the coin as well as the
  label). `annotation_kinds` keeps the kind of the first filled row, so 19 of them leave the ranker's
  training set: 250 of the 277 boxed photos train. Fixing that is worth ~19 photos of engraved data,
  and it is the reason the "270 annotated years" and "250 training photos" do not match.

## What 1600 annotated photos bought

The ranker was the last thing that could be improved by looking at data instead of at code, so the
whole annotation file was filled in: 1770 boxes over 1747 photos, up from 300 boxes over 277. The
pass also tagged the domain - 114 rows are printed labels on NGC stock and are excluded, so 1637
photos train. Five photos carry no box and no kind: they are the first real "no legible date"
examples and they are not enough to train a negative class.

The cache over that set: 97170 windows, 5793 positives at containment 0.9 (6.0%, the same rate as
before), and 56 photos where no window holds the whole year, i.e. a ceiling of 96.6%.

| | 250 photos | 1637 photos |
|---|---|---|
| folds, recall@1@0.9 | 0.816 0.880 0.980 0.918 0.942 | 0.932 0.924 0.958 0.933 0.910 |
| pooled recall@1@0.9 | 0.907 +- 0.056 | 0.931 +- 0.015 |
| recall@5@0.9 | 0.964 +- 0.027 | 0.963 +- 0.004 |
| recall@1@0.9 given a good window | 1.000 | 1.000 |
| ceiling, cache metric | 97.2% | 96.6% |

The mean moved 2.4 pp, which is the smaller half of the result: the fold spread fell from +-0.056 to
+-0.015. One fold used to give 0.816 and another 0.980, so any model comparison was noise; now the
number is reproducible and A/B changes can be read off it.

End to end on those same 1747 photos, the two models through the identical pipeline:

| | 250-photo model | 1637-photo model |
|---|---|---|
| recall@1@0.9 | 0.842 | 0.872 |
| ceiling | 0.917 | 0.917 |
| verdict passes at 0.5 | 0.978 | 0.888 |
| of passes, top-1 right | 0.859 | 0.943 |
| seconds per photo, CPU | 0.52 | 0.42 |

Ranking improved and the score scale moved. On the reference photo every window holding the year
scores 0.105 / 0.066 / 0.028 and every window that does not is below 0.018; the 250-photo model put
the same three at 0.956 / 0.906 / 0.833 but also lifted a window with no year at all to 0.869. The
new model separates the classes better in rank and worse in level, so the 0.5 cut - calibrated on the
old level - rejected photos it used to accept.

Sweeping the cut over the 1747 photos:

| threshold | passes | of passes, top-1 right |
|---|---|---|
| 0.02 | 0.983 | 0.886 |
| 0.05 | 0.977 | 0.892 |
| **0.10** | **0.971** | **0.897** |
| 0.15 | 0.961 | 0.904 |
| 0.20 | 0.949 | 0.911 |
| 0.30 | 0.933 | 0.921 |
| 0.50 | 0.888 | 0.943 |

0.10 is the operating point: it answers on 97.1% of photos against 97.8% for the old model, and 3.8
pp more of those answers are right. It now lives in the model metadata as `threshold` and both
consumers read it, so the cut travels with the score scale that produced it instead of being a
constant in the demo and another one in the minimal solution.

Rejected in the same sweep: a top1/top2 gap rule. Gap >= 0.01 drops coverage to 0.772 at 0.874
precision, and 0.05 to 0.401. Negatives are near zero now, so the gap is almost the score itself,
and the rule only fires on photos where the year sits in two overlapping windows - it throws away
correct answers, not wrong ones.

Where the remaining error is: precision cannot exceed the 0.917 ceiling, and `recall@1@0.9 given a
good window` is 1.000, so nothing is left to win in the ranker. The 8.3% of photos without a
suitable window are a detection problem - the coin is small in the frame, or the circle found is not
the coin.

One practical rule for whoever regenerates the master file: it must not carry a UTF-8 BOM.
`read_manifest` opens it as plain utf-8, so a BOM renames the first column to `\ufeffimage` and every
consumer - this script and `date_annotations.py check` - silently sees no image paths at all.

## Stop sweeping, predict the block

The previous section ended on a diagnosis: the ceiling was 0.917, `recall@1@0.9 given a good window`
was 1.000, so the ranker had nothing left to win and the 8.3% of photos without a suitable window
were a detection problem. This is the detector.

Design: a small U-Net over a letterboxed 512x320 canvas emits seven maps at stride 4 - a heatmap of
the block centre, the block width and height as canvas fractions, the doubled angle as (cos, sin),
and a sub-cell offset. The offset is not a refinement: at stride 4 the centre is otherwise up to
4 canvas pixels out, which is about 12 pixels on a 1500 px photo, and no crop holding a 50 px year
block survives that. Measured on the same two folds and 12 epochs, the offset alone moved coverage
from 0.676 / 0.490 to 0.864 / 0.834.

Two geometry bugs cost a day between them, and both were invisible in the loss:

- The heatmap gaussian was centred at `round(cx / stride - 0.5)` while the regression was written to
  `round(cx / stride)`. The peak landed on a cell whose regression target was zero, so the model
  learned "centre here, size zero" and coverage sat at exactly 0.000 for every epoch. Fixed by
  centring the gaussian on the cell centre and smearing the regression across the plateau, so a peak
  on a neighbouring cell still reads a usable box.
- `containment` mixed up two components of the 2x2 inverse, so a quad did not contain itself: 0.149
  instead of 1.0. Every number produced before that fix was meaningless, and the only reason it was
  caught is a self-containment check on a synthetic quad.

Five folds, 25 epochs each:

| fold | 0 | 1 | 2 | 3 | 4 | pooled |
|---|---|---|---|---|---|---|
| covered@0.9 | 0.959 | 0.949 | 0.974 | 0.964 | 0.977 | 0.965 +- 0.010 |

0.965 against 0.917 for the sweep - the detector alone beats the grid's ceiling by 4.8 pp. The union
of the two sources is 0.995, and the mixed candidate cache (97170 arc windows plus 4906 detector
crops over the same 1637 photos) has no photo without a covering candidate at all: a ceiling of 100%.

One epoch cost 200 s, not the 130 s measured earlier: the card settles at 81 C and throttles, and the
whole run took 7 h rather than the estimated 4.5. Batch 16 is not the way out - 4.8 s per step against
1.2 for batch 8, because 4 GiB of memory starts thrashing.

One ranker over both candidate types, 40 epochs, five folds:

| | sweep only | sweep + detector |
|---|---|---|
| folds, recall@1@0.9 | 0.932 0.924 0.958 0.933 0.910 | 0.960 0.943 0.991 0.982 0.978 |
| pooled recall@1@0.9 | 0.931 +- 0.015 | 0.971 +- 0.017 |
| recall@5@0.9 | 0.963 +- 0.004 | 0.998 +- 0.001 |
| ceiling, cache metric | 96.6% | 100.0% |

End to end on the 1747 annotated photos, through the same pipeline both sides:

| | sweep + 1637-photo ranker | sweep + detector + mixed ranker |
|---|---|---|
| recall@1@0.9 | 0.872 | 0.927 |
| ceiling | 0.917 | 0.995 |
| candidates per photo | 58 | 63 |

On the 353 photos of the detector's own held-out fold - the part the deployed model never saw - the
same pipeline gives 0.992 ceiling and 0.921, so the 0.927 is not inflated by the detector scoring its
own training crops.

### The verdict stopped working

| threshold | passes | of passes, top-1 right |
|---|---|---|
| 0.05 | 1.000 | 0.927 |
| 0.10 | 1.000 | 0.927 |
| 0.50 | 1.000 | 0.927 |
| 0.90 | 0.996 | 0.931 |

The cut no longer cuts. With the detector in the candidate list, 10.3% of candidates are positives
instead of 6.0%, the ranker answers on every photo, and precision equals accuracy because nothing is
ever rejected. The reason is the same one the previous section recorded: there is still no negative
class, so the model has never seen a photo that should come back empty and it saturates near 1.0 on
crops that hold a year.

This is a historical state, not the current one: the refusal class that fixes it was trained and
shipped afterwards - see "A verdict that can say no".

Tried and rejected before paying for a retrain: on the 145 photos the sweep misses, the detector
covers the year on 51, but the sweep-trained ranker scored those 51 crops above 0.1 only 3 times and
was right on none. The crops were out of its distribution, not merely less preferred - which is why
the fix had to be one ranker trained on both candidate types rather than a fallback rule.

### Ports

Candidates from either source reduce to four corners, so there is one crop routine and the demo can
draw either kind without knowing where it came from. `CoinVisionsSteps` reproduces the reference crop
to 0.0 pixel difference, checked against the Python pipeline on a detector quad; mirroring the corner
order instead costs a mean difference of 27.7, so the orientation is pinned by that check.

The C# demo differs in one respect that cannot be closed: this SkiaSharp build has no cubic filter,
so the detector's canvas is resampled with Linear where Python uses LANCZOS. On the reference photo
the quads land in the same place - centre 1413.5, 641.9 and angle -38.6 against 1413.6, 638.4 and
-38.2 - with the predicted size about 7% apart.

The same trap sat on the Python side, and it cost 1.7 pp before anyone looked. The two caches were
built separately, so the ranker learned each source under its own filter - arc windows through
`crop_upright` (bicubic), detector quads through `quad_crop` (bilinear) - while the serving pipeline
cropped everything bicubically. Measured end to end on the first 1200 photos that read 0.910, not
0.928: a train/serve mismatch the size of the fold spread, which is exactly why it hid.

The fix is `CROP_FILTER` in `coinvision.pipeline`, a per-source filter applied by `crop_candidate`,
and it is verified rather than assumed - the shipped crops are pixel-identical to the ones the caches
hold, `max |diff| = 0.0` for both sources. The full re-run through the served path then measures
0.927 over all 1747 photos and 0.921 on the detector's held-out fold, ceiling 0.995 and 0.992, at
18 minutes for the sweep, the detector and the ranker together.


## What did not work, and why

- **Class weights** cost 5.9 pp. With 21-26 images in the rare class the weights redistribute
  gradient mass away from well-represented classes without adding information; every digit got worse.
- **Higher resolution (896x448)** lost 5.4 pp on fold0 at the same 30-epoch budget. Train accuracy
  only reached 0.97 by epoch 28, so the run was underfed, not defeated - but a fair test needs
  60-90 epochs at 174 s each, i.e. ~7-14 h per cross-validation.
- **Crops of the native photo** lost 23 pp. Sampling a date crop, a slab-label crop and a random
  crop as separate samples means only ~12% of the supervision can actually read the year, and
  averaging the three views at evaluation dilutes the good view with two useless ones.
- **Stacked views** lost 10.7 pp with train accuracy 0.984: the extra detail buys memorisation on
  1400 training images, not date reading.
- **Test-time views** cost 0.3-2.0 pp. Without a flip (which would mirror the date) the three views
  are too correlated to help.
- **Bagging fold models** is invalid, not just weak: each fold model trained on the other folds'
  validation images, so it scores ~1.000 on them. Honest bagging needs several seeds per fold.

## Auditing the errors

The 260 misclassified images were ranked by confidence: the worst ones sit at p_true ~ 0.000, and
spot-checking five of them (two slabs, three raw coins) showed the filename year is correct in every
case. The model is confidently wrong because at 448x224 for the whole photo the year is 15-20 px
high; the same crop of the original, resized to the same 448x224, reads "1830" and
"1837 G.BRITAIN 1SOV" without effort. The information exists, this input throws it away, and the
attempts above show the network cannot recover it from 1400 images.

## Locating does not feed reading

The four-digit classifier in `api/CoinVision.Api` (five folds, 448x224 input) is a whole-frame model,
and it does not survive being fed a crop. Feeding the same annotated photos through it, resized to its
input, gives:

| input | right | mean confidence |
|---|---|---|
| whole frame | 30/30 | 0.67 |
| the coin's bounding box | 17/30 | 0.29 |
| winner x2 | 7/30 | 0.24 |
| winner x4 | 17/30 | 0.32 |
| winner x8 | 27/30 | 0.52 |
| the year itself, 160x80 | 6/40 | 0.24 |

The tight crop - the thing the localiser exists to produce - is the worst input of all, and accuracy
falls monotonically as the input zooms in. That is the signature of a model reading layout rather
than legibility: change the framing and it loses the plot, however much bigger the digits become.
Feeding it 448x224 instead of 160x80 changes nothing (6/40 either way), so the failure is framing,
not resolution.

The caveat is that these are the photos that classifier was trained on, so 30/30 overstates it; its
out-of-fold figure was about 0.93. The comparison between inputs is the finding, not the absolute.

Two consequences. Today the honest product path is whole frame to the reader, with the localiser
supplying the verdict and the crop a human can check - the localiser is not on the critical path for
the digits. To make locate-then-read real, the reader has to be trained on the crops the localiser
actually produces, which is a different experiment from making the localiser better.

## A reader trained on crops does read crops

So train one. The first question was where the crop should come from, and the answer is not the
winner's centre: over 12 ring wins the year's centre sat 0.35 of the window's half-width away (max
0.50) and a box shrunk about that centre held the year **0 times out of 12** - it cuts empty metal.
Over 43 detector wins the offset was at most 0.11 and the shrunk box held the year 43 of 43. The
detector is the only part of the pipeline that says where the year is, so crops come from its quad
and `reading_box`/`reading_crop` now return `None` for a ring win with no detector proposal nearby
instead of pretending to know.

1643 annotated photos yielded a detector quad holding the year; each gave four 448x224 crops - the
serving crop, two jitters (rotation +-5 degrees, scale 0.92-1.08, shift +-3%), and the annotated box
itself. Variants live in separate directories under identical filenames so `listing_id` groups every
variant and every shot of one listing into a single fold; train/val intersection by photo is 0 in all
five folds. Recipe is the project's own (`configs/default.toml`), cut to 20 epochs: validation reaches
0.976-0.983 by epoch 7 and an epoch costs 84 s, so the 60 of the whole-frame recipe buys nothing.

| fold | 0 | 1 | 2 | 3 | 4 | out-of-fold |
|---|---|---|---|---|---|---|
| whole year | 0.988 | 0.989 | 0.982 | 0.992 | 0.988 | **0.988** (6493/6572 crops) |

On the serving path - the highest-scoring detector quad, no oracle, whole-frame reader only if the
detector proposes nothing - it is **0.987** (1621/1643). All 1643 had a detector proposal, so the
fallback never fired; where the winning quad really did contain the year (1630 photos) it read 0.987,
and of the 13 where it did not, 12 were still read correctly.

The comparison that matters is on the same photos, because the two populations are easy to mix up:

| reader | photos | right |
|---|---|---|
| whole frame | 1643 | 1494 = 0.909 |
| detector quad crop | 1643 | 1621 = 0.987 |

**+7.8 pp**, 127 more photos read correctly. Over the whole 1756-photo set the frame reader is 0.876,
but that number hides the split: engraved 0.906, slab 0.368. Slabs stay out of scope - the crop
reader is not trained on them at all.

Two traps this section exists to prevent. First, the frame models in `onnx/` were trained on
`data/manifests/folds5` and the crop reader on `data/manifests_reading/folds5`; scoring a photo with
"its" fold taken from the other partition feeds the model a photo it trained on, and that mistake
alone reported 0.984 where the truth was 0.909. Second, 15 photos have no detector quad and 7 carry a
year but no corners, so the crop path covers 1643 of 1665 annotated photos; those go to the frame
reader, giving roughly 0.985 over the annotated population.

The reader exports to `onnx/reading_reader_{0..4}.onnx` with `onnx/reading_reader.json` via
`scripts/export_reader.py` (there was no export command in the tree - the shipped classifier's ONNX
files were built outside it). Parity against the checkpoints is 1.2e-06, and torch and ONNX agree on
the same 200 crops digit for digit. The metadata keeps the classifier's convention: RGB in [0, 1],
bilinear antialias resize to 448x224, ImageNet mean/std applied by the caller.

What this does not solve on its own: the refusal. The reader is trained on photos that all have a
year, so it will still read digits off a frame that has none - the ranker's verdict keeps that from
happening, and the refusal class that makes the verdict trustworthy is the next section.

## A verdict that can say no

The ranker had no class for "there is a coin but no date", so its top score saturated near 1.0 on any
crop of metal and the cut was decorative. The baseline was measured before anything was trained, on
2000 frames built out of the annotated photos (`data/nodate/baseline.csv`, written by
`scripts/nodate_set.py baseline`): the untouched pipeline answers "date yes" on **1500 of 1500**
dateless frames at median p 0.999, while the 500 control frames - the same crop around the coin that
does carry the date - stay at 100%. Refusal 0.000. The shipped 0.90 was not too low; there was
nothing for it to reject.

The corpus that fixes it is derived, not photographed (`scripts/nodate_set.py build`):

| source | frames | what it is |
|---|---|---|
| `second_face` | 1518 | the other coin in a two-coin photo: a real coin, in a real photo, with no year in frame |
| `control` | 1518 | the same crop around the **dated** coin - 100% must stay "yes" |
| `degraded` | 1494 | the whole photo shrunk until the glyphs are ~8 px, and a ~14 px blurred variant |
| `hard` | 2548 | crops the shipped ranker scores high with containment 0 - mined, not hand-picked |

Three rules decide whether a refusal number means anything, and all three are in the code:

- A synthetic negative is labelled by **what the shipped reader says**, not by how it was made: frames
  shrunk until the glyphs are ~8 px were still read correctly on 40.6% of them, so those are hard
  positives. `degraded` is labelled by construction (glyph height) and records the reader's answer as
  a diagnostic.
- Never derive "no date" by erasing or painting over the year. That produces smooth metal, which is
  not the class that occurs - the real one is small, blurred or glared.
- Cut the control frames. Without them the model learns "compact square frame = no date" and the cut
  fires on real product photos.

Training is the same recipe with the frames in the same cache, 5 folds, 20 epochs; a frame keeps its
source photo's fold (the stored `group`, not `listing_id(filename)`), or the same coin sits in train
and val and the number is fiction.

| | before | after |
|---|---|---|
| dateless frames answered "yes" | 1500/1500 = 1.000 | 0.017 |
| refusal (dateless frames answered "no") | 0.000 | **0.983 +- 0.004** |
| recall@1@0.9, dated photos | 0.971 +- 0.017 | **0.980 +- 0.004** |
| recall@5@0.9, dated photos | 0.998 | 0.998 |

Pooled over five folds; per-fold figures in `data/annotations/window_scorer_refusal_e20.json`.

The cut has to be one number, and that is the part that needed care. `--refusal-percentile` fits a cut
per fold off the training negatives, and it is not portable: across the folds it landed 0.69 ... 0.96
in probability, and a deployed model has one threshold. The served cut is therefore a single
probability, **0.90**, picked off a curve measured with `train --cuts 0.5,1,2,3,4,5`, where recall
means "right year AND the photo was accepted":

| cut p | recall | refusal |
|---|---|---|
| 0.62 | 0.963 | 0.862 |
| 0.73 | 0.957 | 0.890 |
| 0.88 | 0.944 | 0.940 |
| 0.95 | 0.927 | 0.968 |
| 0.98 | 0.893 | 0.984 |

(10 epochs; 20 epochs buys +0.8 pp recall for -0.5 pp refusal, which is why the shipped model carries
0.90 and 20 epochs in its metadata.) The cut lives in the model metadata, not in code - three copies
of `window_scorer.json` plus the default in `pipeline.py` - so changing it means replacing the JSON
and restarting, no verdict code changes.

What the verdict gates: once the ranker refuses a frame, the reader is not run at all. The reader only
ever saw frames that carry a year and names four digits wherever it is pointed (a close-up obverse,
score 0.124, still "read" 1836 at 0.21), and the read costs ~300-360 ms of a 0.7-1.1 s pass. On a
refusal the response returns `year: null`, `yearDigits: null`, `readerCropPng: null`, and the page
shows the score against the cut instead of a large number under the words "no date".

## The crops the reader is trained on

The script that built the reader's crops was never committed: `git log --all -S"reading_crops"` is
empty and the procedure existed only as the paragraph in the section above. `scripts/reading_crops.py`
now does it, and it is checked against the shipped set rather than trusted - `check` compares names,
then pixels, then jitter strength.

Per annotated photo it writes four 448x224 crops under one identical filename:

| variant | what |
|---|---|
| v0 | the highest-ranked detector quad that holds >= 90% of the annotated year - the serving crop |
| v1, v2 | that quad jittered: rotation +-5 degrees, scale 0.92-1.08, shift +-3% of its width, seeded per photo |
| v3 | the annotated box itself, cut with the same aspect fitting |

Details that are easy to get wrong and expensive to get wrong:

- Every crop is `<stem>.jpg` whatever the source was - `.webp` in 1261 of 1643. The manifest is built
  from these paths and `listing_id` groups by stem, so the four variants of a photo and every shot of
  a listing land in one fold; train/val intersection by photo is 0 in all five folds.
- The box is chosen by containment, not by rank: over the 1643 photos the usable quad was the detector's
  second peak on 37 and the third on 11. Ranking is not containment.
- 1657 annotated photos carry corners (every row that is not a slab and not empty); 14 of them yield
  no detector quad holding the year, which leaves the 1643 in the set. A further 99 photos carry a
  year with no usable corners - that is where the 114 slab rows live - and they stay out of the crop
  reader's scope entirely: it was never trained on a year printed on a label.
- A jitter that would push the year out of the crop is redrawn with half its magnitude instead of being
  written: a crop holding three and a half digits teaches the reader to guess.

Against the shipped set, on a 40-photo sample (`check`, exit 0): the four variants have the same 1643
names each, no missing and no extra. v0 mean |difference| 1.1 grey levels, worst pixel 19; v3 0.8 and
13 - i.e. the same geometry, the residual being JPEG re-encoding. Jitter strength, measured as mean
|difference| to v0 of its own set, is 40 and 42 levels for the regenerated v1/v2 against 34 and 38 for
the shipped ones: the same regime, slightly stronger.

Both sets are named by the `image` column of `all.csv`, so the split and the training run are the same
two commands either way. As a smoke test of the chain, two epochs on the regenerated set give 0.964
last-digit accuracy on fold0's validation rows (macro F1 0.948, majority baseline 0.333); the shipped
0.988 is these same crops at 20 epochs.

## Throughput notes


| step | before | after |
|---|---|---|
| epoch, 448x224 | 45-48 s | 21 s (pixel cache) |
| GPU utilisation | 40% | 88% |
| epoch with augmentation | 66 s | 26-29 s (loader workers) |
| epoch, native cache for crops | - | 4.7 GiB RAM |
| epoch, 896x448 | - | 174 s |
| deterministic mode | 20.9 s | 24.7-25.3 s (+18%) |

## Reproducing

```bash
uv sync --extra dev
uv run coinvision split data/manifests/all.csv --folds 5 --out-dir data/manifests/folds5
for i in 0 1 2 3 4; do
  uv run coinvision train --train-manifest data/manifests/folds5/fold${i}_train.csv \
    --val-manifest data/manifests/folds5/fold${i}_val.csv \
    --out-dir runs/cv5_combo/fold${i} --deterministic
done
uv run coinvision ensemble --manifest data/manifests/folds5/fold0_val.csv \
  --checkpoint runs/cv5_combo/fold0/best.pt --checkpoint runs/cv5_combo_seed1/fold0/best.pt
```

The date-localisation stage has its own chain, in dependency order:

```bash
# 0. manifest and folds: image,year read from the filenames, whole listings never split
uv run coinvision manifest data/source data/manifests/all.csv
uv run coinvision split data/manifests/all.csv --folds 5 --out-dir data/manifests/folds5

# 1. detector: cache the letterboxed canvases, train, export
uv run python scripts/date_detector.py cache
uv run python scripts/date_detector.py train --folds 5 --epochs 25
uv run python scripts/date_detector.py export          # -> onnx/date_detector.onnx + .json

# 2. the dateless corpus: frames, the baseline measurement, the reader's answers, mined windows
uv run python scripts/nodate_set.py build    --out data/nodate
uv run python scripts/nodate_set.py baseline --out data/nodate
uv run python scripts/nodate_set.py read     --out data/nodate
uv run python scripts/nodate_set.py hard     --out data/nodate
uv run python scripts/nodate_set.py labels   --out data/nodate

# 3. ranker, the shipped configuration: one model over arc windows and detector quads,
#    with the refusal class trained in
uv run python scripts/window_scorer.py cache --out data/annotations/windows_cache.npz
uv run python scripts/mix_detector_crops.py                          # arc cache + detector crops
uv run python scripts/window_scorer.py cache --negatives data/nodate/labels.csv \
    --out data/annotations/windows_cache_mixed_refusal.npz
uv run python scripts/window_scorer.py train \
    --cache data/annotations/windows_cache_mixed_refusal.npz --folds 5 --epochs 20 \
    --cuts 0.5,1,2,3,4,5 --save-model data/annotations/window_scorer_refusal.pt \
    --out data/annotations/window_scorer_refusal_e20.json
uv run python scripts/window_scorer.py export \
    --model data/annotations/window_scorer_refusal.pt --threshold 0.9

# 4. reader: crops from the detector quads, five folds, export
uv run python scripts/reading_crops.py build --out data/reading_crops
uv run coinvision split data/reading_crops/all.csv --folds 5 --out-dir data/manifests_reading/folds5
for i in 0 1 2 3 4; do
  uv run coinvision --config configs/reading_crops.toml train \
    --train-manifest data/manifests_reading/folds5/fold${i}_train.csv \
    --val-manifest data/manifests_reading/folds5/fold${i}_val.csv \
    --out-dir runs/reading/fold${i}
done
uv run python scripts/export_reader.py \
    --checkpoint runs/reading/fold0/best.pt runs/reading/fold1/best.pt \
    --onnx-prefix onnx/reading_reader --meta onnx/reading_reader.json
```

`data/reading_crops` is not in git either (6572 crops, 198 MB); `scripts/reading_crops.py check
--out <a fresh build>` proves a regenerated set is the same one: the same 1643 names per variant,
v0 and v3 within JPEG noise, the jitters in the same strength band.


## Open levers

1. **Data.** 1833 (recall 0.753) and 1835 (0.679) hold most of the remaining error mass, and 1830 has
   26 images total. Nothing in the pipeline compensates for that.
2. **A date detector.** Done: the heatmap detector covers 0.965 of photos and the union with the
   sweep 0.995, which moved end-to-end recall@1 from 0.872 to 0.927. What it did not fix is the
   refusal - see 4.
3. **Seed averaging in reporting.** Two seeds differ by up to 2 pp on one fold, so a single run is not
   a measurement: report the mean of two seeds (~0.880 for the current recipe).
4. **A negative class.** Done - see "A verdict that can say no": refusal 0.000 -> 0.983 +- 0.004 at
   recall 0.980 +- 0.004, served at one cut of p 0.90 from the model metadata. What is still open is
   the corpus itself: every negative in it is derived from a photo that has a year, and a hundred real
   dateless photographs of the same coins would test the class where it actually has to hold. Erasing
   or painting over a year does not count - that is smooth metal, not the small/blurred/glared class
   that occurs.
5. **Slabs.** 114 annotated photos carry the year on the label, outside the coin the detector looks
   at. They are 6.5% of the set, the crop reader has no training crops for them at all, and the
   whole-frame reader reads them at 0.368. A label proposal would be a separate stage, not a tweak.
