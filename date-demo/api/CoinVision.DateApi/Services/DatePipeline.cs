using System.Diagnostics;
using CoinVision.DateApi.Models;
using SkiaSharp;

namespace CoinVision.DateApi.Services;

/// <summary>
///     The whole demo in six stages: decode, find coins, sweep the rim, score every window, read the year
///     off the winning box, answer. The answer is "is there a readable date", the crop the model picked,
///     and - new - the four digits read from the detector's quad.
/// </summary>
public sealed class DatePipeline(
    Localizer localizer,
    WindowScorer scorer,
    DateDetector detector,
    YearReader reader,
    PreviewBuilder previewBuilder,
    ILogger<DatePipeline> logger) {
    /// <summary>Read from the model's metadata: the cut belongs to the score scale that produced it.</summary>
    public double Threshold => scorer.Meta.Threshold;

    public DetectResponse Run(byte[] content, string fileName, int? forcedWindow = null) {
        var total = Stopwatch.StartNew();
        using var decoded = SKBitmap.Decode(content);
        var decodeMs = total.Elapsed.TotalMilliseconds;
        if (decoded is null || decoded.Width <= 0 || decoded.Height <= 0)
            return new DetectResponse(false, "The image could not be decoded", fileName, content.Length,
                null, null, false, 0, Threshold, null, null,
                scorer.Width, scorer.Height, Array.Empty<CoinDto>(), 0,
                Array.Empty<WindowDto>(), null);

        using var bitmap = EnsureRgba(decoded);
        var width = bitmap.Width;
        var height = bitmap.Height;

        var watch = Stopwatch.StartNew();
        var gray = ToGray(bitmap);
        var circles = localizer.DetectCoins(gray, width, height, 2);
        var detectMs = watch.Elapsed.TotalMilliseconds;

        watch.Restart();
        var windows = new List<Window>();
        foreach (var circle in circles)
            windows.AddRange(localizer.RingWindows(circle, scorer.Meta.ArcDegrees,
                scorer.Meta.StepDegrees, scorer.Meta.Bands));

        // The ring sweep is blind, so it misses the year on about one photo in twelve - mostly on
        // photos where the detected circle is not the coin. The detector proposes the block
        // outright, and both kinds of candidate then compete in one ranking.
        var ringWindows = windows.Count;
        windows.AddRange(detector.Detect(bitmap));
        var detectorWindows = windows.Count - ringWindows;

        var sweepMs = watch.Elapsed.TotalMilliseconds;

        watch.Restart();
        var crops = new List<SKBitmap>(windows.Count);
        try {
            foreach (var window in windows)
                crops.Add(Localizer.CropWindow(bitmap, window, scorer.Width, scorer.Height));

            var cropMs = watch.Elapsed.TotalMilliseconds;

            watch.Restart();
            var scores = scorer.Score(crops);
            var scoreMs = watch.Elapsed.TotalMilliseconds;

            var best = -1;
            var bestScore = 0f;
            for (var index = 0; index < scores.Length; index++)
                if (scores[index] > bestScore) {
                    bestScore = scores[index];
                    best = index;
                }

            if (forcedWindow is >= 0 && forcedWindow < windows.Count) {
                best = forcedWindow.Value;
                // Score this one alone: a disagreement between the batch and the single-crop path
                // is the fastest way to tell a tensor bug from a crop bug.
                bestScore = scorer.Score(new[] { crops[best] })[0];
            }

            var topIndices = Enumerable.Range(0, windows.Count)
                .OrderByDescending(index => scores[index])
                .Take(5)
                .ToList();
            var top = topIndices
                .Select(index => new WindowDto(
                    index,
                    windows[index].CenterX,
                    windows[index].CenterY,
                    windows[index].AngleDeg,
                    windows[index].ArcSpan,
                    windows[index].RadialSpan,
                    windows[index].X0,
                    windows[index].Y0,
                    windows[index].X1,
                    windows[index].Y1,
                    scores[index],
                    windows[index].Source))
                .ToList();

            var cropPng = best >= 0 ? ToBase64(crops[best]) : null;
            var previewPng = ToBase64(previewBuilder.BuildPreview(bitmap, circles, windows, scores, best, topIndices));
            var hasDate = bestScore >= Threshold;

            // The reader needs a tight box, and only the detector proposes one: inside a winning ring
            // window the year sits 0.35 of the half-width off centre, so a box shrunk about that
            // centre cuts empty metal (0 of 12 ring wins held the year, 43 of 43 detector wins did).
            // Reading the winner when it is a ring window is therefore not an option - the best
            // detector proposal is, and with none at all there is nothing to read.
            var readerIndex = best >= 0 && windows[best].Source == "detector" ? best : -1;
            if (readerIndex < 0)
                for (var index = 0; index < windows.Count; index++) {
                    if (windows[index].Source != "detector") continue;

                    if (readerIndex < 0 || scores[index] > scores[readerIndex]) readerIndex = index;
                }

            string? year = null;
            double yearConfidence = 0;
            string? readerCropPng = null;
            IReadOnlyList<double>? yearDigits = null;
            var readMs = 0.0;
            // No date found means there is nothing to read: the reader is trained on frames that do
            // carry a year and names digits wherever it is pointed, so on a refused frame it can only
            // invent one. The crop is kept for the picture, the reading is not attempted.
            var readerUsed = hasDate && readerIndex >= 0;
            if (readerUsed) {
                watch.Restart();
                using var readCrop = Localizer.CropWindow(
                    bitmap, FitAspect(windows[readerIndex], reader.Width / (double)reader.Height),
                    reader.Width, reader.Height);
                var reading = reader.Read(readCrop);
                readMs = watch.Elapsed.TotalMilliseconds;
                year = reading.Year;
                yearConfidence = Math.Round(reading.Confidence, 4);
                yearDigits = reading.Digits.Select(value => Math.Round(value, 4)).ToList();
                readerCropPng = ToBase64(readCrop);
            }

            logger.LogInformation(
                "{File} {Width}x{Height}: {Coins} coin(s), {Windows} window(s) " +
                "({Ring} ring + {Detected} detector), best {Score:F3} from {Source} -> {HasDate}, " +
                "year {Year} at {Confidence:F3}",
                fileName, width, height, circles.Count, windows.Count, ringWindows,
                detectorWindows, bestScore, best >= 0 ? windows[best].Source : "-", hasDate,
                year ?? "-", yearConfidence);

            total.Stop();
            return new DetectResponse(
                true, null, fileName, content.Length, width, height,
                hasDate, Math.Round(bestScore, 6), Threshold,
                cropPng, previewPng, scorer.Width, scorer.Height,
                circles.Select(circle => new CoinDto(Math.Round(circle.Cx, 1), Math.Round(circle.Cy, 1),
                    Math.Round(circle.Radius, 1))).ToList(),
                windows.Count, top,
                new TimingDto(Math.Round(decodeMs, 2), Math.Round(detectMs, 2), Math.Round(sweepMs, 2),
                    Math.Round(cropMs, 2), Math.Round(scoreMs, 2),
                    Math.Round(readMs, 2),
                    Math.Round(total.Elapsed.TotalMilliseconds, 2)),
                year, yearConfidence, readerCropPng, yearDigits, readerUsed);
        }
        finally {
            foreach (var crop in crops) crop.Dispose();
        }
    }

    /// <summary>
    ///     Grow the rectangle's shorter side to the reader's aspect. The reader only ever saw 2:1 crops,
    ///     so stretching a 1.4:1 detector quad into that shape would feed it digits with the wrong width.
    /// </summary>
    private static Window FitAspect(Window window, double aspect) {
        var arc = window.ArcSpan;
        var radial = window.RadialSpan;
        if (arc / radial < aspect)
            arc = radial * aspect;
        else
            radial = arc / aspect;

        return window with { ArcSpan = arc, RadialSpan = radial };
    }

    private static float[] ToGray(SKBitmap bitmap) {
        var width = bitmap.Width;
        var height = bitmap.Height;
        var stride = bitmap.RowBytes;
        var pixels = bitmap.GetPixelSpan();
        var gray = new float[width * height];
        for (var y = 0; y < height; y++) {
            for (var x = 0; x < width; x++) {
                var offset = y * stride + x * 4;
                var luma = (pixels[offset] * 299 + pixels[offset + 1] * 587 + pixels[offset + 2] * 114) / 1000;
                gray[y * width + x] = luma / 255f;
            }
        }

        return gray;
    }

    private static SKBitmap EnsureRgba(SKBitmap source) {
        if (source.ColorType == SKColorType.Rgba8888 && source.AlphaType == SKAlphaType.Unpremul) return source.Copy();

        var copy = new SKBitmap(new SKImageInfo(source.Width, source.Height, SKColorType.Rgba8888,
            SKAlphaType.Unpremul));
        using var canvas = new SKCanvas(copy);
        canvas.Clear(SKColors.Black);
        canvas.DrawBitmap(source, 0, 0, new SKSamplingOptions(SKFilterMode.Nearest));
        return copy;
    }

    private static string ToBase64(SKBitmap bitmap) {
        using var image = SKImage.FromBitmap(bitmap);
        using var data = image.Encode(SKEncodedImageFormat.Png, 100);
        return Convert.ToBase64String(data.ToArray());
    }
}