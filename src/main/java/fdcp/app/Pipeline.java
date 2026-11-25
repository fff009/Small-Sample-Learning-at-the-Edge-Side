package fdcp.app;

import ai.djl.ndarray.NDArray;
import fdcp.calibrate.CalibrationStats;
import fdcp.calibrate.Calibrator;
import fdcp.calibrate.IdentityCalibrator;
import fdcp.common.EpisodeResult;
import fdcp.common.EpisodeRunner;
import fdcp.common.RunConfig;
import fdcp.data.Batch;
import fdcp.data.Dataset;
import fdcp.data.Episode;
import fdcp.model.Embedder;
import fdcp.proto.EpisodeEngine;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** 数据 → 特征 → 校准 → 原型引擎的真实 Episode 流程。 */
public final class Pipeline implements EpisodeRunner {
    private final Dataset dataset;
    private final Embedder embedder;
    private final Calibrator calibrator;
    private final EpisodeEngine episodeEngine;
    private final CalibrationStats calibrationStats = new CalibrationStats();

    private double shiftBeforeSum;
    private double shiftAfterSum;
    private long shiftCount;

    public Pipeline(Dataset dataset, Embedder embedder,
                    Calibrator calibrator, EpisodeEngine episodeEngine) {
        this.dataset = Objects.requireNonNull(dataset, "dataset");
        this.embedder = Objects.requireNonNull(embedder, "embedder");
        this.calibrator = Objects.requireNonNull(calibrator, "calibrator");
        this.episodeEngine = Objects.requireNonNull(episodeEngine, "episodeEngine");
    }

    @Override
    public List<EpisodeResult> run(Episode episode, RunConfig config) {
        Objects.requireNonNull(episode, "episode");
        Objects.requireNonNull(config, "config");
        int[] supportLabels = episode.supportLabels(config.kShot());
        int[] queryLabels = episode.queryLabels(config.qQuery());

        Batch support = dataset.load(episode.supportIdx());
        Batch query = null;
        NDArray zs = null;
        NDArray zq = null;
        NDArray calibratedSupport = null;
        NDArray calibratedQuery = null;
        try {
            query = dataset.load(episode.queryIdx());
            zs = embedder.embed(support.images, false);
            zq = embedder.embed(query.images, false);

            double shiftBefore = calibrationStats.distributionShift(zs, zq);
            Calibrator active = config.calibrationEnabled() ? calibrator : new IdentityCalibrator();
            NDArray[] calibrated = active.calibrate(zs, zq);
            if (calibrated == null || calibrated.length != 2) {
                throw new IllegalStateException("Calibrator must return [support, query]");
            }
            calibratedSupport = calibrated[0];
            calibratedQuery = calibrated[1];
            double shiftAfter = calibrationStats.distributionShift(calibratedSupport, calibratedQuery);
            shiftBeforeSum += shiftBefore;
            shiftAfterSum += shiftAfter;
            shiftCount++;

            List<EpisodeResult> results = new ArrayList<>(queryLabels.length);
            long featureDim = calibratedQuery.getShape().get(1);
            for (int queryIndex = 0; queryIndex < queryLabels.length; queryIndex++) {
                long started = System.nanoTime();
                // EpisodeEngine 当前按契约返回单个结果，因此 Pipeline 逐 query 调用。
                try (NDArray queryRow = calibratedQuery.get(queryIndex);
                     NDArray singleQuery = queryRow.reshape(1, featureDim)) {
                    EpisodeResult result = episodeEngine.predict(
                            calibratedSupport,
                            supportLabels,
                            singleQuery,
                            new int[]{queryLabels[queryIndex]},
                            config);
                    if (result == null) {
                        throw new IllegalStateException("EpisodeEngine returned null at query " + queryIndex);
                    }
                    double latencyMs = (System.nanoTime() - started) / 1_000_000.0;
                    results.add(new EpisodeResult(
                            result.predictedClass(),
                            result.trueClass(),
                            result.probabilities(),
                            result.distances(),
                            latencyMs,
                            result.transductive()));
                }
            }
            return results;
        } finally {
            // IdentityCalibrator 返回原数组；MeanVarCalibrator 返回新数组。按引用去重关闭。
            if (calibratedSupport != null && calibratedSupport != zs) {
                calibratedSupport.close();
            }
            if (calibratedQuery != null && calibratedQuery != zq) {
                calibratedQuery.close();
            }
            if (zs != null) {
                zs.close();
            }
            if (zq != null) {
                zq.close();
            }
            if (query != null) {
                query.images.close();
            }
            support.images.close();
        }
    }

    public void resetShiftStats() {
        shiftBeforeSum = 0.0;
        shiftAfterSum = 0.0;
        shiftCount = 0;
    }

    public double meanShiftBefore() {
        return shiftCount == 0 ? 0.0 : shiftBeforeSum / shiftCount;
    }

    public double meanShiftAfter() {
        return shiftCount == 0 ? 0.0 : shiftAfterSum / shiftCount;
    }

    public long shiftSampleCount() {
        return shiftCount;
    }
}
