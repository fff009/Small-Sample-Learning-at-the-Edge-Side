package fdcp.app;

import ai.djl.ndarray.NDArray;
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

/** 唯一的后端流程组装点，由成员 3 在集成阶段完成。 */
public final class Pipeline implements EpisodeRunner {
    private final Dataset dataset;
    private final Embedder embedder;
    private final Calibrator calibrator;
    private final EpisodeEngine episodeEngine;

    public Pipeline(Dataset dataset, Embedder embedder,
                    Calibrator calibrator, EpisodeEngine episodeEngine) {
        this.dataset = Objects.requireNonNull(dataset, "dataset");
        this.embedder = Objects.requireNonNull(embedder, "embedder");
        this.calibrator = Objects.requireNonNull(calibrator, "calibrator");
        this.episodeEngine = Objects.requireNonNull(episodeEngine, "episodeEngine");
    }

    @Override
    public List<EpisodeResult> run(Episode episode, RunConfig config) {
        Batch support = dataset.load(episode.supportIdx());
        Batch query = dataset.load(episode.queryIdx());

        NDArray zs = embedder.embed(support.images, false);
        NDArray zq = embedder.embed(query.images, false);

        // 校准开关关闭时走 IdentityCalibrator，不做分布对齐
        boolean useCalibration = config.calibrationEnabled();
        Calibrator active = useCalibration ? calibrator : new IdentityCalibrator();
        NDArray[] calibrated = active.calibrate(zs, zq);

        EpisodeResult result = episodeEngine.predict(
                calibrated[0], support.labels, calibrated[1], query.labels, config);

        if (useCalibration) {
            // MeanVar 产出新数组，原 zs/zq 与校准结果分别关闭
            calibrated[0].close();
            calibrated[1].close();
            zs.close();
            zq.close();
        } else {
            // Identity 直接返回原数组，只关闭一次
            zs.close();
            zq.close();
        }
        support.images.close();
        query.images.close();

        List<EpisodeResult> results = new ArrayList<>();
        results.add(result);
        return results;
    }

    public void train() {
        throw new UnsupportedOperationException("TODO: training pipeline");
    }
}
