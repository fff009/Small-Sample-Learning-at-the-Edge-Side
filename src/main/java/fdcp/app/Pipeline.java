package fdcp.app;

import fdcp.calibrate.Calibrator;
import fdcp.common.EpisodeResult;
import fdcp.common.EpisodeRunner;
import fdcp.common.RunConfig;
import fdcp.data.Dataset;
import fdcp.data.Episode;
import fdcp.model.Embedder;
import fdcp.proto.EpisodeEngine;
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
        throw new UnsupportedOperationException("TODO: data -> embedding -> calibration -> prototype -> result");
    }

    public void train() {
        throw new UnsupportedOperationException("TODO: training pipeline");
    }
}
