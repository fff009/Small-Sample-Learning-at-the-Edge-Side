package fdcp.app;

import fdcp.common.EpisodeResult;
import fdcp.common.EpisodeRunner;
import fdcp.common.RunConfig;
import fdcp.data.Episode;
import java.util.ArrayList;
import java.util.List;

/** 仅用于成员 1 独立开发评测，不得用于真实实验结果。 */
public final class MockPipeline implements EpisodeRunner {
    @Override
    public List<EpisodeResult> run(Episode episode, RunConfig config) {
        List<EpisodeResult> results = new ArrayList<>();
        for (int ignored : episode.queryIdx()) {
            double[] probabilities = new double[config.nWay()];
            double[] distances = new double[config.nWay()];
            probabilities[0] = 1.0;
            results.add(new EpisodeResult(0, 0, probabilities, distances, 0.0, false));
        }
        return results;
    }
}
