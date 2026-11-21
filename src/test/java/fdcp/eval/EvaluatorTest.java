package fdcp.eval;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import fdcp.app.MockPipeline;
import fdcp.common.EpisodeResult;
import fdcp.common.EpisodeRunner;
import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import fdcp.data.Episode;
import fdcp.data.EpisodeSampler;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;

class EvaluatorTest {

    private static List<Episode> fourEpisodes() {
        int[] support = {0, 1, 2, 3, 4};
        int[] query = {5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
        return List.of(
                new Episode(support, query),
                new Episode(support, query),
                new Episode(support, query),
                new Episode(support, query));
    }

    @Test
    void aggregatesPerEpisodeAccuracyAndConfidenceInterval() {
        int[] call = {0};
        EpisodeRunner runner = (episode, config) -> {
            int episodeIndex = call[0]++;
            int[] trueLabels = episode.queryLabels(config.qQuery());
            List<EpisodeResult> results = new ArrayList<>();
            for (int trueLabel : trueLabels) {
                int predicted = episodeIndex == 2
                        ? (trueLabel + 1) % config.nWay()
                        : trueLabel;
                results.add(new EpisodeResult(predicted, trueLabel,
                        new double[]{0.5, 0.5}, new double[]{1.0, 2.0}, 1.5, false));
            }
            return results;
        };

        RunConfig config = RunConfig.baseline(5, 1, 2, 4, 42L);
        Evaluator evaluator = new Evaluator("baseline");
        Evaluator.Evaluation evaluation = evaluator.evaluateDetailed(
                fourEpisodes(), runner, config, 1.2, 0.7);

        EvalResult summary = evaluation.summary();
        assertEquals("baseline", summary.method());
        assertEquals(1, summary.shot());
        assertEquals(42L, summary.seed());
        assertEquals(4, summary.episodes());
        assertEquals(0.75, summary.accuracyMean(), 1e-12);
        assertEquals(Metrics.ci95HalfWidth(new double[]{1.0, 1.0, 0.0, 1.0}),
                summary.accuracyCi95(), 1e-12);
        assertEquals(1.2, summary.shiftBefore(), 1e-12);
        assertEquals(0.7, summary.shiftAfter(), 1e-12);

        assertEquals(40, evaluation.queries().size());
        assertEquals(30, evaluation.queries().stream().filter(Evaluator.QueryRecord::correct).count());
        assertEquals(2, evaluation.queries().get(20).episodeIndex());
        assertFalse(evaluation.queries().get(20).correct());
        assertTrue(evaluation.queries().get(0).correct());
        assertTrue(evaluation.speciesQueries().isEmpty(), "no dataset labels means no species detail");
    }

    @Test
    void evaluatorWithoutRunnerMethodUsesUnspecified() {
        assertEquals("unspecified", new Evaluator().method());
        assertThrows(IllegalArgumentException.class, () -> new Evaluator(" "));
    }

    @Test
    void rejectsTransductiveMismatch() {
        EpisodeRunner inductive = (episode, config) -> List.of(
                new EpisodeResult(0, 0, new double[5], new double[5], 0.0, false));
        RunConfig adaptive = new RunConfig(5, 1, 1, 1, 1L,
                true, 0.7, 0.1, 0.9, 3, true);

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new Evaluator("adaptive").evaluate(List.of(new Episode(new int[]{0}, new int[]{1})),
                        inductive, adaptive));
        assertTrue(error.getMessage().contains("transductive"));
    }

    @Test
    void acceptsMarkedTransductiveResults() {
        EpisodeRunner transductive = (episode, config) -> List.of(
                new EpisodeResult(0, 0, new double[5], new double[5], 0.0, true));
        RunConfig adaptive = new RunConfig(5, 1, 1, 1, 1L,
                true, 0.7, 0.1, 0.9, 3, true);

        EvalResult result = new Evaluator("adaptive").evaluate(
                List.of(new Episode(new int[]{0}, new int[]{1})), transductive, adaptive);
        assertEquals(1.0, result.accuracyMean(), 1e-12);
    }

    @Test
    void rejectsResultCountMismatchAndEmptyInput() {
        EpisodeRunner shortRunner = (episode, config) -> List.of(
                new EpisodeResult(0, 0, new double[5], new double[5], 0.0, false));
        RunConfig config = RunConfig.baseline(5, 1, 2, 1, 1L);

        assertThrows(IllegalArgumentException.class,
                () -> new Evaluator("baseline").evaluate(
                        List.of(new Episode(new int[]{0, 1, 2, 3, 4}, new int[]{5, 6})),
                        shortRunner, config));
        assertThrows(IllegalArgumentException.class,
                () -> new Evaluator("baseline").evaluate(List.of(), shortRunner, config));
    }

    @Test
    void rejectsEpisodeLabelOutsideWayRange() {
        EpisodeRunner outOfRange = (episode, config) -> List.of(
                new EpisodeResult(3, 0, new double[5], new double[5], 0.0, false));
        RunConfig config = RunConfig.baseline(2, 1, 1, 1, 1L);
        Episode episode = new Episode(new int[]{0, 1}, new int[]{2});

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new Evaluator("baseline").evaluate(List.of(episode), outOfRange, config));
        assertTrue(error.getMessage().contains("predictedClass 3"));
        assertTrue(error.getMessage().contains("0..1"));
    }

    @Test
    void summarizesAccuracyAndConfusionBySpecies() {
        List<Evaluator.SpeciesRecord> queries = List.of(
                new Evaluator.SpeciesRecord(0, 0, 101, 101, true, false),
                new Evaluator.SpeciesRecord(0, 1, 102, 101, false, false),
                new Evaluator.SpeciesRecord(1, 0, 103, 103, true, false),
                new Evaluator.SpeciesRecord(1, 1, 103, 102, false, false));

        assertEquals(0.5, Evaluator.accuracyBySpecies(queries).get(101), 1e-12);
        assertEquals(0.0, Evaluator.accuracyBySpecies(queries).get(102), 1e-12);
        assertEquals(1.0, Evaluator.accuracyBySpecies(queries).get(103), 1e-12);
        assertEquals(1, Evaluator.confusionBySpecies(queries).get(101).get(102));
        assertEquals(1, Evaluator.confusionBySpecies(queries).get(102).get(103));
    }

    @Test
    void mapsEpisodeTempLabelsToGlobalSpeciesPerEpisode() {
        int[] datasetLabels = {100, 200, 100, 200};
        Episode first = new Episode(new int[]{0, 1}, new int[]{2, 3});
        Episode second = new Episode(new int[]{1, 0}, new int[]{3, 2});
        EpisodeRunner runner = (episode, config) -> {
            List<EpisodeResult> results = new ArrayList<>();
            for (int trueLabel : episode.queryLabels(config.qQuery())) {
                results.add(new EpisodeResult(trueLabel, trueLabel,
                        new double[2], new double[2], 0.0, false));
            }
            return results;
        };
        RunConfig config = RunConfig.baseline(2, 1, 1, 2, 5L);

        Evaluator.Evaluation evaluation = new Evaluator("baseline").evaluateDetailed(
                List.of(first, second), runner, config, datasetLabels);

        assertEquals(4, evaluation.speciesQueries().size());
        assertEquals(100, evaluation.speciesQueries().get(0).trueSpecies());
        assertEquals(200, evaluation.speciesQueries().get(1).trueSpecies());
        assertEquals(200, evaluation.speciesQueries().get(2).trueSpecies());
        assertEquals(100, evaluation.speciesQueries().get(3).trueSpecies());

        Map<Integer, Double> accuracy = Evaluator.accuracyBySpecies(evaluation.speciesQueries());
        assertEquals(1.0, accuracy.get(100), 1e-12);
        assertEquals(1.0, accuracy.get(200), 1e-12);
        assertEquals(2, Evaluator.confusionBySpecies(evaluation.speciesQueries()).get(100).get(100));
    }

    @Test
    void speciesStatisticsRequireDatasetLabels() {
        EpisodeRunner runner = (episode, config) -> List.of(
                new EpisodeResult(0, 0, new double[2], new double[2], 0.0, false));
        EvalResult result = new Evaluator("baseline").evaluate(
                List.of(new Episode(new int[]{0}, new int[]{1})),
                runner, RunConfig.baseline(1, 1, 1, 1, 1L));

        assertEquals(1.0, result.accuracyMean(), 1e-12);
        assertThrows(IllegalArgumentException.class, () -> Evaluator.accuracyBySpecies(List.of()));
        assertThrows(IllegalArgumentException.class, () -> Evaluator.confusionBySpecies(List.of()));
    }

    @Test
    void runsMockPipelineIndependently() {
        int[] labels = new int[30];
        for (int i = 0; i < labels.length; i++) {
            labels[i] = i / 5;
        }
        EpisodeSampler sampler = new EpisodeSampler(labels, 6, 5, 1, 1, 3, 7L);
        RunConfig config = RunConfig.baseline(5, 1, 1, 3, 7L);

        EvalResult result = new Evaluator("baseline").evaluate(sampler, new MockPipeline(), config);

        assertEquals(3, result.episodes());
        assertEquals(1.0, result.accuracyMean(), 1e-12);
        assertEquals(0.0, result.accuracyCi95(), 1e-12);
    }
}
