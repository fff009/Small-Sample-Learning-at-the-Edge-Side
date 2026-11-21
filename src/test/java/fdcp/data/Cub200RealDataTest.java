package fdcp.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import ai.djl.ndarray.types.Shape;
import fdcp.common.EpisodeResult;
import fdcp.common.EpisodeRunner;
import fdcp.common.RunConfig;
import fdcp.eval.Evaluator;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;
import org.junit.jupiter.api.Test;

/**
 * 真实 CUB-200-2011 数据的冒烟测试。
 *
 * <p>数据未放置时自动跳过，不影响其他成员运行单元测试；数据存在时验证
 * 划分文件与 classes.txt 一致、类别互斥，并能真实读取图像。</p>
 */
class Cub200RealDataTest {

    private static final Path ROOT = Path.of("data", "CUB_200_2011", "CUB_200_2011");
    private static final Path SPLITS = Path.of("data", "splits", "cub200");

    @Test
    void realSplitsAreDisjointAndLoadable() {
        assumeTrue(Files.isRegularFile(ROOT.resolve("classes.txt")),
                "CUB-200-2011 not present, skip real-data smoke test");

        SpeciesCatalog catalog = SpeciesCatalog.fromClassesFile(ROOT.resolve("classes.txt"));
        Cub200Dataset.SplitSummary summary = Cub200Dataset.validateSplits(SPLITS, catalog);

        assertEquals(200, catalog.size());
        assertEquals(120, summary.base().size());
        assertEquals(30, summary.val().size());
        assertEquals(50, summary.test().size());

        try (Cub200Dataset dataset = new Cub200Dataset(ROOT, SPLITS, "test")) {
            int[] testClasses = dataset.splitClassIds();
            assertEquals(50, testClasses.length);
            Set<Integer> allowed = Arrays.stream(testClasses).boxed().collect(Collectors.toSet());
            for (int label : dataset.labels()) {
                assertTrue(allowed.contains(label), "test split contains unseen class " + label);
            }

            Batch batch = dataset.load(new int[]{0});
            try {
                assertEquals(new Shape(1, 3, 84, 84), batch.images.getShape());
            } finally {
                batch.images.close();
            }
        }
    }

    @Test
    void realEpisodesIncludeClass200AndSpeciesStatisticsUseGlobalIds() {
        assumeTrue(Files.isRegularFile(ROOT.resolve("classes.txt")),
                "CUB-200-2011 not present, skip real-data smoke test");

        try (Cub200Dataset dataset = new Cub200Dataset(ROOT, SPLITS, "test")) {
            int[] labels = dataset.labels();
            assertEquals(200, dataset.numClasses());

            // 50-way 覆盖 test 划分全部物种，必然包含全局物种 200（标签上界）。
            EpisodeSampler sampler = new EpisodeSampler(
                    labels, dataset.numClasses(), 50, 1, 1, 2, 42L);
            boolean sawClass200 = false;
            for (Episode episode : sampler) {
                assertEquals(50, episode.supportCount());
                int[] support = episode.supportIdx();
                int[] query = episode.queryIdx();
                for (int way = 0; way < 50; way++) {
                    assertEquals(labels[support[way]], labels[query[way]],
                            "query must share its support species");
                    if (labels[support[way]] == 200) {
                        sawClass200 = true;
                    }
                }
            }
            assertTrue(sawClass200, "global species 200 must be sampleable");

            EpisodeRunner perfect = (episode, config) -> {
                List<EpisodeResult> results = new ArrayList<>();
                for (int trueLabel : episode.queryLabels(config.qQuery())) {
                    results.add(new EpisodeResult(trueLabel, trueLabel,
                            new double[50], new double[50], 0.0, false));
                }
                return results;
            };
            Evaluator.Evaluation evaluation = new Evaluator("baseline").evaluateDetailed(
                    sampler, perfect, RunConfig.baseline(50, 1, 1, 2, 42L), labels);

            Map<Integer, Double> accuracy = Evaluator.accuracyBySpecies(evaluation.speciesQueries());
            assertEquals(50, accuracy.size());
            assertEquals(1.0, accuracy.get(200), 1e-12);
            assertTrue(accuracy.keySet().stream().allMatch(species -> species >= 151 && species <= 200),
                    "species statistics must use global CUB ids 151..200");
        }
    }
}
