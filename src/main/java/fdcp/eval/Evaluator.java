package fdcp.eval;

import fdcp.common.EpisodeResult;
import fdcp.common.EpisodeRunner;
import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import fdcp.data.Episode;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * 批量 Episode 评测。
 *
 * <p>只依赖 {@link EpisodeRunner}，因此真实 Pipeline 完成前可用 MockPipeline 独立验证。
 * 统计口径为“每个 Episode 的准确率”，再对 Episode 求均值与 95% 置信区间。
 * 逐 query 的预测、真实类别和是否正确会保存在 {@link Evaluation#queries()} 中，
 * 用于失败案例分析与原始记录导出。</p>
 *
 * <p>{@link EpisodeResult#predictedClass()} 与 {@link EpisodeResult#trueClass()} 均为
 * Episode 内临时标签 {@code 0..N-1}，不同 Episode 的同一个编号不代表同一物种。
 * 需要按物种统计时，调用带 {@code datasetLabels} 的重载；Evaluator 会利用 support
 * 样本下标把临时标签还原为全局物种 ID，并保存在 {@link Evaluation#speciesQueries()}。</p>
 *
 * <p>直推式结果必须显式标记：当 {@code adaptiveEnabled && nIter > 0} 时，
 * runner 返回的每个结果都必须是 {@code transductive=true}，否则视为契约违规并抛出异常。</p>
 */
public final class Evaluator {

    private final String method;

    public Evaluator() {
        this("unspecified");
    }

    public Evaluator(String method) {
        if (method == null || method.isBlank()) {
            throw new IllegalArgumentException("method must not be blank");
        }
        this.method = method;
    }

    public String method() {
        return method;
    }

    public EvalResult evaluate(Iterable<Episode> episodes, EpisodeRunner runner, RunConfig config) {
        return evaluateDetailed(episodes, runner, config, null, 0.0, 0.0).summary();
    }

    /**
     * @param shiftBefore 校准前 D_shift，由校准模块提供；没有采集时传 0
     * @param shiftAfter  校准后 D_shift，由校准模块提供；没有采集时传 0
     */
    public EvalResult evaluate(Iterable<Episode> episodes, EpisodeRunner runner, RunConfig config,
                               double shiftBefore, double shiftAfter) {
        return evaluateDetailed(episodes, runner, config, null, shiftBefore, shiftAfter).summary();
    }

    /** 提供数据集全局标签时，同时生成按物种统计所需的明细。 */
    public EvalResult evaluate(Iterable<Episode> episodes, EpisodeRunner runner, RunConfig config,
                               int[] datasetLabels) {
        return evaluateDetailed(episodes, runner, config, datasetLabels, 0.0, 0.0).summary();
    }

    public Evaluation evaluateDetailed(Iterable<Episode> episodes, EpisodeRunner runner,
                                       RunConfig config) {
        return evaluateDetailed(episodes, runner, config, null, 0.0, 0.0);
    }

    public Evaluation evaluateDetailed(Iterable<Episode> episodes, EpisodeRunner runner,
                                       RunConfig config, double shiftBefore, double shiftAfter) {
        return evaluateDetailed(episodes, runner, config, null, shiftBefore, shiftAfter);
    }

    public Evaluation evaluateDetailed(Iterable<Episode> episodes, EpisodeRunner runner,
                                       RunConfig config, int[] datasetLabels) {
        return evaluateDetailed(episodes, runner, config, datasetLabels, 0.0, 0.0);
    }

    /**
     * @param datasetLabels 数据集全局标签，通常为 {@code dataset.labels()}；传 null 时不生成物种明细
     */
    public Evaluation evaluateDetailed(Iterable<Episode> episodes, EpisodeRunner runner,
                                       RunConfig config, int[] datasetLabels,
                                       double shiftBefore, double shiftAfter) {
        Objects.requireNonNull(episodes, "episodes");
        Objects.requireNonNull(runner, "runner");
        Objects.requireNonNull(config, "config");

        boolean expectedTransductive = config.adaptiveEnabled() && config.nIter() > 0;
        List<QueryRecord> records = new ArrayList<>();
        List<SpeciesRecord> speciesRecords = new ArrayList<>();
        List<Double> accuracies = new ArrayList<>();
        int episodeIndex = 0;

        for (Episode episode : episodes) {
            int[] supportTempLabels = episode.supportLabels(config.kShot());
            if (supportTempLabels.length == 0) {
                throw new IllegalArgumentException("episode " + episodeIndex + " has no support sample");
            }
            int nWay = supportTempLabels[supportTempLabels.length - 1] + 1;
            int[] episodeSpecies = datasetLabels == null
                    ? null
                    : resolveEpisodeSpecies(episode, supportTempLabels, datasetLabels, episodeIndex);

            List<EpisodeResult> results = runner.run(episode, config);
            if (results == null || results.isEmpty()) {
                throw new IllegalArgumentException(
                        "runner returned no result for episode " + episodeIndex);
            }
            if (results.size() != episode.queryCount()) {
                throw new IllegalArgumentException(
                        "runner returned " + results.size() + " results but episode "
                                + episodeIndex + " has " + episode.queryCount() + " queries");
            }
            int correct = 0;
            for (int queryIndex = 0; queryIndex < results.size(); queryIndex++) {
                EpisodeResult result = results.get(queryIndex);
                if (result == null) {
                    throw new IllegalArgumentException(
                            "runner returned null at episode " + episodeIndex
                                    + ", query " + queryIndex);
                }
                if (result.transductive() != expectedTransductive) {
                    throw new IllegalArgumentException(
                            "transductive mismatch at episode " + episodeIndex + ", query "
                                    + queryIndex + ": expected " + expectedTransductive
                                    + " but runner returned " + result.transductive());
                }
                requireEpisodeLabel(result.predictedClass(), nWay,
                        "predictedClass", episodeIndex, queryIndex);
                requireEpisodeLabel(result.trueClass(), nWay,
                        "trueClass", episodeIndex, queryIndex);

                boolean isCorrect = result.predictedClass() == result.trueClass();
                if (isCorrect) {
                    correct++;
                }
                records.add(new QueryRecord(episodeIndex, queryIndex,
                        result.predictedClass(), result.trueClass(),
                        isCorrect, result.transductive()));
                if (episodeSpecies != null) {
                    speciesRecords.add(new SpeciesRecord(
                            episodeIndex,
                            queryIndex,
                            episodeSpecies[result.predictedClass()],
                            episodeSpecies[result.trueClass()],
                            isCorrect,
                            result.transductive()));
                }
            }
            accuracies.add(correct / (double) results.size());
            episodeIndex++;
        }

        if (episodeIndex == 0) {
            throw new IllegalArgumentException("no episode to evaluate");
        }
        double[] values = new double[accuracies.size()];
        for (int i = 0; i < values.length; i++) {
            values[i] = accuracies.get(i);
        }
        EvalResult summary = new EvalResult(
                method,
                config.kShot(),
                config.seed(),
                episodeIndex,
                Metrics.mean(values),
                Metrics.ci95HalfWidth(values),
                shiftBefore,
                shiftAfter);
        return new Evaluation(summary, records, speciesRecords);
    }

    /** 按真实物种统计 query 准确率；需要带 datasetLabels 的评测重载。 */
    public static Map<Integer, Double> accuracyBySpecies(List<SpeciesRecord> queries) {
        requireSpeciesRecords(queries);
        Map<Integer, int[]> counts = new TreeMap<>();
        for (SpeciesRecord query : queries) {
            int[] counter = counts.computeIfAbsent(query.trueSpecies(), key -> new int[2]);
            counter[1]++;
            if (query.correct()) {
                counter[0]++;
            }
        }
        Map<Integer, Double> accuracy = new TreeMap<>();
        for (Map.Entry<Integer, int[]> entry : counts.entrySet()) {
            accuracy.put(entry.getKey(), entry.getValue()[0] / (double) entry.getValue()[1]);
        }
        return accuracy;
    }

    /** 真实物种到预测物种的混淆计数；需要带 datasetLabels 的评测重载。 */
    public static Map<Integer, Map<Integer, Integer>> confusionBySpecies(List<SpeciesRecord> queries) {
        requireSpeciesRecords(queries);
        Map<Integer, Map<Integer, Integer>> confusion = new TreeMap<>();
        for (SpeciesRecord query : queries) {
            confusion.computeIfAbsent(query.trueSpecies(), key -> new TreeMap<>())
                    .merge(query.predictedSpecies(), 1, Integer::sum);
        }
        return confusion;
    }

    /**
     * 用 support 样本的全局标签建立 episode 临时标签到全局物种 ID 的映射。
     * support 按类别依次排列，因此同一临时标签的所有 support 样本必须属于同一物种。
     */
    private static int[] resolveEpisodeSpecies(Episode episode, int[] supportTempLabels,
                                               int[] datasetLabels, int episodeIndex) {
        int[] support = episode.supportIdx();
        int nWay = supportTempLabels[supportTempLabels.length - 1] + 1;
        int[] species = new int[nWay];
        Arrays.fill(species, -1);
        for (int i = 0; i < support.length; i++) {
            int sampleIndex = support[i];
            if (sampleIndex < 0 || sampleIndex >= datasetLabels.length) {
                throw new IllegalArgumentException(
                        "support sample index " + sampleIndex + " at episode " + episodeIndex
                                + " is outside dataset labels length " + datasetLabels.length);
            }
            int globalSpecies = datasetLabels[sampleIndex];
            int tempLabel = supportTempLabels[i];
            if (species[tempLabel] == -1) {
                species[tempLabel] = globalSpecies;
            } else if (species[tempLabel] != globalSpecies) {
                throw new IllegalArgumentException(
                        "episode " + episodeIndex + " temp class " + tempLabel
                                + " maps to both global species " + species[tempLabel]
                                + " and " + globalSpecies
                                + "; episode support must be ordered by class");
            }
        }
        return species;
    }

    private static void requireEpisodeLabel(int label, int nWay, String field,
                                            int episodeIndex, int queryIndex) {
        if (label < 0 || label >= nWay) {
            throw new IllegalArgumentException(
                    field + " " + label + " at episode " + episodeIndex + ", query " + queryIndex
                            + " is outside episode class range 0.." + (nWay - 1));
        }
    }

    private static void requireSpeciesRecords(List<SpeciesRecord> queries) {
        Objects.requireNonNull(queries, "queries");
        if (queries.isEmpty()) {
            throw new IllegalArgumentException(
                    "no species records; call evaluateDetailed with datasetLabels "
                            + "to collect species statistics");
        }
    }

    /** 一次评测的汇总结果、逐 query 明细与可选的按物种明细。 */
    public record Evaluation(EvalResult summary, List<QueryRecord> queries,
                             List<SpeciesRecord> speciesQueries) {
        public Evaluation {
            Objects.requireNonNull(summary, "summary");
            queries = List.copyOf(queries);
            speciesQueries = List.copyOf(speciesQueries);
        }

        /** 未提供 datasetLabels 时没有物种明细。 */
        public Evaluation(EvalResult summary, List<QueryRecord> queries) {
            this(summary, queries, List.of());
        }
    }

    /** 单条 query 预测记录，类别字段为 Episode 内临时标签。 */
    public record QueryRecord(int episodeIndex, int queryIndex,
                              int predictedClass, int trueClass,
                              boolean correct, boolean transductive) {
    }

    /** 单条 query 的全局物种记录，用于跨 Episode 正确汇总物种指标。 */
    public record SpeciesRecord(int episodeIndex, int queryIndex,
                                int predictedSpecies, int trueSpecies,
                                boolean correct, boolean transductive) {
    }
}
