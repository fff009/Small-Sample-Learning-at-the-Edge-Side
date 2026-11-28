package fdcp.api;

import ai.djl.ndarray.NDManager;
import fdcp.app.Pipeline;
import fdcp.calibrate.Calibrator;
import fdcp.calibrate.IdentityCalibrator;
import fdcp.calibrate.MeanVarCalibrator;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;
import fdcp.data.Cub200Dataset;
import fdcp.data.Episode;
import fdcp.data.EpisodeSampler;
import fdcp.model.Embedder;
import fdcp.proto.BaselineRunner;
import java.io.IOException;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** 真实 CUB Episode 采样与原型网络预测，不返回 mock 结果。 */
public final class DemoController implements AutoCloseable {
    private final Cub200Dataset dataset;
    private final ModelContext ordinary;
    private final ModelContext aligned;
    private final int[] datasetLabels;

    public DemoController(Cub200Dataset dataset, Embedder embedder, Path statsFile) {
        this(dataset, embedder, statsFile, null, null);
    }

    public DemoController(Cub200Dataset dataset, Embedder embedder, Path statsFile,
                          Embedder alignedEmbedder, Path alignedStatsFile) {
        this.dataset = Objects.requireNonNull(dataset, "dataset");
        this.ordinary = new ModelContext(embedder, statsFile);
        this.aligned = alignedEmbedder == null ? null
                : new ModelContext(alignedEmbedder, alignedStatsFile);
        this.datasetLabels = dataset.labels();
    }

    /** POST /api/demo/random-episode：返回可复现的图片 URL、临时标签和全局物种 ID。 */
    public String randomEpisode(String requestJson) {
        RunConfig config = parseConfig(requestJson);
        Episode episode = sample(config);
        int[] support = episode.supportIdx();
        int[] query = episode.queryIdx();
        return "{"
                + "\"mock\":false,"
                + "\"supportIds\":" + imageUrls(support) + ","
                + "\"queryIds\":" + imageUrls(query) + ","
                + "\"supportLabels\":" + intArray(episode.supportLabels(config.kShot())) + ","
                + "\"queryLabels\":" + intArray(episode.queryLabels(config.qQuery())) + ","
                + "\"supportGlobalLabels\":" + globalLabels(support) + ","
                + "\"queryGlobalLabels\":" + globalLabels(query)
                + "}";
    }

    /** POST /api/demo/predict：按相同 seed 重建 Episode，返回第一条 query 的真实预测。 */
    public synchronized String predict(String requestJson) throws IOException {
        RunConfig config = parseConfig(requestJson);
        Episode episode = sample(config);
        ModelContext context = config.calibrationEnabled() && !config.adaptiveEnabled()
                && config.alignLambda() > 0.0 ? aligned : ordinary;
        if (context == null) {
            throw new IllegalArgumentException(
                    "alignLambda > 0 requires --align-model-dir and --align-stats-file");
        }

        try (NDManager statsManager = NDManager.newBaseManager()) {
            Calibrator calibrator = config.calibrationEnabled()
                    ? MeanVarCalibrator.loadBaseStats(
                            context.statsFile, config.alpha(), 1e-6, statsManager)
                    : new IdentityCalibrator();
            Pipeline pipeline = new Pipeline(
                    dataset, context.embedder, calibrator, new BaselineRunner());
            List<EpisodeResult> results = pipeline.run(episode, config);
            if (results.isEmpty()) {
                throw new IllegalStateException("prediction returned no query result");
            }
            int[] localSupport = episode.supportLabels(config.kShot());
            int[] globalSupport = new int[localSupport.length];
            int[] supportIndices = episode.supportIdx();
            for (int i = 0; i < localSupport.length; i++) {
                globalSupport[i] = datasetLabels[supportIndices[i]];
            }
            LabelMap map = new LabelMap(localSupport, globalSupport);
            return annotate(results.get(0), map, config, results.size(), context == aligned);
        }
    }

    public Path imagePath(int sampleIndex) {
        return dataset.imagePath(sampleIndex);
    }

    private Episode sample(RunConfig config) {
        return new EpisodeSampler(datasetLabels, dataset.numClasses(), config.nWay(), config.kShot(),
                config.qQuery(), 1, config.seed()).episodeAt(0);
    }

    private String imageUrls(int[] indices) {
        StringBuilder json = new StringBuilder("[");
        for (int i = 0; i < indices.length; i++) {
            if (i > 0) {
                json.append(',');
            }
            json.append("\"/api/demo/image?index=").append(indices[i]).append('"');
        }
        return json.append(']').toString();
    }

    private String globalLabels(int[] indices) {
        int[] labels = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            labels[i] = datasetLabels[indices[i]];
        }
        return intArray(labels);
    }

    private String annotate(EpisodeResult result, LabelMap map, RunConfig config,
                            int queryCount, boolean alignedModel) {
        int predictedGlobal = map.globalId(result.predictedClass());
        int trueGlobal = map.globalId(result.trueClass());
        double[] probabilities = result.probabilities();
        double[] distances = result.distances();
        StringBuilder candidates = new StringBuilder("[");
        for (int local = 0; local < probabilities.length; local++) {
            int global = map.globalId(local);
            if (local > 0) {
                candidates.append(',');
            }
            candidates.append("{\"globalId\":").append(global)
                    .append(",\"speciesName\":").append(quote(nameById(global)))
                    .append(",\"probability\":").append(number(probabilities[local]))
                    .append(",\"distance\":").append(number(distances[local]))
                    .append('}');
        }
        candidates.append(']');
        return "{"
                + "\"mock\":false,"
                + "\"predictedClass\":" + result.predictedClass() + ","
                + "\"predictedGlobalId\":" + predictedGlobal + ","
                + "\"predictedSpeciesName\":" + quote(nameById(predictedGlobal)) + ","
                + "\"trueClass\":" + result.trueClass() + ","
                + "\"trueGlobalId\":" + trueGlobal + ","
                + "\"trueSpeciesName\":" + quote(nameById(trueGlobal)) + ","
                + "\"probabilities\":" + doubleArray(probabilities) + ","
                + "\"distances\":" + doubleArray(distances) + ","
                + "\"candidates\":" + candidates + ","
                + "\"latencyMs\":" + number(result.latencyMs()) + ","
                + "\"queryIndex\":0,\"queryCount\":" + queryCount + ","
                + "\"calibrationEnabled\":" + config.calibrationEnabled() + ","
                + "\"adaptiveEnabled\":" + config.adaptiveEnabled() + ","
                + "\"alignedModel\":" + alignedModel + ","
                + "\"transductive\":" + result.transductive()
                + "}";
    }

    private String nameById(int globalId) {
        String raw = dataset.catalog().nameOf(globalId);
        return raw.replaceFirst("^\\d+\\.", "").replace('_', ' ');
    }

    private RunConfig parseConfig(String json) {
        return new RunConfig(
                readInt(json, "nWay", 5),
                readInt(json, "kShot", 1),
                readInt(json, "qQuery", 1),
                1,
                (long) readNumber(json, "seed", 42),
                readBoolean(json, "calibrationEnabled", false),
                readNumber(json, "alpha", 0.7),
                readNumber(json, "alignLambda", 0.0),
                readNumber(json, "tau", 0.9),
                readInt(json, "nIter", 0),
                readBoolean(json, "adaptiveEnabled", false));
    }

    @Override
    public void close() throws Exception {
        closeEmbedder(ordinary.embedder);
        if (aligned != null && aligned.embedder != ordinary.embedder) {
            closeEmbedder(aligned.embedder);
        }
    }

    private static void closeEmbedder(Embedder embedder) throws Exception {
        if (embedder instanceof AutoCloseable closeable) {
            closeable.close();
        }
    }

    private record ModelContext(Embedder embedder, Path statsFile) {
        private ModelContext {
            Objects.requireNonNull(embedder, "embedder");
            Objects.requireNonNull(statsFile, "statsFile");
        }
    }

    private static final class LabelMap {
        private final Map<Integer, Integer> localToGlobal = new HashMap<>();

        private LabelMap(int[] localLabels, int[] globalLabels) {
            for (int i = 0; i < localLabels.length; i++) {
                Integer previous = localToGlobal.putIfAbsent(localLabels[i], globalLabels[i]);
                if (previous != null && previous != globalLabels[i]) {
                    throw new IllegalStateException("inconsistent episode label mapping");
                }
            }
        }

        private int globalId(int local) {
            Integer global = localToGlobal.get(local);
            if (global == null) {
                throw new IllegalArgumentException("local class is absent from support labels: " + local);
            }
            return global;
        }
    }

    private static String intArray(int[] values) {
        StringBuilder json = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                json.append(',');
            }
            json.append(values[i]);
        }
        return json.append(']').toString();
    }

    private static String doubleArray(double[] values) {
        StringBuilder json = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                json.append(',');
            }
            json.append(number(values[i]));
        }
        return json.append(']').toString();
    }

    private static String number(double value) {
        return String.format(java.util.Locale.ROOT, "%.6f",
                Double.isFinite(value) ? value : 0.0);
    }

    private static String quote(String value) {
        return "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }

    private static double readNumber(String json, String key, double fallback) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)").matcher(json);
        return matcher.find() ? Double.parseDouble(matcher.group(1)) : fallback;
    }

    private static int readInt(String json, String key, int fallback) {
        return (int) readNumber(json, key, fallback);
    }

    private static boolean readBoolean(String json, String key, boolean fallback) {
        Matcher matcher = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*(true|false)").matcher(json);
        return matcher.find() ? Boolean.parseBoolean(matcher.group(1)) : fallback;
    }
}
