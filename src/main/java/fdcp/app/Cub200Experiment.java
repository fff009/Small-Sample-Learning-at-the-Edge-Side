package fdcp.app;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import fdcp.calibrate.Calibrator;
import fdcp.calibrate.IdentityCalibrator;
import fdcp.calibrate.MeanVarCalibrator;
import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import fdcp.data.Batch;
import fdcp.data.Cub200Dataset;
import fdcp.data.EpisodeSampler;
import fdcp.eval.Evaluator;
import fdcp.eval.ResultWriter;
import fdcp.model.BasePretrainer;
import fdcp.model.Embedder;
import fdcp.model.ModelIO;
import fdcp.model.ResNet12Embedder;
import fdcp.model.SimpleConvEmbedder;
import fdcp.proto.BaselineRunner;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** CUB-200 真实数据训练、统计量估计与 Episode 评测入口。 */
public final class Cub200Experiment {
    private static final Path DEFAULT_CUB_ROOT = Path.of("data", "CUB_200_2011", "CUB_200_2011");
    private static final Path DEFAULT_SPLITS = Path.of("data", "splits", "cub200");
    private static final String DEFAULT_CONFIGS =
            "configs/baseline.json,configs/calibrate.json,configs/calibrate_align.json,configs/adaptive.json";

    private Cub200Experiment() {
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 0 || "help".equals(args[0]) || "--help".equals(args[0])) {
            printUsage();
            return;
        }
        String command = args[0];
        Options options = Options.parse(args);
        switch (command) {
            case "init" -> initializeModel(options);
            case "train" -> train(options);
            case "stats" -> estimateStats(options);
            case "eval" -> evaluate(options);
            case "serve" -> serve(options);
            case "features" -> exportFeatures(options);
            default -> {
                printUsage();
                throw new IllegalArgumentException("unknown command: " + command);
            }
        }
    }

    /** 仅初始化随机权重用于真实数据链路冒烟，不得把结果写入正式报告。 */
    private static void initializeModel(Options options) throws Exception {
        Path modelDir = options.path("model-dir", "checkpoints/simpleconv-smoke");
        ensureModelOutputAllowed(modelDir, options.flag("force"));
        Embedder embedder = newEmbedder(options);
        try (NDManager manager = NDManager.newBaseManager()) {
            Block block = blockOf(embedder);
            block.initialize(manager, DataType.FLOAT32,
                    new Shape(1, 3, imageSizeOf(embedder), imageSizeOf(embedder)));
            new ModelIO().save(embedder, modelDir);
        } finally {
            closeEmbedder(embedder);
        }
        System.out.println("Initialized UNTRAINED smoke model: " + modelDir);
        System.out.println("WARNING: random weights are only for integration tests, not experiment results.");
    }

    private static void train(Options options) throws Exception {
        Path modelDir = options.path("model-dir", "checkpoints/simpleconv");
        ensureModelOutputAllowed(modelDir, options.flag("force"));
        Embedder embedder = newEmbedder(options);
        int epochs = options.integer("epochs", 1);
        int batchSize = options.integer("batch-size", BasePretrainer.DEFAULT_BATCH_SIZE);
        float learningRate = (float) options.number("learning-rate", BasePretrainer.DEFAULT_LEARNING_RATE);
        double alignLambda = options.number("align-lambda", 0.0);
        System.out.printf("Training epochs=%d batchSize=%d alignLambda=%.4f%n",
                epochs, batchSize, alignLambda);
        try (Cub200Dataset trainSet = new Cub200Dataset(
                     options.path("cub-root", DEFAULT_CUB_ROOT.toString()),
                     options.path("splits", DEFAULT_SPLITS.toString()), "base");
             BasePretrainer trainer = new BasePretrainer(
                     embedder, batchSize, learningRate, BasePretrainer.DEFAULT_MOMENTUM,
                     BasePretrainer.DEFAULT_WEIGHT_DECAY, options.longValue("seed", 42L), 20)) {
            trainer.trainAndSave(trainSet, epochs, modelDir, alignLambda);
            Path curveFile = modelDir.resolve("training-curve.json");
            writeTrainingCurves(curveFile, trainer.trainingCurve(), alignLambda);
            System.out.println("Saved training curve: " + curveFile);
        }
        System.out.println("Saved base-trained model: " + modelDir);
    }

    private static void writeTrainingCurves(Path file, List<BasePretrainer.TrainingCurvePoint> curve,
                                            double alignLambda) throws IOException {
        StringBuilder json = new StringBuilder("{\"curves\":[");
        String method = alignLambda > 0.0 ? "calibrate_align" : "base";
        for (int i = 0; i < curve.size(); i++) {
            BasePretrainer.TrainingCurvePoint point = curve.get(i);
            if (i > 0) {
                json.append(',');
            }
            json.append("{\"method\":\"").append(method).append("\",")
                    .append("\"epoch\":").append(point.epoch()).append(',')
                    .append("\"trainLoss\":").append(String.format(java.util.Locale.ROOT, "%.8f", point.trainLoss()))
                    .append(",\"trainAccuracy\":")
                    .append(String.format(java.util.Locale.ROOT, "%.8f", point.trainAccuracy()))
                    .append('}');
        }
        json.append("]}\n");
        Files.writeString(file, json.toString(), StandardCharsets.UTF_8);
    }

    private static void serve(Options options) throws Exception {
        Path alignedModel = options.path("align-model-dir", "checkpoints/simpleconv-base-align-e30");
        Path alignedStats = options.path("align-stats-file", "cache/base-stats-simpleconv-align-e30.json");
        ApiServerLauncher.serve(
                options.path("cub-root", DEFAULT_CUB_ROOT.toString()),
                options.path("splits", DEFAULT_SPLITS.toString()),
                options.path("model-dir", "checkpoints/simpleconv-base-e30"),
                options.path("stats-file", "cache/base-stats-simpleconv-e30.json"),
                alignedModel, alignedStats,
                options.path("results-dir", "results/raw"),
                options.integer("port", 8080));
    }

    private static void exportFeatures(Options options) throws Exception {
        FeatureExportExperiment.export(
                options.path("cub-root", DEFAULT_CUB_ROOT.toString()),
                options.path("splits", DEFAULT_SPLITS.toString()),
                options.path("model-dir", "checkpoints/simpleconv-base-e30"),
                options.path("stats-file", "cache/base-stats-simpleconv-e30.json"),
                options.configPaths("configs", DEFAULT_CONFIGS),
                options.path("output-dir", "results/raw"));
    }

    private static void estimateStats(Options options) throws Exception {
        Path modelDir = options.path("model-dir", "checkpoints/simpleconv");
        Path statsFile = options.path("stats-file", "cache/base-stats.json");
        int limit = options.integer("limit", 0);
        int batchSize = options.integer("batch-size", 32);
        Embedder embedder = new ModelIO().load(modelDir);
        try (Cub200Dataset baseSet = new Cub200Dataset(
                     options.path("cub-root", DEFAULT_CUB_ROOT.toString()),
                     options.path("splits", DEFAULT_SPLITS.toString()), "base");
             NDManager manager = NDManager.newBaseManager()) {
            int total = limit > 0 ? Math.min(limit, baseSet.labels().length) : baseSet.labels().length;
            List<float[]> rows = new ArrayList<>(total);
            for (int start = 0; start < total; start += batchSize) {
                int end = Math.min(start + batchSize, total);
                int[] indices = new int[end - start];
                for (int i = 0; i < indices.length; i++) {
                    indices[i] = start + i;
                }
                Batch batch = baseSet.load(indices);
                try (NDArray images = batch.images;
                     NDArray features = embedder.embed(images, false)) {
                    float[] flat = features.toFloatArray();
                    int dim = embedder.dim();
                    for (int row = 0; row < indices.length; row++) {
                        float[] values = new float[dim];
                        System.arraycopy(flat, row * dim, values, 0, dim);
                        rows.add(values);
                    }
                }
            }
            if (rows.isEmpty()) {
                throw new IllegalArgumentException("no base features collected");
            }
            try (NDArray all = manager.create(rows.toArray(new float[0][]))) {
                float[][] stats = MeanVarCalibrator.estimateBaseStats(all);
                MeanVarCalibrator.saveBaseStats(statsFile, stats[0], stats[1]);
            }
            System.out.println("Saved base statistics: " + statsFile + " (samples=" + rows.size()
                    + ", dim=" + embedder.dim() + ")");
        } finally {
            closeEmbedder(embedder);
        }
    }

    private static void evaluate(Options options) throws Exception {
        Path modelDir = options.path("model-dir", "checkpoints/simpleconv");
        Path statsFile = options.path("stats-file", "cache/base-stats.json");
        Path output = options.path("output", "results/raw");
        int episodeOverride = options.integer("episodes", 0);
        long seedOverride = options.longValue("seed", -1L);
        String codeVersion = options.value("code-version", "working-tree");
        double trainedAlignLambda = new ModelIO().trainingAlignLambda(modelDir);
        System.out.printf("Model training.alignLambda=%.4f%n", trainedAlignLambda);
        for (String configName : options.value("configs", DEFAULT_CONFIGS).split(",")) {
            validateModelAlignment(new Config().load(Path.of(configName.trim())), trainedAlignLambda);
        }
        Embedder embedder = new ModelIO().load(modelDir);
        List<EvalResult> summaries = new ArrayList<>();
        ResultWriter writer = new ResultWriter();
        try (Cub200Dataset testSet = new Cub200Dataset(
                     options.path("cub-root", DEFAULT_CUB_ROOT.toString()),
                     options.path("splits", DEFAULT_SPLITS.toString()), "test");
             NDManager statsManager = NDManager.newBaseManager()) {
            for (String configName : options.value("configs", DEFAULT_CONFIGS).split(",")) {
                Path configPath = Path.of(configName.trim());
                RunConfig config = new Config().load(configPath);
                if (episodeOverride > 0) {
                    config = withEpisodes(config, episodeOverride);
                }
                if (seedOverride >= 0) {
                    config = withSeed(config, seedOverride);
                }
                String method = methodOf(configPath);
                Calibrator calibrator = config.calibrationEnabled()
                        ? MeanVarCalibrator.loadBaseStats(statsFile, config.alpha(), 1e-6, statsManager)
                        : new IdentityCalibrator();
                Pipeline pipeline = new Pipeline(testSet, embedder, calibrator, new BaselineRunner());
                EpisodeSampler sampler = new EpisodeSampler(
                        testSet.labels(), testSet.numClasses(), config.nWay(), config.kShot(),
                        config.qQuery(), config.episodes(), config.seed());

                Evaluator.Evaluation evaluation = new Evaluator(method).evaluateDetailed(
                        sampler, pipeline, config, testSet.labels());
                EvalResult raw = evaluation.summary();
                EvalResult summary = new EvalResult(
                        raw.method(), raw.shot(), raw.seed(), raw.episodes(),
                        raw.accuracyMean(), raw.accuracyCi95(),
                        pipeline.meanShiftBefore(), pipeline.meanShiftAfter());
                summaries.add(summary);
                writer.writeRawJsonl(output.resolve(method + "_queries.jsonl"),
                        method, config, codeVersion, evaluation.queries());
                writeSpeciesAccuracy(output.resolve(method + "_species_accuracy.csv"), testSet, evaluation);
                System.out.printf("%s shot=%d seed=%d episodes=%d accuracy=%.4f ci95=%.4f%n",
                        method, summary.shot(), summary.seed(), summary.episodes(),
                        summary.accuracyMean(), summary.accuracyCi95());
            }
            writer.writeJsonl(output.resolve("summary.jsonl"), summaries);
            writer.writeCsv(output.resolve("summary.csv"), summaries);
            writer.writeMarkdownTable(output.resolve("summary.md"), summaries);
            writer.writeFrontendSummary(output.resolve("summary.json"), summaries);
            System.out.println("Saved evaluation outputs: " + output);
        } finally {
            closeEmbedder(embedder);
        }
    }

    private static void writeSpeciesAccuracy(Path file, Cub200Dataset dataset,
                                             Evaluator.Evaluation evaluation) throws IOException {
        Map<Integer, Double> accuracy = Evaluator.accuracyBySpecies(evaluation.speciesQueries());
        StringBuilder csv = new StringBuilder("speciesId,speciesName,accuracy\n");
        for (Map.Entry<Integer, Double> entry : accuracy.entrySet()) {
            csv.append(entry.getKey()).append(',')
                    .append('"').append(dataset.catalog().nameOf(entry.getKey()).replace("\"", "\"\""))
                    .append("\",")
                    .append(entry.getValue()).append('\n');
        }
        Files.createDirectories(file.toAbsolutePath().getParent());
        Files.writeString(file, csv.toString(), StandardCharsets.UTF_8);
    }

    private static void validateModelAlignment(RunConfig config, double trainedAlignLambda) {
        boolean alignAblation = requiresAlignedModel(config);
        if (alignAblation && Math.abs(config.alignLambda() - trainedAlignLambda) > 1e-9) {
            throw new IllegalArgumentException(
                    "calibrate_align requires train --align-lambda " + config.alignLambda()
                            + ", but model training.alignLambda=" + trainedAlignLambda);
        }
        if (!alignAblation && trainedAlignLambda > 0.0) {
            throw new IllegalArgumentException(
                    "aligned model is only valid for calibrate_align; use the unaligned model "
                            + "for baseline/calibrate/adaptive and --configs configs/calibrate_align.json");
        }
    }

    private static boolean requiresAlignedModel(RunConfig config) {
        return config.calibrationEnabled() && !config.adaptiveEnabled() && config.alignLambda() > 0.0;
    }

    private static RunConfig withEpisodes(RunConfig config, int episodes) {
        return new RunConfig(config.nWay(), config.kShot(), config.qQuery(), episodes, config.seed(),
                config.calibrationEnabled(), config.alpha(), config.alignLambda(), config.tau(),
                config.nIter(), config.adaptiveEnabled());
    }

    private static RunConfig withSeed(RunConfig config, long seed) {
        return new RunConfig(config.nWay(), config.kShot(), config.qQuery(), config.episodes(), seed,
                config.calibrationEnabled(), config.alpha(), config.alignLambda(), config.tau(),
                config.nIter(), config.adaptiveEnabled());
    }

    private static String methodOf(Path configPath) {
        String name = configPath.getFileName().toString();
        return name.endsWith(".json") ? name.substring(0, name.length() - 5) : name;
    }

    private static Embedder newEmbedder(Options options) {
        String backbone = options.value("backbone", "simpleconv");
        return switch (backbone) {
            case "simpleconv" -> new SimpleConvEmbedder(options.integer("dim", 32));
            case "resnet12" -> new ResNet12Embedder();
            default -> throw new IllegalArgumentException("backbone must be simpleconv or resnet12");
        };
    }

    private static Block blockOf(Embedder embedder) {
        if (embedder instanceof ResNet12Embedder resNet12) {
            return resNet12.block();
        }
        return ((SimpleConvEmbedder) embedder).block();
    }

    private static int imageSizeOf(Embedder embedder) {
        if (embedder instanceof ResNet12Embedder resNet12) {
            return resNet12.imageSize();
        }
        return ((SimpleConvEmbedder) embedder).imageSize();
    }

    private static void closeEmbedder(Embedder embedder) throws Exception {
        if (embedder instanceof AutoCloseable closeable) {
            closeable.close();
        }
    }

    private static void ensureModelOutputAllowed(Path modelDir, boolean force) {
        if (!force && Files.exists(modelDir.resolve("params.bin"))) {
            throw new IllegalArgumentException("model already exists: " + modelDir
                    + "; choose another --model-dir or explicitly pass --force");
        }
    }

    private static void printUsage() {
        System.out.println("""
                FDCP CUB-200 real-data commands (run from project root):
                  init  --model-dir checkpoints/simpleconv-smoke --backbone simpleconv --dim 32
                  train --model-dir checkpoints/simpleconv --backbone simpleconv --dim 32 --epochs 1 \
                        [--align-lambda 0.1]
                  stats --model-dir checkpoints/simpleconv --stats-file cache/base-stats.json [--limit 128]
                  eval  --model-dir checkpoints/simpleconv --stats-file cache/base-stats.json \
                        [--configs configs/baseline.json] [--episodes 2] [--output results/smoke]
                  features --model-dir checkpoints/simpleconv-base-e30 \
                        --stats-file cache/base-stats-simpleconv-e30.json --output-dir results/raw
                  serve --model-dir checkpoints/simpleconv-base-e30 \
                        --stats-file cache/base-stats-simpleconv-e30.json \
                        --align-model-dir checkpoints/simpleconv-base-align-e30 \
                        --align-stats-file cache/base-stats-simpleconv-align-e30.json --port 8080

                Options:
                  --cub-root data/CUB_200_2011/CUB_200_2011
                  --splits data/splits/cub200
                  --batch-size 32 --learning-rate 0.1 --seed 42 --align-lambda 0.0
                  --code-version <commit>
                  --force allows replacing an existing model directory.
                init creates random weights for smoke tests only. Formal results require train first.
                calibrate_align requires a separately trained --align-lambda model and a separate eval.
                """);
    }

    private static final class Options {
        private final Map<String, String> values;

        private Options(Map<String, String> values) {
            this.values = values;
        }

        static Options parse(String[] args) {
            Map<String, String> values = new HashMap<>();
            for (int i = 1; i < args.length; i++) {
                String arg = args[i];
                if (!arg.startsWith("--")) {
                    throw new IllegalArgumentException("unexpected argument: " + arg);
                }
                String key = arg.substring(2);
                String value = "true";
                if (i + 1 < args.length && !args[i + 1].startsWith("--")) {
                    value = args[++i];
                }
                values.put(key, value);
            }
            return new Options(values);
        }

        String value(String key, String fallback) {
            return values.getOrDefault(key, fallback);
        }

        Path path(String key, String fallback) {
            return Path.of(value(key, fallback));
        }

        int integer(String key, int fallback) {
            return Integer.parseInt(value(key, Integer.toString(fallback)));
        }

        long longValue(String key, long fallback) {
            return Long.parseLong(value(key, Long.toString(fallback)));
        }

        double number(String key, double fallback) {
            return Double.parseDouble(value(key, Double.toString(fallback)));
        }

        List<Path> configPaths(String key, String fallback) {
            List<Path> paths = new ArrayList<>();
            for (String item : value(key, fallback).split(",")) {
                if (!item.isBlank()) {
                    paths.add(Path.of(item.trim()));
                }
            }
            return paths;
        }

        boolean flag(String key) {
            return Boolean.parseBoolean(value(key, "false"));
        }
    }
}
