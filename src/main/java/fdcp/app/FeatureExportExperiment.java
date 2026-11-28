package fdcp.app;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import fdcp.calibrate.Calibrator;
import fdcp.calibrate.FeatureExporter;
import fdcp.calibrate.IdentityCalibrator;
import fdcp.calibrate.MeanVarCalibrator;
import fdcp.common.RunConfig;
import fdcp.data.Batch;
import fdcp.data.Cub200Dataset;
import fdcp.data.Episode;
import fdcp.data.EpisodeSampler;
import fdcp.model.Embedder;
import fdcp.model.ModelIO;
import fdcp.proto.AdaptivePrototypeUpdater;
import fdcp.proto.Prototypes;
import java.nio.file.Path;
import java.util.List;

/** 从真实 Episode 导出校准前/后的 support、query 与 prototype 二维 PCA 坐标。 */
final class FeatureExportExperiment {
    private FeatureExportExperiment() {
    }

    static void export(Path cubRoot, Path splits, Path modelDir, Path statsFile,
                       List<Path> configFiles, Path outputDir) throws Exception {
        Embedder embedder = new ModelIO().load(modelDir);
        try (Cub200Dataset testSet = new Cub200Dataset(cubRoot, splits, "test")) {
            double trainedAlign = new ModelIO().trainingAlignLambda(modelDir);
            for (Path configFile : configFiles) {
                RunConfig config = new Config().load(configFile);
                validateModel(config, trainedAlign, modelDir);
                String method = methodName(configFile);
                try (NDManager manager = NDManager.newBaseManager()) {
                    Episode episode = new EpisodeSampler(
                            testSet.labels(), testSet.numClasses(), config.nWay(), config.kShot(),
                            config.qQuery(), 1, config.seed()).episodeAt(0);
                    Batch support = testSet.load(episode.supportIdx());
                    Batch query = testSet.load(episode.queryIdx());
                    try (NDArray supportImages = support.images;
                         NDArray queryImages = query.images;
                         NDArray rawSupport = embedder.embed(supportImages, false);
                         NDArray rawQuery = embedder.embed(queryImages, false)) {
                        int[] supportLabels = episode.supportLabels(config.kShot());
                        int[] queryLabels = episode.queryLabels(config.qQuery());
                        try (NDArray beforePrototypes = Prototypes.build(
                                rawSupport, supportLabels, config.nWay())) {
                            write(outputDir, method, "before", manager, rawSupport, rawQuery,
                                    beforePrototypes, supportLabels, queryLabels);
                        }

                        Calibrator calibrator = config.calibrationEnabled()
                                ? MeanVarCalibrator.loadBaseStats(
                                        statsFile, config.alpha(), 1e-6, manager)
                                : new IdentityCalibrator();
                        Calibrated calibrated = calibrate(calibrator, rawSupport, rawQuery);
                        try (NDArray afterPrototypes = Prototypes.build(
                                     calibrated.support, supportLabels, config.nWay())) {
                            NDArray displayedPrototypes = afterPrototypes;
                            if (config.adaptiveEnabled()) {
                                displayedPrototypes = new AdaptivePrototypeUpdater(
                                        config.nIter(), config.alpha(), config.tau()).update(
                                        afterPrototypes, calibrated.query);
                            }
                            try {
                                write(outputDir, method, "after", manager,
                                        calibrated.support, calibrated.query, displayedPrototypes,
                                        supportLabels, queryLabels);
                            } finally {
                                if (displayedPrototypes != afterPrototypes) {
                                    displayedPrototypes.close();
                                }
                            }
                        } finally {
                            calibrated.close();
                        }
                    }
                }
                System.out.println("Exported real features: " + method);
            }
        } finally {
            closeEmbedder(embedder);
        }
    }

    private static void closeEmbedder(Embedder embedder) throws Exception {
        if (embedder instanceof AutoCloseable closeable) {
            closeable.close();
        }
    }

    private static Calibrated calibrate(Calibrator calibrator, NDArray support, NDArray query) {
        if (calibrator instanceof IdentityCalibrator) {
            return new Calibrated(support, query, false);
        }
        NDArray[] transformed = calibrator.calibrate(support, query);
        support.close();
        query.close();
        return new Calibrated(transformed[0], transformed[1], true);
    }

    private static void write(Path outputDir, String method, String stage, NDManager manager,
                              NDArray support, NDArray query, NDArray prototypes,
                              int[] supportLabels, int[] queryLabels) throws Exception {
        float[][] supportRows = rows(support);
        float[][] queryRows = rows(query);
        float[][] prototypeRows = rows(prototypes);
        int total = supportRows.length + queryRows.length + prototypeRows.length;
        float[][] allRows = new float[total][];
        int[] labels = new int[total];
        String[] kinds = new String[total];
        int offset = 0;
        for (int i = 0; i < supportRows.length; i++, offset++) {
            allRows[offset] = supportRows[i];
            labels[offset] = supportLabels[i];
            kinds[offset] = "support";
        }
        for (int i = 0; i < queryRows.length; i++, offset++) {
            allRows[offset] = queryRows[i];
            labels[offset] = queryLabels[i];
            kinds[offset] = "query";
        }
        for (int i = 0; i < prototypeRows.length; i++, offset++) {
            allRows[offset] = prototypeRows[i];
            labels[offset] = i;
            kinds[offset] = "prototype";
        }
        try (NDArray points = manager.create(allRows)) {
            Path file = outputDir.resolve("features").resolve(method + "-" + stage + ".json");
            new FeatureExporter().export(file, points, labels, kinds, method, stage);
        }
    }

    private static float[][] rows(NDArray array) {
        long[] shape = array.getShape().getShape();
        if (shape.length != 2) {
            throw new IllegalArgumentException("feature matrix must be 2-D");
        }
        int rows = (int) shape[0];
        int dim = (int) shape[1];
        float[] flat = array.toFloatArray();
        float[][] result = new float[rows][dim];
        for (int i = 0; i < rows; i++) {
            System.arraycopy(flat, i * dim, result[i], 0, dim);
        }
        return result;
    }

    private static void validateModel(RunConfig config, double trainedAlign, Path modelDir) {
        boolean alignAblation = config.calibrationEnabled() && !config.adaptiveEnabled()
                && config.alignLambda() > 0.0;
        if (alignAblation && Math.abs(trainedAlign - config.alignLambda()) > 1e-9) {
            throw new IllegalStateException(modelDir + " does not match calibrate_align training");
        }
        if (trainedAlign > 0.0 && !alignAblation) {
            throw new IllegalStateException(modelDir + " is an aligned model; use calibrate_align config");
        }
    }

    private static String methodName(Path configFile) {
        String name = configFile.getFileName().toString();
        return name.endsWith(".json") ? name.substring(0, name.length() - 5) : name;
    }

    private record Calibrated(NDArray support, NDArray query, boolean owned) {
        private void close() {
            if (owned) {
                support.close();
                query.close();
            }
        }
    }
}
