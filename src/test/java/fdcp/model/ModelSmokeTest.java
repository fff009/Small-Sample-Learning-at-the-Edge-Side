package fdcp.model;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import fdcp.data.Batch;
import fdcp.data.Dataset;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * 成员 2 冒烟测试：合成图像，不依赖成员 1 的 CUB 数据。
 *
 * <p>覆盖 ResNet12 前向维度、SimpleConv base 预训练、模型保存/加载一致性、
 * 特征缓存的生命周期语义。
 */
class ModelSmokeTest {

    @Test
    void resNet12ProducesFixedDimensionFeatures() {
        try (NDManager manager = NDManager.newBaseManager()) {
            ResNet12Embedder embedder = new ResNet12Embedder();
            embedder.block().initialize(manager, DataType.FLOAT32,
                    new Shape(2, 3, ResNet12Embedder.IMAGE_SIZE, ResNet12Embedder.IMAGE_SIZE));

            NDArray images = manager.randomUniform(0.0f, 1.0f,
                    new Shape(2, 3, ResNet12Embedder.IMAGE_SIZE, ResNet12Embedder.IMAGE_SIZE));
            try (NDArray features = embedder.embed(images, false)) {
                assertEquals(2, features.getShape().get(0));
                assertEquals(ResNet12Embedder.FEATURE_DIM, features.getShape().get(1));
                for (float value : features.toFloatArray()) {
                    assertTrue(Float.isFinite(value), "feature must be finite");
                }
            }
        }
    }

    @Test
    void trainedModelSurvivesSaveAndLoad(@TempDir Path directory) throws IOException {
        try (SyntheticDataset dataset = new SyntheticDataset(16, 4);
             NDManager manager = NDManager.newBaseManager();
             BasePretrainer trainer = new BasePretrainer(
                     new SimpleConvEmbedder(32), 4, 0.05f, 0.9f, 0.0f, 7L, 0)) {

            trainer.trainAndSave(dataset, 1, directory);
            assertEquals(1, trainer.trainingCurve().size());
            BasePretrainer.TrainingCurvePoint point = trainer.trainingCurve().get(0);
            assertEquals(1, point.epoch());
            assertTrue(Double.isFinite(point.trainLoss()));
            assertTrue(point.trainAccuracy() >= 0.0 && point.trainAccuracy() <= 1.0);
            assertTrue(Files.isRegularFile(directory.resolve("params.bin")));
            assertTrue(Files.isRegularFile(directory.resolve("model.properties")));

            Properties properties = new Properties();
            try (InputStream input = Files.newInputStream(directory.resolve("model.properties"))) {
                properties.load(input);
            }
            assertEquals("1", properties.getProperty("training.epochs"));
            assertEquals("4", properties.getProperty("training.batchSize"));
            assertEquals("0.05", properties.getProperty("training.learningRate"));
            assertEquals("0.9", properties.getProperty("training.momentum"));
            assertEquals("0.0", properties.getProperty("training.weightDecay"));
            assertEquals("7", properties.getProperty("training.seed"));
            assertEquals("0.0", properties.getProperty("training.alignLambda"));
            assertEquals("4", properties.getProperty("training.baseClasses"));
            assertEquals("16", properties.getProperty("training.samples"));

            NDArray probe = deterministicImages(manager);
            float[] expected;
            try (NDArray features = trainer.embedder().embed(probe, false)) {
                expected = features.toFloatArray();
            }

            SimpleConvEmbedder loaded = (SimpleConvEmbedder) new ModelIO().load(directory);
            try (NDArray loadedFeatures = loaded.embed(probe, false)) {
                assertEquals(32, loadedFeatures.getShape().get(1));
                assertArrayEquals(expected, loadedFeatures.toFloatArray(), 1e-4f,
                        "loaded model must reproduce the trained features");
            } finally {
                loaded.close();
            }
        }
    }

    @Test
    void alignedTrainingRunsBackwardAndPersistsLambda(@TempDir Path directory) {
        try (SyntheticDataset dataset = new SyntheticDataset(16, 4);
             NDManager manager = NDManager.newBaseManager();
             BasePretrainer trainer = new BasePretrainer(
                     new SimpleConvEmbedder(16), 8, 0.05f, 0.9f, 0.0f, 7L, 0)) {
            trainer.trainAndSave(dataset, 1, directory, 0.1);
            assertEquals(0.1, new ModelIO().trainingAlignLambda(directory), 1e-12);

            SimpleConvEmbedder loaded = (SimpleConvEmbedder) new ModelIO().load(directory);
            try (NDArray features = loaded.embed(deterministicImages(manager), false)) {
                for (float value : features.toFloatArray()) {
                    assertTrue(Float.isFinite(value), "aligned training must keep finite features");
                }
            } finally {
                loaded.close();
            }
        }
    }

    @Test
    void featureCacheCopiesRowsAndRejectsMisses() {
        try (NDManager manager = NDManager.newBaseManager();
             FeatureCache cache = new FeatureCache()) {
            NDArray features = manager.create(new float[][]{{1.0f, 2.0f}, {3.0f, 4.0f}});
            cache.put(new int[]{5, 7}, features);

            try (NDArray cached = cache.get(new int[]{5, 7})) {
                assertArrayEquals(new float[]{1.0f, 2.0f, 3.0f, 4.0f}, cached.toFloatArray(), 0.0f);
            }
            try (NDArray single = cache.get(new int[]{7})) {
                assertArrayEquals(new float[]{3.0f, 4.0f}, single.toFloatArray(), 0.0f);
            }
            assertThrows(IllegalArgumentException.class, () -> cache.get(new int[]{5, 9}));
        }
    }

    private static NDArray deterministicImages(NDManager manager) {
        int size = 2 * 3 * ResNet12Embedder.IMAGE_SIZE * ResNet12Embedder.IMAGE_SIZE;
        float[] values = new float[size];
        Random random = new Random(99L);
        for (int i = 0; i < values.length; i++) {
            values[i] = random.nextFloat();
        }
        return manager.create(values,
                new Shape(2, 3, ResNet12Embedder.IMAGE_SIZE, ResNet12Embedder.IMAGE_SIZE));
    }

    /** 合成数据集：图像取值 [0,1]，标签循环分配到 numClasses 个类别。 */
    private static final class SyntheticDataset implements Dataset, AutoCloseable {
        private final int[] labels;
        private final int numClasses;
        private final NDManager manager = NDManager.newBaseManager();

        SyntheticDataset(int samples, int baseClasses) {
            // 模拟 CUB：全局 ID 非连续且 numClasses 大于当前 base split 的类别数。
            this.numClasses = 200;
            this.labels = new int[samples];
            for (int i = 0; i < samples; i++) {
                labels[i] = 1 + (i % baseClasses) * 3;
            }
        }

        @Override
        public Batch load(int[] indices) {
            NDArray images = manager.randomUniform(0.0f, 1.0f,
                    new Shape(indices.length, 3,
                            ResNet12Embedder.IMAGE_SIZE, ResNet12Embedder.IMAGE_SIZE));
            int[] batchLabels = new int[indices.length];
            for (int i = 0; i < indices.length; i++) {
                batchLabels[i] = labels[indices[i]];
            }
            return new Batch(images, batchLabels);
        }

        @Override
        public int[] labels() {
            return labels.clone();
        }

        @Override
        public int numClasses() {
            return numClasses;
        }

        @Override
        public void close() {
            manager.close();
        }
    }
}
