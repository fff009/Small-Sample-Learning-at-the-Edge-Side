package fdcp.app;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import fdcp.calibrate.IdentityCalibrator;
import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import fdcp.data.Batch;
import fdcp.data.Dataset;
import fdcp.data.Episode;
import fdcp.eval.Evaluator;
import fdcp.model.Embedder;
import fdcp.proto.BaselineRunner;
import java.util.List;
import org.junit.jupiter.api.Test;

class PipelineIntegrationTest {

    @Test
    void usesEpisodeLabelsAndReturnsEveryQuery() {
        RunConfig config = RunConfig.baseline(2, 1, 2, 1, 42L);
        try (FeatureDataset dataset = new FeatureDataset()) {
            Pipeline pipeline = new Pipeline(
                    dataset, new ReshapeEmbedder(), new IdentityCalibrator(), new BaselineRunner());
            EvalResult result = new Evaluator("baseline").evaluate(
                    List.of(episode()), pipeline, config, dataset.labels());

            assertEquals(1.0, result.accuracyMean(), 1e-12);
            assertEquals(1, result.episodes());
        }
    }

    @Test
    void adaptiveResultsAreMarkedTransductiveForEveryQuery() {
        RunConfig config = new RunConfig(2, 1, 2, 1, 42L,
                false, 0.5, 0.0, 0.5, 2, true);
        try (FeatureDataset dataset = new FeatureDataset()) {
            Pipeline pipeline = new Pipeline(
                    dataset, new ReshapeEmbedder(), new IdentityCalibrator(), new BaselineRunner());
            Evaluator.Evaluation evaluation = new Evaluator("adaptive").evaluateDetailed(
                    List.of(episode()), pipeline, config, dataset.labels());

            assertEquals(4, evaluation.queries().size());
            assertTrue(evaluation.queries().stream().allMatch(Evaluator.QueryRecord::transductive));
            assertEquals(1.0, evaluation.summary().accuracyMean(), 1e-12);
            assertFalse(pipeline.meanShiftBefore() < 0.0);
            assertEquals(pipeline.meanShiftBefore(), pipeline.meanShiftAfter(), 1e-12);
        }
    }

    private static Episode episode() {
        return new Episode(new int[]{0, 3}, new int[]{1, 2, 4, 5});
    }

    /** 每个样本为二维 one-hot 特征，Batch.labels 故意使用非连续全局 ID。 */
    private static final class FeatureDataset implements Dataset, AutoCloseable {
        private final NDManager manager = NDManager.newBaseManager();
        private final int[] labels = {101, 101, 101, 205, 205, 205};
        private final float[][] features = {
                {1.0f, 0.0f}, {0.9f, 0.1f}, {0.8f, 0.2f},
                {0.0f, 1.0f}, {0.1f, 0.9f}, {0.2f, 0.8f}
        };

        @Override
        public Batch load(int[] indices) {
            float[][] selected = new float[indices.length][2];
            int[] batchLabels = new int[indices.length];
            for (int i = 0; i < indices.length; i++) {
                selected[i] = features[indices[i]].clone();
                batchLabels[i] = labels[indices[i]];
            }
            NDArray images = manager.create(selected).reshape(new Shape(indices.length, 1, 1, 2));
            return new Batch(images, batchLabels);
        }

        @Override
        public int[] labels() {
            return labels.clone();
        }

        @Override
        public int numClasses() {
            return 200;
        }

        @Override
        public void close() {
            manager.close();
        }
    }

    private static final class ReshapeEmbedder implements Embedder {
        @Override
        public NDArray embed(NDArray images, boolean training) {
            return images.reshape(images.getShape().get(0), 2);
        }

        @Override
        public int dim() {
            return 2;
        }
    }
}
