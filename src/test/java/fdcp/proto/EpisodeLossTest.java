package fdcp.proto;

import static org.junit.jupiter.api.Assertions.assertEquals;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import org.junit.jupiter.api.Test;

class EpisodeLossTest {

    @Test
    void alignmentIncludesBothMeanAndVariance() {
        try (NDManager manager = NDManager.newBaseManager();
             NDArray logits = manager.create(new float[][]{{2.0f, 0.0f}, {0.0f, 2.0f}});
             NDArray support = manager.create(new float[][]{{0.0f, 0.0f}, {2.0f, 2.0f}});
             NDArray query = manager.create(new float[][]{{1.0f, 1.0f}, {1.0f, 1.0f}})) {
            EpisodeLoss.LossResult loss = new EpisodeLoss().compute(
                    logits, new int[]{0, 1}, support, query, 1.0);

            assertEquals(2.0, loss.alignment(), 1e-6);
            assertEquals(loss.crossEntropy() + 2.0, loss.total(), 1e-6);
        }
    }
}
