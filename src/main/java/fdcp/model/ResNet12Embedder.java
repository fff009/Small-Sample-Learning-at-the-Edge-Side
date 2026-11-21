package fdcp.model;

import ai.djl.ndarray.NDArray;

/** 成员 2：ResNet12 特征提取器，默认输出 512 维。 */
public final class ResNet12Embedder implements Embedder {
    public static final int FEATURE_DIM = 512;

    @Override
    public NDArray embed(NDArray images, boolean training) {
        throw new UnsupportedOperationException("TODO: ResNet12 forward pass");
    }

    @Override
    public int dim() {
        return FEATURE_DIM;
    }
}
