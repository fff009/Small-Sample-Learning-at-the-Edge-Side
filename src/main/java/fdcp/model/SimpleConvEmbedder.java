package fdcp.model;

import ai.djl.ndarray.NDArray;

/** 算力不足时使用的简化 CNN，不改变 Embedder 契约。 */
public final class SimpleConvEmbedder implements Embedder {
    private final int dim;

    public SimpleConvEmbedder(int dim) {
        this.dim = dim;
    }

    @Override
    public NDArray embed(NDArray images, boolean training) {
        throw new UnsupportedOperationException("TODO: simplified CNN forward pass");
    }

    @Override
    public int dim() {
        return dim;
    }
}
