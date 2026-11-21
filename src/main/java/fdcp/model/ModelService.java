package fdcp.model;

import ai.djl.ndarray.NDArray;
import java.util.Objects;

/** Web 推理入口；模型只加载一次，不在每次请求时重新构建。 */
public final class ModelService {
    private final Embedder embedder;

    public ModelService(Embedder embedder) {
        this.embedder = Objects.requireNonNull(embedder, "embedder");
    }

    public NDArray embed(NDArray images) {
        return embedder.embed(images, false);
    }

    public int dim() {
        return embedder.dim();
    }
}
