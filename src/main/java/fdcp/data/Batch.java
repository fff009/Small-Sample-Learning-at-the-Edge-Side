package fdcp.data;

import ai.djl.ndarray.NDArray;
import java.util.Objects;

/** 图像形状为 [B,3,84,84]，标签为 episode 内编号。 */
public final class Batch {
    public final NDArray images;
    public final int[] labels;

    public Batch(NDArray images, int[] labels) {
        this.images = Objects.requireNonNull(images, "images");
        this.labels = Objects.requireNonNull(labels, "labels");
    }
}
