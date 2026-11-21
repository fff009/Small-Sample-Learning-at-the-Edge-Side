package fdcp.data;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.Shape;
import java.util.Objects;

/**
 * 一个样本批次的图像与标签。
 *
 * <p>图像形状为 {@code [B,3,84,84]}。{@code labels} 是数据集口径的全局标签
 * （CUB 为 1..200 的全局物种 ID），不是 Episode 内的 {@code 0..N-1} 临时标签。
 * Episode 临时标签由 {@link Episode#supportLabels(int)} 和
 * {@link Episode#queryLabels(int)} 生成，Pipeline 不得直接把本字段当作 Episode 标签。</p>
 *
 * <p>生命周期：{@link Dataset#load(int[])} 返回的 {@code images} 由调用方负责关闭；
 * 数据集自身持有的 {@code NDManager} 在数据集关闭时释放。</p>
 */
public final class Batch {
    public final NDArray images;
    public final int[] labels;

    public Batch(NDArray images, int[] labels) {
        this.images = Objects.requireNonNull(images, "images");
        this.labels = Objects.requireNonNull(labels, "labels");

        Shape shape = images.getShape();
        if (shape.dimension() != 4) {
            throw new IllegalArgumentException("images must be [B,3,H,W] but shape is " + shape);
        }
        if (labels.length != shape.get(0)) {
            throw new IllegalArgumentException(
                    "label count " + labels.length + " does not match batch size " + shape.get(0));
        }
    }
}
