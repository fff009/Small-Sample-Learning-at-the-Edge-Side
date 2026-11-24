package fdcp.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.convolutional.Conv2d;
import ai.djl.nn.norm.BatchNorm;
import ai.djl.training.ParameterStore;
import java.util.Objects;

/**
 * 成员 2：算力不足时使用的简化 CNN，不改变 {@link Embedder} 契约。
 *
 * <p>3 个 stride=2 的卷积 stage + 1×1 投影到目标维度 + 全局平均池化。
 * 输入输出和预处理约定与 {@link ResNet12Embedder} 完全一致，可直接替换。
 */
public final class SimpleConvEmbedder implements Embedder, AutoCloseable {
    public static final int IMAGE_SIZE = 84;
    public static final String RESIZE_MODE = "BBOX_CROP";

    private static final float[] DEFAULT_MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] DEFAULT_STD = {0.229f, 0.224f, 0.225f};

    private final int dim;
    private final float[] mean;
    private final float[] std;
    private final SequentialBlock backbone;
    private NDManager ownedManager;

    public SimpleConvEmbedder(int dim) {
        this(dim, DEFAULT_MEAN.clone(), DEFAULT_STD.clone());
    }

    public SimpleConvEmbedder(int dim, float[] mean, float[] std) {
        if (dim <= 0) {
            throw new IllegalArgumentException("dim must be positive");
        }
        validateChannels(mean, std);
        this.dim = dim;
        this.mean = mean.clone();
        this.std = std.clone();
        this.backbone = buildBackbone(dim);
    }

    @Override
    public NDArray embed(NDArray images, boolean training) {
        Objects.requireNonNull(images, "images");
        if (!backbone.isInitialized()) {
            throw new IllegalStateException(
                    "SimpleConvEmbedder is not initialized; train it or load it first");
        }
        try (NDManager sub = images.getManager().newSubManager(images.getDevice())) {
            NDArray normalized = normalize(images, sub);
            NDList featureMap = backbone.forward(
                    new ParameterStore(sub, training), new NDList(normalized), training);
            try (NDList ignored = featureMap) {
                // DJL 的 NDArray.mean 一次只支持一个轴，这里分两次做全局平均池化。
                NDArray pooled = featureMap.singletonOrThrow()
                        .mean(new int[]{2})
                        .mean(new int[]{2});
                return images.getManager().create(pooled.toFloatArray(), pooled.getShape());
            }
        }
    }

    @Override
    public int dim() {
        return dim;
    }

    public Block block() {
        return backbone;
    }

    public int imageSize() {
        return IMAGE_SIZE;
    }

    public String resizeMode() {
        return RESIZE_MODE;
    }

    public float[] mean() {
        return mean.clone();
    }

    public float[] std() {
        return std.clone();
    }

    public String modelType() {
        return "simpleconv";
    }

    /** 按保存的 mean/std 对 {@code [B,3,H,W]} 图像归一化，返回数组由调用方关闭。 */
    NDArray normalize(NDArray images, NDManager manager) {
        if (images.getShape().dimension() != 4 || images.getShape().get(1) != 3) {
            throw new IllegalArgumentException(
                    "images must be [B,3,H,W], but was " + images.getShape());
        }
        try (NDArray mu = manager.create(mean).reshape(1, 3, 1, 1);
             NDArray sigma = manager.create(std).reshape(1, 3, 1, 1)) {
            return images.toType(DataType.FLOAT32, false).sub(mu).div(sigma);
        }
    }

    public void attachManager(NDManager manager) {
        this.ownedManager = manager;
    }

    @Override
    public void close() {
        if (ownedManager != null) {
            ownedManager.close();
            ownedManager = null;
        }
    }

    private static void validateChannels(float[] mean, float[] std) {
        if (mean == null || mean.length != 3 || std == null || std.length != 3) {
            throw new IllegalArgumentException("mean/std must contain 3 channel values");
        }
        for (float value : std) {
            if (value == 0.0f) {
                throw new IllegalArgumentException("std must not contain 0");
            }
        }
    }

    private static SequentialBlock buildBackbone(int dim) {
        return new SequentialBlock()
                .add(conv(32, 3, 2, 1))
                .add(batchNorm())
                .addSingleton(Activation::relu)
                .add(conv(64, 3, 2, 1))
                .add(batchNorm())
                .addSingleton(Activation::relu)
                .add(conv(128, 3, 2, 1))
                .add(batchNorm())
                .addSingleton(Activation::relu)
                .add(conv(dim, 3, 1, 1))
                .add(batchNorm())
                .addSingleton(Activation::relu);
    }

    private static Conv2d conv(int filters, int kernel, int stride, int padding) {
        return Conv2d.builder()
                .setKernelShape(new Shape(kernel, kernel))
                .optStride(new Shape(stride, stride))
                .optPadding(new Shape(padding, padding))
                .setFilters(filters)
                .optBias(false)
                .build();
    }

    private static BatchNorm batchNorm() {
        return BatchNorm.builder()
                .optAxis(1)
                .optEpsilon(1e-5f)
                .optMomentum(0.9f)
                .build();
    }
}
