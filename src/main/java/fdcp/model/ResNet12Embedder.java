package fdcp.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Activation;
import ai.djl.nn.Block;
import ai.djl.nn.Blocks;
import ai.djl.nn.ParallelBlock;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.convolutional.Conv2d;
import ai.djl.nn.norm.BatchNorm;
import ai.djl.training.ParameterStore;
import java.util.Objects;

/**
 * 成员 2：ResNet12 特征提取器，默认输出 512 维。
 *
 * <p>结构保持标准 ResNet12：64 通道 stem + 4 个 residual stage（64/128/256/512），
 * 每个 stage 第一个 3×3 卷积 stride=2，shortcut 在通道或分辨率变化时使用 1×1 卷积，
 * 最后做全局平均池化。不额外引入注意力、瓶颈等新模块。
 *
 * <p>输入是 {@code [B,3,84,84]}、取值 {@code [0,1]} 的图像，内部按保存的 mean/std
 * 做逐通道归一化；调用方负责关闭返回的特征。预处理参数由本类持有并交给
 * {@link ModelIO} 写入模型目录，保证训练和推理一致。
 */
public final class ResNet12Embedder implements Embedder, AutoCloseable {
    public static final int FEATURE_DIM = 512;
    public static final int IMAGE_SIZE = 84;
    /** CUB 采用 bounding_boxes.txt 裁剪鸟体后再缩放；实际裁剪由数据模块执行。 */
    public static final String RESIZE_MODE = "BBOX_CROP";

    /**
     * 常用 ImageNet 归一化参数，是迁移用的固定超参数，不是在本数据集上统计得到的值。
     */
    private static final float[] DEFAULT_MEAN = {0.485f, 0.456f, 0.406f};
    private static final float[] DEFAULT_STD = {0.229f, 0.224f, 0.225f};

    private static final int[] STAGE_CHANNELS = {64, 128, 256, 512};

    private final SequentialBlock backbone;
    private final float[] mean;
    private final float[] std;
    private NDManager ownedManager;

    public ResNet12Embedder() {
        this(DEFAULT_MEAN.clone(), DEFAULT_STD.clone());
    }

    public ResNet12Embedder(float[] mean, float[] std) {
        validateChannels(mean, std);
        this.mean = mean.clone();
        this.std = std.clone();
        this.backbone = buildBackbone();
    }

    @Override
    public NDArray embed(NDArray images, boolean training) {
        Objects.requireNonNull(images, "images");
        if (!backbone.isInitialized()) {
            throw new IllegalStateException(
                    "ResNet12Embedder is not initialized; train it or load it first");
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
        return FEATURE_DIM;
    }

    /** backbone 只输出 512×H/32×W/32 特征图，不含分类头。 */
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
        return "resnet12";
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

    /** 加载模型时由 {@link ModelIO} 传入参数所属的 manager，close 时一并释放。 */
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

    private static SequentialBlock buildBackbone() {
        SequentialBlock net = new SequentialBlock();
        net.add(conv(64, 3, 1, 1));
        net.add(batchNorm());
        net.addSingleton(Activation::relu);

        int in = 64;
        for (int out : STAGE_CHANNELS) {
            net.add(residualStage(in, out, 2));
            in = out;
        }
        return net;
    }

    private static SequentialBlock residualStage(int inChannels, int outChannels, int stride) {
        SequentialBlock main = new SequentialBlock()
                .add(conv(outChannels, 3, stride, 1))
                .add(batchNorm())
                .addSingleton(Activation::relu)
                .add(conv(outChannels, 3, 1, 1))
                .add(batchNorm());

        SequentialBlock shortcut = new SequentialBlock();
        if (inChannels != outChannels || stride != 1) {
            shortcut.add(conv(outChannels, 1, stride, 0)).add(batchNorm());
        } else {
            shortcut.add(Blocks.identityBlock());
        }

        ParallelBlock sum = new ParallelBlock(branches -> new NDList(
                branches.get(0).singletonOrThrow().add(branches.get(1).singletonOrThrow())));
        sum.add(main);
        sum.add(shortcut);

        return new SequentialBlock()
                .add(sum)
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
