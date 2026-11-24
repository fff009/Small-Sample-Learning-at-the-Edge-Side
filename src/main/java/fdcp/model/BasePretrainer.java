package fdcp.model;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import ai.djl.nn.Blocks;
import ai.djl.nn.SequentialBlock;
import ai.djl.nn.core.Linear;
import ai.djl.nn.pooling.Pool;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.GradientCollector;
import ai.djl.training.Trainer;
import ai.djl.training.loss.SoftmaxCrossEntropyLoss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import fdcp.data.Batch;
import fdcp.data.Dataset;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Objects;
import java.util.Random;

/**
 * 成员 2：基础类预训练流程。
 *
 * <p>只在 base 物种上训练：backbone 后临时接一个线性分类头做交叉熵训练，
 * 训练结束后丢弃分类头，{@link #embedder()} 保留 backbone 用于 episode 推理。
 * 输入图像由 {@link Dataset} 提供，必须与 embedder 记录的尺寸和归一化约定一致。
 *
 * <p>训练会持有 Model/Trainer 以维持参数生命周期，使用完请调用 {@link #close()}；
 * 若需要保存模型，请在 close 之前调用 {@link #trainAndSave} 或 {@link ModelIO#save}。
 */
public final class BasePretrainer implements AutoCloseable {
    public static final int DEFAULT_BATCH_SIZE = 32;
    public static final float DEFAULT_LEARNING_RATE = 0.1f;
    public static final float DEFAULT_MOMENTUM = 0.9f;
    public static final float DEFAULT_WEIGHT_DECAY = 5e-4f;
    public static final long DEFAULT_SEED = 42L;
    public static final int DEFAULT_LOG_EVERY_N_BATCHES = 20;

    private static final String MODEL_NAME = "fdcp-cub-base";

    private final Embedder embedder;
    private final int batchSize;
    private final float learningRate;
    private final float momentum;
    private final float weightDecay;
    private final long seed;
    private final int logEveryNBatches;
    private Model model;
    private Trainer trainer;

    /** 使用默认超参数。 */
    public BasePretrainer(Embedder embedder) {
        this(embedder, DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE, DEFAULT_MOMENTUM,
                DEFAULT_WEIGHT_DECAY, DEFAULT_SEED, DEFAULT_LOG_EVERY_N_BATCHES);
    }

    public BasePretrainer(Embedder embedder, int batchSize, float learningRate, float momentum,
                          float weightDecay, long seed, int logEveryNBatches) {
        this.embedder = Objects.requireNonNull(embedder, "embedder");
        requireTrainable(embedder);
        if (batchSize < 2) {
            throw new IllegalArgumentException("batchSize must be >= 2 for BatchNorm training");
        }
        if (learningRate <= 0.0f) {
            throw new IllegalArgumentException("learningRate must be positive");
        }
        if (momentum < 0.0f || momentum >= 1.0f) {
            throw new IllegalArgumentException("momentum must be in [0,1)");
        }
        if (weightDecay < 0.0f) {
            throw new IllegalArgumentException("weightDecay must not be negative");
        }
        if (logEveryNBatches < 0) {
            throw new IllegalArgumentException("logEveryNBatches must not be negative");
        }
        this.batchSize = batchSize;
        this.learningRate = learningRate;
        this.momentum = momentum;
        this.weightDecay = weightDecay;
        this.seed = seed;
        this.logEveryNBatches = logEveryNBatches;
    }

    public void train(Dataset trainSet, int epochs) {
        Objects.requireNonNull(trainSet, "trainSet");
        if (epochs <= 0) {
            throw new IllegalArgumentException("epochs must be positive");
        }
        int[] labels = trainSet.labels();
        int numClasses = trainSet.numClasses();
        if (labels.length == 0) {
            throw new IllegalArgumentException("training split is empty");
        }
        if (numClasses <= 1) {
            throw new IllegalArgumentException("base split must contain at least 2 classes");
        }
        int imageSize = imageSizeOf(embedder);

        closeResources();
        model = Model.newInstance(MODEL_NAME);
        model.setBlock(buildTrainableBlock(embedder, numClasses));
        DefaultTrainingConfig trainingConfig =
                new DefaultTrainingConfig(new SoftmaxCrossEntropyLoss())
                        .optOptimizer(Optimizer.sgd()
                                .setLearningRateTracker(Tracker.fixed(learningRate))
                                .optMomentum(momentum)
                                .optWeightDecays(weightDecay)
                                .build());
        trainer = model.newTrainer(trainingConfig);
        trainer.initialize(new Shape(batchSize, 3, imageSize, imageSize));

        Random random = new Random(seed);
        for (int epoch = 1; epoch <= epochs; epoch++) {
            int[] order = shuffledIndices(labels.length, random);
            double epochLoss = 0.0;
            int batches = 0;
            int globalBatch = 0;
            for (int start = 0; start < order.length; start += batchSize) {
                int end = Math.min(start + batchSize, order.length);
                if (end - start < 2) {
                    // BatchNorm 训练模式要求每个通道至少 2 个样本，丢弃末尾的单样本 batch。
                    continue;
                }
                int[] indices = Arrays.copyOfRange(order, start, end);
                double loss = trainBatch(trainSet, labels, numClasses, indices, imageSize);
                epochLoss += loss;
                batches++;
                globalBatch++;
                if (logEveryNBatches > 0 && globalBatch % logEveryNBatches == 0) {
                    System.out.printf("epoch %d/%d batch %d loss %.4f%n",
                            epoch, epochs, globalBatch, loss);
                }
            }
            if (batches == 0) {
                throw new IllegalStateException("no batch with at least 2 samples was trained");
            }
            System.out.printf("epoch %d/%d mean loss %.4f%n", epoch, epochs, epochLoss / batches);
        }
    }

    /** 训练并保存 backbone 参数、模型配置和预处理参数。 */
    public void trainAndSave(Dataset trainSet, int epochs, Path outputDirectory) {
        train(trainSet, epochs);
        new ModelIO().save(embedder, outputDirectory);
    }

    /** 训练后的特征提取器；调用 {@link #close()} 之后参数失效。 */
    public Embedder embedder() {
        return embedder;
    }

    @Override
    public void close() {
        closeResources();
    }

    private double trainBatch(Dataset trainSet, int[] labels, int numClasses,
                              int[] indices, int imageSize) {
        Batch batch = trainSet.load(indices);
        if (batch.images.getShape().dimension() != 4
                || batch.images.getShape().get(1) != 3
                || batch.images.getShape().get(2) != imageSize
                || batch.images.getShape().get(3) != imageSize) {
            batch.images.close();
            throw new IllegalArgumentException("Dataset returned images with shape "
                    + batch.images.getShape() + ", expected [B,3," + imageSize + "," + imageSize + "]");
        }
        int[] groundTruth = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            groundTruth[i] = labels[indices[i]];
        }

        try (NDArray images = batch.images;
             NDArray normalized = normalize(embedder, images, trainer.getManager());
             NDArray labelArray = trainer.getManager().create(groundTruth)) {
            float lossValue;
            // 前向必须在 GradientCollector 内执行，否则 DJL 不会记录计算图。
            try (GradientCollector collector = trainer.newGradientCollector()) {
                NDList output = trainer.forward(new NDList(normalized));
                NDArray logits = output.singletonOrThrow();
                try (NDArray target = labelArray.oneHot(numClasses).toType(DataType.FLOAT32, false);
                     NDArray loss = logits.logSoftmax(1)
                             .mul(target)
                             .sum(new int[]{1})
                             .mean()
                             .neg()) {
                    collector.backward(loss);
                    lossValue = loss.toFloatArray()[0];
                }
            }
            trainer.step();
            return lossValue;
        }
    }

    private static SequentialBlock buildTrainableBlock(Embedder embedder, int numClasses) {
        return new SequentialBlock()
                .add(blockOf(embedder))
                .add(Pool.globalAvgPool2dBlock())
                .add(Blocks.batchFlattenBlock())
                .add(Linear.builder().setUnits(numClasses).build());
    }

    private static void requireTrainable(Embedder embedder) {
        if (!(embedder instanceof ResNet12Embedder) && !(embedder instanceof SimpleConvEmbedder)) {
            throw new IllegalArgumentException(
                    "BasePretrainer requires ResNet12Embedder or SimpleConvEmbedder, got "
                            + embedder.getClass().getName());
        }
    }

    private static Block blockOf(Embedder embedder) {
        if (embedder instanceof ResNet12Embedder resNet12) {
            return resNet12.block();
        }
        if (embedder instanceof SimpleConvEmbedder simpleConv) {
            return simpleConv.block();
        }
        throw new IllegalArgumentException("unsupported embedder: " + embedder.getClass().getName());
    }

    private static NDArray normalize(Embedder embedder, NDArray images, NDManager manager) {
        if (embedder instanceof ResNet12Embedder resNet12) {
            return resNet12.normalize(images, manager);
        }
        if (embedder instanceof SimpleConvEmbedder simpleConv) {
            return simpleConv.normalize(images, manager);
        }
        throw new IllegalArgumentException("unsupported embedder: " + embedder.getClass().getName());
    }

    private static int imageSizeOf(Embedder embedder) {
        if (embedder instanceof ResNet12Embedder) {
            return ResNet12Embedder.IMAGE_SIZE;
        }
        if (embedder instanceof SimpleConvEmbedder) {
            return SimpleConvEmbedder.IMAGE_SIZE;
        }
        throw new IllegalArgumentException("unsupported embedder: " + embedder.getClass().getName());
    }

    private static int[] shuffledIndices(int size, Random random) {
        int[] indices = new int[size];
        for (int i = 0; i < size; i++) {
            indices[i] = i;
        }
        for (int i = size - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }
        return indices;
    }

    private void closeResources() {
        if (trainer != null) {
            trainer.close();
            trainer = null;
        }
        if (model != null) {
            model.close();
            model = null;
        }
    }
}
