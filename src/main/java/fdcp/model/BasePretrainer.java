package fdcp.model;

import ai.djl.Model;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.index.NDIndex;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractBlock;
import ai.djl.nn.Block;
import ai.djl.nn.core.Linear;
import ai.djl.training.DefaultTrainingConfig;
import ai.djl.training.GradientCollector;
import ai.djl.training.ParameterStore;
import ai.djl.training.Trainer;
import ai.djl.training.loss.SoftmaxCrossEntropyLoss;
import ai.djl.training.optimizer.Optimizer;
import ai.djl.training.tracker.Tracker;
import ai.djl.util.PairList;
import fdcp.data.Batch;
import fdcp.data.Dataset;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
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
    private final List<TrainingCurvePoint> trainingCurve = new ArrayList<>();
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
        train(trainSet, epochs, 0.0);
    }

    /**
     * 使用 base 分类交叉熵训练；alignLambda 大于 0 时，追加可反向传播的均值/方差对齐正则。
     */
    public void train(Dataset trainSet, int epochs, double alignLambda) {
        Objects.requireNonNull(trainSet, "trainSet");
        if (epochs <= 0) {
            throw new IllegalArgumentException("epochs must be positive");
        }
        if (!Double.isFinite(alignLambda) || alignLambda < 0.0) {
            throw new IllegalArgumentException("alignLambda must be finite and non-negative");
        }
        int[] labels = trainSet.labels();
        if (labels.length == 0) {
            throw new IllegalArgumentException("training split is empty");
        }
        // Dataset.labels() 可能是 CUB 全局物种 ID（1..200）或其他非连续标签。
        // 分类头只能使用当前 base split 中实际出现的类别，并映射为连续 0..C-1。
        int[] classIds = Arrays.stream(labels).distinct().sorted().toArray();
        int numClasses = classIds.length;
        if (numClasses <= 1) {
            throw new IllegalArgumentException("base split must contain at least 2 classes");
        }
        int imageSize = imageSizeOf(embedder);

        closeResources();
        trainingCurve.clear();
        model = Model.newInstance(MODEL_NAME);
        model.setBlock(new TrainableBlock(blockOf(embedder), numClasses));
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
            int epochCorrect = 0;
            int epochSamples = 0;
            int batches = 0;
            int globalBatch = 0;
            for (int start = 0; start < order.length; start += batchSize) {
                int end = Math.min(start + batchSize, order.length);
                if (end - start < 2) {
                    // BatchNorm 训练模式要求每个通道至少 2 个样本，丢弃末尾的单样本 batch。
                    continue;
                }
                int[] indices = Arrays.copyOfRange(order, start, end);
                BatchMetrics metrics = trainBatch(
                        trainSet, labels, classIds, indices, imageSize, alignLambda);
                epochLoss += metrics.loss();
                epochCorrect += metrics.correct();
                epochSamples += indices.length;
                batches++;
                globalBatch++;
                if (logEveryNBatches > 0 && globalBatch % logEveryNBatches == 0) {
                    System.out.printf("epoch %d/%d batch %d loss %.4f%n",
                            epoch, epochs, globalBatch, metrics.loss());
                }
            }
            if (batches == 0) {
                throw new IllegalStateException("no batch with at least 2 samples was trained");
            }
            double meanLoss = epochLoss / batches;
            double trainAccuracy = epochSamples == 0 ? 0.0 : (double) epochCorrect / epochSamples;
            trainingCurve.add(new TrainingCurvePoint(epoch, meanLoss, trainAccuracy));
            System.out.printf("epoch %d/%d mean loss %.4f train accuracy %.2f%%%n",
                    epoch, epochs, meanLoss, trainAccuracy * 100.0);
        }
    }

    /** 训练并保存 backbone 参数、模型配置和预处理参数。 */
    public void trainAndSave(Dataset trainSet, int epochs, Path outputDirectory) {
        trainAndSave(trainSet, epochs, outputDirectory, 0.0);
    }

    /** 训练并保存模型，同时记录本次实际使用的训练配置和 base 数据规模。 */
    public void trainAndSave(Dataset trainSet, int epochs, Path outputDirectory,
                             double alignLambda) {
        train(trainSet, epochs, alignLambda);
        int[] labels = trainSet.labels();
        Map<String, String> trainingProperties = new LinkedHashMap<>();
        trainingProperties.put("training.epochs", Integer.toString(epochs));
        trainingProperties.put("training.batchSize", Integer.toString(batchSize));
        trainingProperties.put("training.learningRate", Float.toString(learningRate));
        trainingProperties.put("training.momentum", Float.toString(momentum));
        trainingProperties.put("training.weightDecay", Float.toString(weightDecay));
        trainingProperties.put("training.seed", Long.toString(seed));
        trainingProperties.put("training.alignLambda", Double.toString(alignLambda));
        trainingProperties.put("training.baseClasses",
                Integer.toString(Arrays.stream(labels).distinct().toArray().length));
        trainingProperties.put("training.samples", Integer.toString(labels.length));
        new ModelIO().save(embedder, outputDirectory, trainingProperties);
    }

    /** 每轮真实的 base 训练损失和分类准确率，训练准确率为 0..1。 */
    public List<TrainingCurvePoint> trainingCurve() {
        return List.copyOf(trainingCurve);
    }

    /** 训练后的特征提取器；调用 {@link #close()} 之后参数失效。 */
    public Embedder embedder() {
        return embedder;
    }

    @Override
    public void close() {
        closeResources();
    }

    private BatchMetrics trainBatch(Dataset trainSet, int[] labels, int[] classIds,
                                    int[] indices, int imageSize, double alignLambda) {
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
            int globalLabel = labels[indices[i]];
            int classifierLabel = Arrays.binarySearch(classIds, globalLabel);
            if (classifierLabel < 0) {
                batch.images.close();
                throw new IllegalArgumentException("label " + globalLabel + " is outside base classes");
            }
            groundTruth[i] = classifierLabel;
        }

        // 输入和本批计算图统一放入独立的子管理器。step 完成后随管理器一次性释放，
        // 避免数据集/训练器长期管理器持有跨 batch 的 PyTorch 原生资源。
        try (NDManager batchManager = trainer.getManager().newSubManager();
             NDArray datasetImages = batch.images;
             NDArray images = batchManager.create(
                     datasetImages.toFloatArray(), datasetImages.getShape());
             NDArray labelArray = batchManager.create(groundTruth)) {
            float lossValue;
            float[] logitsValues;
            // 前向必须在 GradientCollector 内执行，否则 DJL 不会记录计算图。
            try (GradientCollector collector = trainer.newGradientCollector();
                 NDList output = trainer.forward(new NDList(images))) {
                NDArray logits = output.get(0);
                NDArray embeddings = output.get(1);
                // 每个 DJL 算子都会创建新的本地 NDArray。链式调用产生的中间数组
                // 也必须逐个关闭，否则长训练会持续占用 native memory。
                try (NDArray oneHot = labelArray.oneHot(classIds.length);
                     NDArray target = oneHot.toType(DataType.FLOAT32, false);
                     NDArray logProbabilities = logits.logSoftmax(1);
                     NDArray weighted = logProbabilities.mul(target);
                     NDArray perSampleLoss = weighted.sum(new int[]{1});
                     NDArray meanLoss = perSampleLoss.mean();
                     NDArray classificationLoss = meanLoss.neg()) {
                    if (alignLambda > 0.0) {
                        try (NDArray alignment = distributionAlignment(embeddings);
                             NDArray weightedAlignment = alignment.mul((float) alignLambda);
                             NDArray totalLoss = classificationLoss.add(weightedAlignment)) {
                            collector.backward(totalLoss);
                            lossValue = totalLoss.toFloatArray()[0];
                        }
                    } else {
                        collector.backward(classificationLoss);
                        lossValue = classificationLoss.toFloatArray()[0];
                    }
                }
                logitsValues = logits.toFloatArray();
            }
            trainer.step();
            int correct = 0;
            for (int row = 0; row < groundTruth.length; row++) {
                int predicted = 0;
                for (int c = 1; c < classIds.length; c++) {
                    if (logitsValues[row * classIds.length + c]
                            > logitsValues[row * classIds.length + predicted]) {
                        predicted = c;
                    }
                }
                if (predicted == groundTruth[row]) {
                    correct++;
                }
            }
            return new BatchMetrics(lossValue, correct);
        }
    }

    /**
     * 与 EpisodeLoss 相同的均值/方差对齐项，但完全由 NDArray 运算构成，保留梯度。
     * 奇数 batch 忽略最后一个样本，保证 support/query 数量一致。
     */
    private static NDArray distributionAlignment(NDArray embeddings) {
        int batch = Math.toIntExact(embeddings.getShape().get(0));
        int half = batch / 2;
        int[] batchAxis = {0};
        NDArray support = embeddings.get(new NDIndex("0:" + half));
        NDArray query = embeddings.get(new NDIndex(half + ":" + (2 * half)));
        NDArray meanSupport = support.mean(batchAxis);
        NDArray meanQuery = query.mean(batchAxis);
        NDArray meanDiff = meanSupport.sub(meanQuery);
        NDArray meanTerm = meanDiff.square().sum();
        NDArray centeredSupport = support.sub(meanSupport);
        NDArray centeredQuery = query.sub(meanQuery);
        NDArray varSupport = centeredSupport.square().mean(batchAxis);
        NDArray varQuery = centeredQuery.square().mean(batchAxis);
        NDArray varDiff = varSupport.sub(varQuery);
        NDArray varTerm = varDiff.square().sum();
        // 本批所有中间量由 batchManager 在 backward/step 后统一释放。
        return meanTerm.add(varTerm);
    }

    /** 同一次前向同时返回 base 分类 logits 和全局平均池化后的嵌入。 */
    private static final class TrainableBlock extends AbstractBlock {
        private final Block backbone;
        private final Linear classifier;
        private final int numClasses;

        private TrainableBlock(Block backbone, int numClasses) {
            this.backbone = addChildBlock("backbone", backbone);
            this.classifier = addChildBlock(
                    "classifier", Linear.builder().setUnits(numClasses).build());
            this.numClasses = numClasses;
        }

        @Override
        protected NDList forwardInternal(ParameterStore parameterStore, NDList inputs,
                                         boolean training, PairList<String, Object> params) {
            NDArray featureMap = backbone.forward(parameterStore, inputs, training).singletonOrThrow();
            NDArray pooledHeight = featureMap.mean(new int[]{2});
            NDArray embeddings = pooledHeight.mean(new int[]{2});
            NDArray logits = classifier.forward(
                    parameterStore, new NDList(embeddings), training).singletonOrThrow();
            return new NDList(logits, embeddings);
        }

        @Override
        protected void initializeChildBlocks(NDManager manager, DataType dataType,
                                             Shape... inputShapes) {
            backbone.initialize(manager, dataType, inputShapes);
            Shape embeddingShape = embeddingShape(backbone.getOutputShapes(inputShapes)[0]);
            classifier.initialize(manager, dataType, embeddingShape);
        }

        @Override
        public Shape[] getOutputShapes(Shape[] inputShapes) {
            Shape featureMap = backbone.getOutputShapes(inputShapes)[0];
            Shape embeddingShape = embeddingShape(featureMap);
            return new Shape[]{new Shape(featureMap.get(0), numClasses), embeddingShape};
        }

        private static Shape embeddingShape(Shape featureMap) {
            if (featureMap.dimension() != 4) {
                throw new IllegalArgumentException("backbone must return [B,C,H,W], got " + featureMap);
            }
            return new Shape(featureMap.get(0), featureMap.get(1));
        }
    }

    public record TrainingCurvePoint(int epoch, double trainLoss, double trainAccuracy) {
    }

    private record BatchMetrics(double loss, int correct) {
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
