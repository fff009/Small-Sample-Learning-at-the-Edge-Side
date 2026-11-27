package fdcp.model;

import ai.djl.Device;
import ai.djl.MalformedModelException;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.Block;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import java.util.Properties;

/**
 * 成员 2：模型参数的保存和加载。
 *
 * <p>每个模型目录包含：
 * <ul>
 *   <li>{@code params.bin}：backbone 参数，由 DJL {@code Block.saveParameters} 写出；</li>
 *   <li>{@code model.properties}：模型类型、特征维度和预处理参数
 *       （裁剪方式、图像尺寸、mean/std）。</li>
 * </ul>
 * {@link #load} 返回的 Embedder 持有独立 NDManager，调用方用完后需关闭。
 */
public final class ModelIO {
    private static final String PARAMS_FILE = "params.bin";
    private static final String CONFIG_FILE = "model.properties";
    private static final String FORMAT_VERSION = "1";

    public void save(Embedder model, Path directory) {
        save(model, directory, 0.0);
    }

    /** 保存模型，并记录训练阶段实际使用的 alignLambda，防止误用未对齐模型做消融。 */
    public void save(Embedder model, Path directory, double alignLambda) {
        if (!Double.isFinite(alignLambda) || alignLambda < 0.0) {
            throw new IllegalArgumentException("alignLambda must be finite and non-negative");
        }
        save(model, directory, Map.of("training.alignLambda", Double.toString(alignLambda)));
    }

    /** 由 BasePretrainer 提供本次实际训练配置；不新增公共配置类型。 */
    void save(Embedder model, Path directory, Map<String, String> trainingProperties) {
        Block block = blockOf(model);
        if (!block.isInitialized()) {
            throw new IllegalStateException(
                    "cannot save an uninitialized model; train it or load it first");
        }
        try {
            Files.createDirectories(directory);
            try (DataOutputStream out = new DataOutputStream(
                    new BufferedOutputStream(Files.newOutputStream(directory.resolve(PARAMS_FILE))))) {
                block.saveParameters(out);
            }
            Properties properties = new Properties();
            properties.setProperty("model.formatVersion", FORMAT_VERSION);
            properties.setProperty("model.type", modelTypeOf(model));
            properties.setProperty("model.featureDim", Integer.toString(model.dim()));
            properties.setProperty("preprocess.resizeMode", resizeModeOf(model));
            properties.setProperty("preprocess.imageSize", Integer.toString(imageSizeOf(model)));
            properties.setProperty("preprocess.mean", joinFloats(meanOf(model)));
            properties.setProperty("preprocess.std", joinFloats(stdOf(model)));
            trainingProperties.forEach(properties::setProperty);
            try (OutputStream out = Files.newOutputStream(directory.resolve(CONFIG_FILE))) {
                properties.store(out, "FDCP CUB model, training and preprocessing configuration");
            }
        } catch (IOException e) {
            throw new UncheckedIOException("failed to save model to " + directory, e);
        }
    }

    public Embedder load(Path directory) {
        Properties properties = readProperties(directory);
        if (!FORMAT_VERSION.equals(properties.getProperty("model.formatVersion"))) {
            throw new IllegalArgumentException("unsupported model format in " + directory);
        }
        String modelType = properties.getProperty("model.type");
        int featureDim = Integer.parseInt(required(properties, "model.featureDim"));
        int imageSize = Integer.parseInt(required(properties, "preprocess.imageSize"));
        float[] mean = parseFloats(required(properties, "preprocess.mean"));
        float[] std = parseFloats(required(properties, "preprocess.std"));
        required(properties, "preprocess.resizeMode");

        NDManager manager = NDManager.newBaseManager(Device.cpu());
        try {
            Embedder embedder = switch (modelType == null ? "" : modelType) {
                case "resnet12" -> new ResNet12Embedder(mean, std);
                case "simpleconv" -> new SimpleConvEmbedder(featureDim, mean, std);
                default -> throw new IllegalArgumentException(
                        "unknown model.type '" + modelType + "' in " + directory);
            };
            Block block = blockOf(embedder);
            block.initialize(manager, DataType.FLOAT32, new Shape(1, 3, imageSize, imageSize));
            try (DataInputStream in = new DataInputStream(
                    new BufferedInputStream(Files.newInputStream(directory.resolve(PARAMS_FILE))))) {
                block.loadParameters(manager, in);
            }
            attachManager(embedder, manager);
            return embedder;
        } catch (IOException | MalformedModelException e) {
            manager.close();
            throw new IllegalStateException("failed to load model from " + directory, e);
        } catch (RuntimeException e) {
            manager.close();
            throw e;
        }
    }

    /** 读取模型训练时的 alignLambda；兼容早期未记录该字段的模型，默认返回 0。 */
    public double trainingAlignLambda(Path directory) {
        String value = readProperties(directory).getProperty("training.alignLambda", "0.0");
        return Double.parseDouble(value);
    }

    private static Properties readProperties(Path directory) {
        Path config = directory.resolve(CONFIG_FILE);
        if (!Files.isRegularFile(config)) {
            throw new IllegalArgumentException("missing " + CONFIG_FILE + " in " + directory);
        }
        Properties properties = new Properties();
        try (InputStream in = Files.newInputStream(config)) {
            properties.load(in);
        } catch (IOException e) {
            throw new UncheckedIOException("failed to read " + config, e);
        }
        return properties;
    }

    private static Block blockOf(Embedder model) {
        if (model instanceof ResNet12Embedder resNet12) {
            return resNet12.block();
        }
        if (model instanceof SimpleConvEmbedder simpleConv) {
            return simpleConv.block();
        }
        throw new IllegalArgumentException(
                "ModelIO only supports ResNet12Embedder or SimpleConvEmbedder, got "
                        + (model == null ? "null" : model.getClass().getName()));
    }

    private static String modelTypeOf(Embedder model) {
        if (model instanceof ResNet12Embedder resNet12) {
            return resNet12.modelType();
        }
        if (model instanceof SimpleConvEmbedder simpleConv) {
            return simpleConv.modelType();
        }
        throw new IllegalArgumentException("unsupported embedder: " + model.getClass().getName());
    }

    private static String resizeModeOf(Embedder model) {
        if (model instanceof ResNet12Embedder) {
            return ResNet12Embedder.RESIZE_MODE;
        }
        if (model instanceof SimpleConvEmbedder) {
            return SimpleConvEmbedder.RESIZE_MODE;
        }
        throw new IllegalArgumentException("unsupported embedder: " + model.getClass().getName());
    }

    private static int imageSizeOf(Embedder model) {
        if (model instanceof ResNet12Embedder) {
            return ResNet12Embedder.IMAGE_SIZE;
        }
        if (model instanceof SimpleConvEmbedder) {
            return SimpleConvEmbedder.IMAGE_SIZE;
        }
        throw new IllegalArgumentException("unsupported embedder: " + model.getClass().getName());
    }

    private static float[] meanOf(Embedder model) {
        if (model instanceof ResNet12Embedder resNet12) {
            return resNet12.mean();
        }
        if (model instanceof SimpleConvEmbedder simpleConv) {
            return simpleConv.mean();
        }
        throw new IllegalArgumentException("unsupported embedder: " + model.getClass().getName());
    }

    private static float[] stdOf(Embedder model) {
        if (model instanceof ResNet12Embedder resNet12) {
            return resNet12.std();
        }
        if (model instanceof SimpleConvEmbedder simpleConv) {
            return simpleConv.std();
        }
        throw new IllegalArgumentException("unsupported embedder: " + model.getClass().getName());
    }

    private static void attachManager(Embedder model, NDManager manager) {
        if (model instanceof ResNet12Embedder resNet12) {
            resNet12.attachManager(manager);
        } else if (model instanceof SimpleConvEmbedder simpleConv) {
            simpleConv.attachManager(manager);
        } else {
            throw new IllegalArgumentException("unsupported embedder: " + model.getClass().getName());
        }
    }

    private static String required(Properties properties, String key) {
        String value = properties.getProperty(key);
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException("missing model property: " + key);
        }
        return value.trim();
    }

    private static String joinFloats(float[] values) {
        StringBuilder builder = new StringBuilder();
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                builder.append(',');
            }
            builder.append(values[i]);
        }
        return builder.toString();
    }

    private static float[] parseFloats(String value) {
        String[] parts = value.split(",");
        float[] values = new float[parts.length];
        for (int i = 0; i < parts.length; i++) {
            values[i] = Float.parseFloat(parts[i].trim());
        }
        return values;
    }
}
