package fdcp.data;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;

/**
 * 统一的图像解码、尺寸调整与归一化实现。
 *
 * <p>预处理规则全组一致：RGB 三通道、固定 {@code size × size}、float32、
 * 使用 ImageNet 的通道均值与标准差做归一化，输出按 {@code [3,size,size]} 的 CHW 顺序排列。
 * 该过程是确定性的，同一图像多次加载得到完全相同的结果。</p>
 */
public final class ImagePreprocessor {

    /** ImageNet RGB 均值，训练、评测和 Web 推理共用。 */
    public static final float[] MEAN_RGB = {0.485f, 0.456f, 0.406f};

    /** ImageNet RGB 标准差，训练、评测和 Web 推理共用。 */
    public static final float[] STD_RGB = {0.229f, 0.224f, 0.225f};

    private ImagePreprocessor() {
    }

    /**
     * 读取图像并转换为归一化后的 CHW 浮点数组。
     *
     * @throws IllegalArgumentException 文件缺失、无法解码或尺寸非法，消息中包含文件路径
     */
    public static float[] read(Path imageFile, int size) {
        if (imageFile == null) {
            throw new IllegalArgumentException("image file must not be null");
        }
        if (!Files.isRegularFile(imageFile)) {
            throw new IllegalArgumentException("image file not found: " + imageFile);
        }
        BufferedImage image;
        try {
            image = ImageIO.read(imageFile.toFile());
        } catch (IOException e) {
            throw new IllegalArgumentException(
                    "cannot decode image " + imageFile + ": " + e.getMessage(), e);
        }
        if (image == null) {
            throw new IllegalArgumentException("unsupported or corrupted image: " + imageFile);
        }
        return normalize(image, size);
    }

    /** 将已解码图像缩放为 {@code size × size} 并做通道归一化，返回 CHW 顺序的 float 数组。 */
    public static float[] normalize(BufferedImage image, int size) {
        if (image == null) {
            throw new IllegalArgumentException("image must not be null");
        }
        if (size <= 0) {
            throw new IllegalArgumentException("image size must be positive but was " + size);
        }
        BufferedImage resized = resize(image, size);
        float[] values = new float[3 * size * size];
        int plane = size * size;
        for (int y = 0; y < size; y++) {
            for (int x = 0; x < size; x++) {
                int rgb = resized.getRGB(x, y);
                int index = y * size + x;
                values[index] = ((rgb >> 16) & 0xFF) / 255f;
                values[plane + index] = ((rgb >> 8) & 0xFF) / 255f;
                values[2 * plane + index] = (rgb & 0xFF) / 255f;
                values[index] = (values[index] - MEAN_RGB[0]) / STD_RGB[0];
                values[plane + index] = (values[plane + index] - MEAN_RGB[1]) / STD_RGB[1];
                values[2 * plane + index] = (values[2 * plane + index] - MEAN_RGB[2]) / STD_RGB[2];
            }
        }
        return values;
    }

    private static BufferedImage resize(BufferedImage source, int size) {
        BufferedImage target = new BufferedImage(size, size, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = target.createGraphics();
        try {
            graphics.setRenderingHint(
                    RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
            graphics.drawImage(source, 0, 0, size, size, null);
        } finally {
            graphics.dispose();
        }
        return target;
    }

    /**
     * 将多个 CHW 样本拼成一个 {@code [B,3,size,size]} 的 float32 {@link NDArray}。
     * 返回数组由调用方负责关闭。
     */
    public static NDArray toBatch(NDManager manager, List<float[]> samples, int size) {
        if (manager == null) {
            throw new IllegalArgumentException("NDManager must not be null");
        }
        int plane = 3 * size * size;
        float[] flat = new float[samples.size() * plane];
        for (int i = 0; i < samples.size(); i++) {
            float[] sample = samples.get(i);
            if (sample.length != plane) {
                throw new IllegalArgumentException(
                        "sample " + i + " has " + sample.length + " values, expected " + plane);
            }
            System.arraycopy(sample, 0, flat, i * plane, plane);
        }
        return manager.create(flat, new Shape(samples.size(), 3, size, size));
    }
}
