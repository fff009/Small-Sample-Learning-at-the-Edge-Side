package fdcp.data;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.stream.Stream;

/**
 * 通用目录式图像数据集，保留 mini-ImageNet 等数据集的读取能力。
 *
 * <p>目录结构约定为 {@code root/<split>/<类别目录>/<图片文件>}，类别按目录名排序后
 * 依次映射为 {@code 0..C-1}。图像预处理与 {@link Cub200Dataset} 共用
 * {@link ImagePreprocessor}，保证训练、评测与推理口径一致。</p>
 *
 * <p>生命周期：{@link #load(int[])} 返回 Batch 中的图像数组由调用方关闭；
 * 本类内部持有的 {@link NDManager} 在 {@link #close()} 时释放。</p>
 */
public final class MiniImageNetDataset implements Dataset, AutoCloseable {

    private static final List<String> IMAGE_EXTENSIONS = List.of("jpg", "jpeg", "png", "bmp");

    private final Path root;
    private final String split;
    private final int imageSize;
    private final int numClasses;
    private final int[] labels;
    private final Path[] imageFiles;
    private NDManager manager;
    private boolean closed;

    public MiniImageNetDataset(Path root, String split, int imageSize) {
        this.root = Objects.requireNonNull(root, "root").toAbsolutePath().normalize();
        this.split = Objects.requireNonNull(split, "split");
        if (imageSize <= 0) {
            throw new IllegalArgumentException("imageSize must be positive but was " + imageSize);
        }
        this.imageSize = imageSize;

        Path splitDir = this.root.resolve(split);
        if (!Files.isDirectory(splitDir)) {
            throw new IllegalArgumentException("split directory not found: " + splitDir);
        }
        List<Path> classDirs;
        try (Stream<Path> stream = Files.list(splitDir)) {
            classDirs = stream.filter(Files::isDirectory)
                    .sorted(Comparator.comparing(path -> path.getFileName().toString()))
                    .toList();
        } catch (IOException e) {
            throw new IllegalArgumentException("cannot list " + splitDir + ": " + e.getMessage(), e);
        }
        if (classDirs.isEmpty()) {
            throw new IllegalArgumentException("no class directory in " + splitDir);
        }
        this.numClasses = classDirs.size();

        List<Integer> labelList = new ArrayList<>();
        List<Path> pathList = new ArrayList<>();
        for (int classIndex = 0; classIndex < classDirs.size(); classIndex++) {
            Path classDir = classDirs.get(classIndex);
            List<Path> files;
            try (Stream<Path> stream = Files.list(classDir)) {
                files = stream.filter(Files::isRegularFile)
                        .filter(MiniImageNetDataset::isImage)
                        .sorted(Comparator.comparing(path -> path.getFileName().toString()))
                        .toList();
            } catch (IOException e) {
                throw new IllegalArgumentException(
                        "cannot list " + classDir + ": " + e.getMessage(), e);
            }
            if (files.isEmpty()) {
                throw new IllegalArgumentException("class directory has no image: " + classDir);
            }
            for (Path file : files) {
                labelList.add(classIndex);
                pathList.add(file);
            }
        }
        this.labels = new int[labelList.size()];
        for (int i = 0; i < labels.length; i++) {
            labels[i] = labelList.get(i);
        }
        this.imageFiles = pathList.toArray(new Path[0]);
    }

    @Override
    public Batch load(int[] indices) {
        Objects.requireNonNull(indices, "indices");
        List<float[]> samples = new ArrayList<>(indices.length);
        int[] batchLabels = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            int index = indices[i];
            if (index < 0 || index >= labels.length) {
                throw new IllegalArgumentException(
                        "sample index " + index + " out of range 0.." + (labels.length - 1));
            }
            samples.add(ImagePreprocessor.read(imageFiles[index], imageSize));
            batchLabels[i] = labels[index];
        }
        NDArray images = ImagePreprocessor.toBatch(manager(), samples, imageSize);
        return new Batch(images, batchLabels);
    }

    @Override
    public int[] labels() {
        return labels.clone();
    }

    @Override
    public int numClasses() {
        return numClasses;
    }

    public Path root() {
        return root;
    }

    public String split() {
        return split;
    }

    public int imageSize() {
        return imageSize;
    }

    /** 单张图片的绝对路径，便于排查坏样本。 */
    public Path imageFile(int index) {
        if (index < 0 || index >= imageFiles.length) {
            throw new IllegalArgumentException(
                    "sample index " + index + " out of range 0.." + (imageFiles.length - 1));
        }
        return imageFiles[index];
    }

    private static boolean isImage(Path path) {
        String name = path.getFileName().toString();
        int dot = name.lastIndexOf('.');
        if (dot < 0) {
            return false;
        }
        return IMAGE_EXTENSIONS.contains(name.substring(dot + 1).toLowerCase());
    }

    private synchronized NDManager manager() {
        if (closed) {
            throw new IllegalStateException("dataset is closed");
        }
        if (manager == null) {
            manager = NDManager.newBaseManager();
        }
        return manager;
    }

    @Override
    public synchronized void close() {
        closed = true;
        if (manager != null) {
            manager.close();
            manager = null;
        }
    }
}
