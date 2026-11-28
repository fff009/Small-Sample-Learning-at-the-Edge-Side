package fdcp.data;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Stream;

/**
 * CUB-200-2011 鸟类图像数据集。
 *
 * <p>期望的目录结构：</p>
 * <pre>
 * root/
 * ├── images/                     # CUB 原始图片
 * ├── classes.txt                 # 全局类别 ID 与名称
 * ├── images.txt                  # 图片 ID 与相对路径
 * └── image_class_labels.txt      # 图片 ID 与全局类别 ID
 * splits/
 * ├── base_classes.txt            # 每行一个类别 ID 或类别名称
 * ├── val_classes.txt
 * └── test_classes.txt
 * </pre>
 *
 * <p>{@link #labels()} 返回每个样本的全局物种 ID（1..200）；{@link #numClasses()} 返回
 * 全局类别总数 200。该数字是类别数量，不是标签上界，因此类别 200 是合法标签。
 * base/val/test 在构造时做类别交集检查，存在泄漏立即失败。</p>
 *
 * <p>生命周期：{@link #load(int[])} 返回 Batch 中的图像数组由调用方关闭；
 * 本类内部持有的 {@link NDManager} 在 {@link #close()} 时释放。</p>
 */
public final class Cub200Dataset implements Dataset, AutoCloseable {

    public static final int DEFAULT_IMAGE_SIZE = 84;

    private static final List<String> SPLIT_NAMES = List.of("base", "val", "test");

    private final Path root;
    private final Path imagesDir;
    private final int imageSize;
    private final String split;
    private final SpeciesCatalog catalog;
    private final int[] labels;
    private final String[] imagePaths;
    private final int[] splitClassIds;
    private NDManager manager;
    private boolean closed;

    public Cub200Dataset(Path root, Path splitsDir, String split, int imageSize) {
        this.root = Objects.requireNonNull(root, "root").toAbsolutePath().normalize();
        Objects.requireNonNull(splitsDir, "splitsDir");
        if (!SPLIT_NAMES.contains(split)) {
            throw new IllegalArgumentException(
                    "split must be one of " + SPLIT_NAMES + " but was " + split);
        }
        if (imageSize <= 0) {
            throw new IllegalArgumentException("imageSize must be positive but was " + imageSize);
        }
        this.split = split;
        this.imageSize = imageSize;
        this.imagesDir = this.root.resolve("images");

        Path classesFile = requireFile(this.root.resolve("classes.txt"));
        Path imagesFile = requireFile(this.root.resolve("images.txt"));
        Path labelsFile = requireFile(this.root.resolve("image_class_labels.txt"));
        if (!Files.isDirectory(imagesDir)) {
            throw new IllegalArgumentException("image directory not found: " + imagesDir);
        }

        this.catalog = SpeciesCatalog.fromClassesFile(classesFile);
        SplitSummary summary = validateSplits(splitsDir, catalog);
        this.splitClassIds = switch (split) {
            case "base" -> toArray(summary.base());
            case "val" -> toArray(summary.val());
            default -> toArray(summary.test());
        };

        Map<Integer, Integer> classByImageId = parseIdPairs(labelsFile, "class id");
        Map<Integer, String> pathByImageId = parseStringPairs(imagesFile, "image path");

        Map<Integer, List<Integer>> imagesByClass = new HashMap<>();
        for (Map.Entry<Integer, String> entry : pathByImageId.entrySet()) {
            int imageId = entry.getKey();
            Integer classId = classByImageId.get(imageId);
            if (classId == null) {
                throw new IllegalArgumentException(
                        "image " + imageId + " (" + entry.getValue()
                                + ") has no entry in " + labelsFile);
            }
            if (!catalog.contains(classId)) {
                throw new IllegalArgumentException(
                        "image " + imageId + " has unknown class id " + classId);
            }
            imagesByClass.computeIfAbsent(classId, key -> new ArrayList<>()).add(imageId);
        }

        List<Integer> orderedLabels = new ArrayList<>();
        List<String> orderedPaths = new ArrayList<>();
        Set<Integer> seenClasses = new HashSet<>();
        for (int classId : splitClassIds) {
            if (!seenClasses.add(classId)) {
                throw new IllegalArgumentException("duplicate class " + classId + " in split " + split);
            }
            List<Integer> imageIds = imagesByClass.get(classId);
            if (imageIds == null || imageIds.isEmpty()) {
                throw new IllegalArgumentException(
                        "class " + classId + " (" + catalog.nameOf(classId)
                                + ") has no image for split " + split);
            }
            imageIds.sort(Comparator.comparing(pathByImageId::get));
            for (int imageId : imageIds) {
                String relative = pathByImageId.get(imageId);
                Path imageFile = imagesDir.resolve(relative);
                if (!Files.isRegularFile(imageFile)) {
                    throw new IllegalArgumentException(
                            "missing image for class " + classId + " (" + catalog.nameOf(classId)
                                    + "): " + imageFile);
                }
                orderedPaths.add(relative);
                orderedLabels.add(classId);
            }
        }

        this.labels = new int[orderedLabels.size()];
        for (int i = 0; i < labels.length; i++) {
            labels[i] = orderedLabels.get(i);
        }
        this.imagePaths = orderedPaths.toArray(new String[0]);
    }

    /** 便捷构造，图像尺寸使用 {@link #DEFAULT_IMAGE_SIZE}。 */
    public Cub200Dataset(Path root, Path splitsDir, String split) {
        this(root, splitsDir, split, DEFAULT_IMAGE_SIZE);
    }

    /**
     * 读取并校验 base/val/test 三个划分文件，要求类别互不重叠。
     *
     * @throws IllegalArgumentException 文件缺失、类别未知、划分为空或存在类别泄漏
     */
    public static SplitSummary validateSplits(Path splitsDir, SpeciesCatalog catalog) {
        Objects.requireNonNull(splitsDir, "splitsDir");
        Objects.requireNonNull(catalog, "catalog");
        Map<String, int[]> splits = new HashMap<>();
        for (String name : SPLIT_NAMES) {
            splits.put(name, readSplit(splitsDir.resolve(name + "_classes.txt"), catalog));
        }
        for (int i = 0; i < SPLIT_NAMES.size(); i++) {
            for (int j = i + 1; j < SPLIT_NAMES.size(); j++) {
                String left = SPLIT_NAMES.get(i);
                String right = SPLIT_NAMES.get(j);
                Set<Integer> overlap = new TreeSet<>();
                for (int id : splits.get(left)) {
                    for (int other : splits.get(right)) {
                        if (id == other) {
                            overlap.add(id);
                        }
                    }
                }
                if (!overlap.isEmpty()) {
                    throw new IllegalArgumentException(
                            "class leakage between " + left + " and " + right + ": "
                                    + describeClasses(overlap, catalog));
                }
            }
        }
        return new SplitSummary(
                toList(splits.get("base")),
                toList(splits.get("val")),
                toList(splits.get("test")));
    }

    /**
     * 读取单个划分文件。每行可以是全局类别 ID，也可以是 {@code classes.txt} 中的类别名称，
     * 空行与 {@code #} 注释会被忽略。
     */
    public static int[] readSplit(Path splitFile, SpeciesCatalog catalog) {
        List<String> lines = readLines(splitFile);
        Set<Integer> ids = new LinkedHashSet<>();
        int lineNo = 0;
        for (String raw : lines) {
            lineNo++;
            String line = SpeciesCatalog.stripComment(raw);
            if (line.isEmpty()) {
                continue;
            }
            int classId = parseClassToken(line, catalog, splitFile, lineNo);
            if (!ids.add(classId)) {
                throw new IllegalArgumentException(
                        "duplicate class " + classId + " at line " + lineNo + " in " + splitFile);
            }
        }
        if (ids.isEmpty()) {
            throw new IllegalArgumentException("split is empty: " + splitFile);
        }
        return ids.stream().mapToInt(Integer::intValue).sorted().toArray();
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
            Path imageFile = imagesDir.resolve(imagePaths[index]);
            samples.add(ImagePreprocessor.read(imageFile, imageSize));
            batchLabels[i] = labels[index];
        }
        NDArray images = ImagePreprocessor.toBatch(manager(), samples, imageSize);
        return new Batch(images, batchLabels);
    }

    /** 返回数据样本对应的原始 CUB 图片，供本地演示接口读取。 */
    public Path imagePath(int index) {
        if (index < 0 || index >= labels.length) {
            throw new IllegalArgumentException(
                    "sample index " + index + " out of range 0.." + (labels.length - 1));
        }
        return imagesDir.resolve(imagePaths[index]).normalize();
    }

    @Override
    public int[] labels() {
        return labels.clone();
    }

    @Override
    public int numClasses() {
        return catalog.size();
    }

    public SpeciesCatalog catalog() {
        return catalog;
    }

    public String split() {
        return split;
    }

    public int[] splitClassIds() {
        return splitClassIds.clone();
    }

    public int imageSize() {
        return imageSize;
    }

    public Path root() {
        return root;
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

    private static int parseClassToken(String token, SpeciesCatalog catalog, Path file, int lineNo) {
        try {
            int id = Integer.parseInt(token);
            if (!catalog.contains(id)) {
                throw new IllegalArgumentException(
                        "unknown class id " + id + " at line " + lineNo + " in " + file);
            }
            return id;
        } catch (NumberFormatException notNumeric) {
            try {
                return catalog.globalIdOf(token);
            } catch (IllegalArgumentException unknownName) {
                throw new IllegalArgumentException(
                        "unknown class '" + token + "' at line " + lineNo + " in " + file, unknownName);
            }
        }
    }

    private static Map<Integer, Integer> parseIdPairs(Path file, String valueName) {
        Map<Integer, Integer> values = new HashMap<>();
        List<String> lines = readLines(file);
        int lineNo = 0;
        for (String raw : lines) {
            lineNo++;
            String line = SpeciesCatalog.stripComment(raw);
            if (line.isEmpty()) {
                continue;
            }
            String[] parts = line.split("\\s+", 2);
            if (parts.length != 2) {
                throw new IllegalArgumentException(
                        "invalid line " + lineNo + " in " + file + ": " + raw);
            }
            int key = parseInt(parts[0], "image id", file, lineNo);
            int value = parseInt(parts[1].trim(), valueName, file, lineNo);
            if (values.put(key, value) != null) {
                throw new IllegalArgumentException(
                        "duplicate image id " + key + " at line " + lineNo + " in " + file);
            }
        }
        return values;
    }

    private static Map<Integer, String> parseStringPairs(Path file, String valueName) {
        Map<Integer, String> values = new HashMap<>();
        List<String> lines = readLines(file);
        int lineNo = 0;
        for (String raw : lines) {
            lineNo++;
            String line = SpeciesCatalog.stripComment(raw);
            if (line.isEmpty()) {
                continue;
            }
            String[] parts = line.split("\\s+", 2);
            if (parts.length != 2 || parts[1].trim().isEmpty()) {
                throw new IllegalArgumentException(
                        "invalid line " + lineNo + " in " + file + ": " + raw);
            }
            int key = parseInt(parts[0], "image id", file, lineNo);
            if (values.put(key, parts[1].trim()) != null) {
                throw new IllegalArgumentException(
                        "duplicate image id " + key + " at line " + lineNo + " in " + file);
            }
        }
        return values;
    }

    private static int parseInt(String token, String field, Path file, int lineNo) {
        try {
            return Integer.parseInt(token);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                    "invalid " + field + " '" + token + "' at line " + lineNo + " in " + file, e);
        }
    }

    private static Path requireFile(Path file) {
        if (!Files.isRegularFile(file)) {
            throw new IllegalArgumentException("required file not found: " + file);
        }
        return file;
    }

    private static List<String> readLines(Path file) {
        try (Stream<String> stream = Files.lines(file, StandardCharsets.UTF_8)) {
            return stream.toList();
        } catch (IOException e) {
            throw new IllegalArgumentException("cannot read " + file + ": " + e.getMessage(), e);
        }
    }

    private static int[] toArray(List<Integer> values) {
        return values.stream().mapToInt(Integer::intValue).toArray();
    }

    private static List<Integer> toList(int[] values) {
        List<Integer> list = new ArrayList<>(values.length);
        for (int value : values) {
            list.add(value);
        }
        return list;
    }

    private static String describeClasses(Set<Integer> ids, SpeciesCatalog catalog) {
        List<String> parts = new ArrayList<>();
        for (int id : ids) {
            parts.add(id + "(" + catalog.nameOf(id) + ")");
        }
        return String.join(", ", parts);
    }

    /** base/val/test 三个划分的类别 ID。 */
    public record SplitSummary(List<Integer> base, List<Integer> val, List<Integer> test) {
        public SplitSummary {
            base = List.copyOf(base);
            val = List.copyOf(val);
            test = List.copyOf(test);
        }
    }
}
