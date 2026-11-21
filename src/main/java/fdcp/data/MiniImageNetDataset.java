package fdcp.data;

import java.nio.file.Path;

/** 成员 1：实现图像读取、预处理以及类别到样本下标的映射。 */
public final class MiniImageNetDataset implements Dataset {
    private final Path root;
    private final String split;
    private final int imageSize;

    public MiniImageNetDataset(Path root, String split, int imageSize) {
        this.root = root;
        this.split = split;
        this.imageSize = imageSize;
    }

    @Override
    public Batch load(int[] indices) {
        throw new UnsupportedOperationException("TODO: load and preprocess mini-ImageNet images");
    }

    @Override
    public int[] labels() {
        throw new UnsupportedOperationException("TODO: return global sample labels");
    }

    @Override
    public int numClasses() {
        throw new UnsupportedOperationException("TODO: return class count for split " + split);
    }

    public Path root() {
        return root;
    }

    public int imageSize() {
        return imageSize;
    }
}
