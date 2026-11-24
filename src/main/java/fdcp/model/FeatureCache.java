package fdcp.model;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;

/**
 * 成员 2：特征缓存。
 *
 * <p>缓存内部保存 {@code float[]} 副本，不把外部 NDArray 直接放进缓存，避免
 * NDArray/NDManager 生命周期纠缠。{@link #get} 每次返回新建的 NDArray，调用方拥有并负责关闭。
 * 返回数组创建在缓存自己的 manager 上，关闭缓存后不可再使用。
 */
public final class FeatureCache implements AutoCloseable {
    private final Map<Integer, float[]> rows = new HashMap<>();
    private int dim = -1;
    private NDManager manager;

    public NDArray get(int[] indices) {
        Objects.requireNonNull(indices, "indices");
        if (!contains(indices)) {
            throw new IllegalArgumentException("feature cache miss for some indices");
        }
        float[][] features = new float[indices.length][];
        for (int i = 0; i < indices.length; i++) {
            features[i] = rows.get(indices[i]).clone();
        }
        return manager().create(features);
    }

    public void put(int[] indices, NDArray features) {
        Objects.requireNonNull(indices, "indices");
        Objects.requireNonNull(features, "features");
        if (features.getShape().dimension() != 2) {
            throw new IllegalArgumentException("features must be [N,D], but was " + features.getShape());
        }
        if (features.getShape().get(0) != indices.length) {
            throw new IllegalArgumentException("features row count "
                    + features.getShape().get(0) + " != indices length " + indices.length);
        }
        int featureDim = (int) features.getShape().get(1);
        if (dim == -1) {
            dim = featureDim;
        } else if (dim != featureDim) {
            throw new IllegalArgumentException("feature dim " + featureDim + " != cached dim " + dim);
        }
        float[] flat = features.toFloatArray();
        for (int i = 0; i < indices.length; i++) {
            float[] row = rows.computeIfAbsent(indices[i], ignored -> new float[featureDim]);
            System.arraycopy(flat, i * featureDim, row, 0, featureDim);
        }
    }

    public boolean contains(int[] indices) {
        Objects.requireNonNull(indices, "indices");
        for (int index : indices) {
            if (!rows.containsKey(index)) {
                return false;
            }
        }
        return true;
    }

    public int size() {
        return rows.size();
    }

    public int dim() {
        return dim;
    }

    @Override
    public void close() {
        if (manager != null) {
            manager.close();
            manager = null;
        }
    }

    private NDManager manager() {
        if (manager == null) {
            manager = NDManager.newBaseManager();
        }
        return manager;
    }
}
