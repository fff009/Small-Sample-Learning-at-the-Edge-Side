package fdcp.data;

import java.util.Objects;

/**
 * 一个 episode 中 support 和 query 的全局样本下标。
 *
 * <p>support 与 query 均按类别依次排列，因此第 i 个 support 样本的 episode 标签为
 * {@code i / kShot}，第 i 个 query 样本的 episode 标签为 {@code i / qQuery}。
 * 构造函数会复制传入数组，外部修改不会影响 episode。</p>
 */
public record Episode(int[] supportIdx, int[] queryIdx) {

    public Episode {
        supportIdx = copyOf(supportIdx, "supportIdx");
        queryIdx = copyOf(queryIdx, "queryIdx");
    }

    private static int[] copyOf(int[] values, String name) {
        Objects.requireNonNull(values, name);
        return values.clone();
    }

    public int supportCount() {
        return supportIdx.length;
    }

    public int queryCount() {
        return queryIdx.length;
    }

    /** 返回 support 的 episode 内标签 {@code 0..N-1}，要求 support 数量是 kShot 的整数倍。 */
    public int[] supportLabels(int kShot) {
        return sequentialLabels(supportIdx.length, kShot, "kShot");
    }

    /** 返回 query 的 episode 内标签 {@code 0..N-1}，要求 query 数量是 qQuery 的整数倍。 */
    public int[] queryLabels(int qQuery) {
        return sequentialLabels(queryIdx.length, qQuery, "qQuery");
    }

    private static int[] sequentialLabels(int count, int perClass, String name) {
        if (perClass <= 0) {
            throw new IllegalArgumentException(name + " must be positive but was " + perClass);
        }
        if (count % perClass != 0) {
            throw new IllegalArgumentException(
                    "sample count " + count + " is not divisible by " + name + "=" + perClass);
        }
        int[] labels = new int[count];
        for (int i = 0; i < count; i++) {
            labels[i] = i / perClass;
        }
        return labels;
    }

    @Override
    public int[] supportIdx() {
        return supportIdx.clone();
    }

    @Override
    public int[] queryIdx() {
        return queryIdx.clone();
    }
}
