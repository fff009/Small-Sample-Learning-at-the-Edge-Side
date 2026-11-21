package fdcp.data;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Random;
import java.util.TreeMap;

/**
 * 可复现的 N-way K-shot Q-query episode 采样器。
 *
 * <p>采样规则：</p>
 * <ul>
 *   <li>类别集合取自 {@code labels} 中出现的全部全局类别，排序后再随机抽取；</li>
 *   <li>每个类别的样本下标同样排序后随机抽取，因此文件系统遍历顺序不影响结果；</li>
 *   <li>第 i 个 episode 使用由 {@code seed} 与 i 共同派生的随机源，相同配置和 seed
 *       必然生成完全相同的 episode 序列；</li>
 *   <li>support 与 query 从同一类别的不同样本中抽取，二者互不重复；</li>
 *   <li>support/query 均按类别依次排列，episode 内标签为 {@code 0..N-1}。</li>
 * </ul>
 *
 * <p>{@code labels} 使用数据集自身的标签口径（CUB 为 1..200 的全局物种 ID），
 * {@code numClasses} 表示类别数量而不是标签上界，因此不要求标签从 0 开始或连续。
 * Episode 内的 {@code 0..N-1} 临时标签由 support/query 的类别顺序决定。</p>
 */
public final class EpisodeSampler implements Iterable<Episode> {

    private final int numClasses;
    private final int nWay;
    private final int kShot;
    private final int qQuery;
    private final int episodes;
    private final long seed;
    private final int[] classes;
    private final Map<Integer, int[]> samplesByClass;

    public EpisodeSampler(int[] labels, int numClasses, int nWay,
                          int kShot, int qQuery, int episodes, long seed) {
        Objects.requireNonNull(labels, "labels");
        if (labels.length == 0) {
            throw new IllegalArgumentException("dataset has no sample");
        }
        if (nWay <= 0 || kShot <= 0 || qQuery <= 0) {
            throw new IllegalArgumentException(
                    "nWay, kShot and qQuery must be positive but were "
                            + nWay + ", " + kShot + ", " + qQuery);
        }
        if (episodes < 0) {
            throw new IllegalArgumentException("episodes must be non-negative but was " + episodes);
        }
        this.numClasses = numClasses;
        this.nWay = nWay;
        this.kShot = kShot;
        this.qQuery = qQuery;
        this.episodes = episodes;
        this.seed = seed;

        Map<Integer, List<Integer>> grouped = new TreeMap<>();
        for (int index = 0; index < labels.length; index++) {
            int label = labels[index];
            if (label < 0) {
                throw new IllegalArgumentException(
                        "label " + label + " at sample " + index + " must be non-negative");
            }
            grouped.computeIfAbsent(label, key -> new ArrayList<>()).add(index);
        }
        this.classes = grouped.keySet().stream().mapToInt(Integer::intValue).toArray();
        if (numClasses > 0 && classes.length > numClasses) {
            throw new IllegalArgumentException(
                    "dataset declares " + numClasses + " classes but labels contain "
                            + classes.length + " distinct values");
        }
        this.samplesByClass = new HashMap<>(classes.length * 2);
        for (Map.Entry<Integer, List<Integer>> entry : grouped.entrySet()) {
            int[] indices = entry.getValue().stream().mapToInt(Integer::intValue).toArray();
            Arrays.sort(indices);
            samplesByClass.put(entry.getKey(), indices);
        }

        if (classes.length < nWay) {
            throw new IllegalArgumentException(
                    "cannot sample " + nWay + "-way episode: only " + classes.length
                            + " classes available");
        }
        int needed = kShot + qQuery;
        for (int classId : classes) {
            int available = samplesByClass.get(classId).length;
            if (available < needed) {
                throw new IllegalArgumentException(
                        "class " + classId + " has " + available + " samples but needs "
                                + needed + " for " + kShot + "-shot and " + qQuery + "-query");
            }
        }
    }

    public int episodeCount() {
        return episodes;
    }

    public int nWay() {
        return nWay;
    }

    public int kShot() {
        return kShot;
    }

    public int qQuery() {
        return qQuery;
    }

    public long seed() {
        return seed;
    }

    /** 生成第 index 个 episode，同一 index 的结果可重复。 */
    public Episode episodeAt(int index) {
        if (index < 0 || index >= episodes) {
            throw new IllegalArgumentException(
                    "episode index " + index + " out of range 0.." + (episodes - 1));
        }
        Random random = new Random(episodeSeed(index));
        int[] classPool = classes.clone();
        shuffle(classPool, random);

        int[] support = new int[nWay * kShot];
        int[] query = new int[nWay * qQuery];
        for (int way = 0; way < nWay; way++) {
            int classId = classPool[way];
            int[] samplePool = samplesByClass.get(classId).clone();
            shuffle(samplePool, random);
            int cursor = 0;
            for (int shot = 0; shot < kShot; shot++) {
                support[way * kShot + shot] = samplePool[cursor++];
            }
            for (int q = 0; q < qQuery; q++) {
                query[way * qQuery + q] = samplePool[cursor++];
            }
        }
        return new Episode(support, query);
    }

    /** 一次性生成全部 episode，便于多组方法复用完全相同的输入。 */
    public List<Episode> episodes() {
        List<Episode> result = new ArrayList<>(episodes);
        for (int i = 0; i < episodes; i++) {
            result.add(episodeAt(i));
        }
        return result;
    }

    @Override
    public Iterator<Episode> iterator() {
        return episodes().iterator();
    }

    private long episodeSeed(int index) {
        long z = seed + 0x9E3779B97F4A7C15L * (index + 1L);
        z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
        z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
        return z ^ (z >>> 31);
    }

    private static void shuffle(int[] values, Random random) {
        for (int i = values.length - 1; i > 0; i--) {
            int j = random.nextInt(i + 1);
            int tmp = values[i];
            values[i] = values[j];
            values[j] = tmp;
        }
    }
}
