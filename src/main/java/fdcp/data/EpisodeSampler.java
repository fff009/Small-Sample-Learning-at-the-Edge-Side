package fdcp.data;

import java.util.Iterator;

/** 成员 1：相同配置和 seed 必须产生完全相同的 episode 序列。 */
public final class EpisodeSampler implements Iterable<Episode> {
    private final int[] labels;
    private final int numClasses;
    private final int nWay;
    private final int kShot;
    private final int qQuery;
    private final int episodes;
    private final long seed;

    public EpisodeSampler(int[] labels, int numClasses, int nWay,
                          int kShot, int qQuery, int episodes, long seed) {
        this.labels = labels;
        this.numClasses = numClasses;
        this.nWay = nWay;
        this.kShot = kShot;
        this.qQuery = qQuery;
        this.episodes = episodes;
        this.seed = seed;
    }

    public int episodeCount() {
        return episodes;
    }

    @Override
    public Iterator<Episode> iterator() {
        throw new UnsupportedOperationException("TODO: reproducible N-way K-shot sampling");
    }
}
