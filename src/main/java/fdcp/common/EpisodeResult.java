package fdcp.common;

/** 单个 query 的预测输出；数组字段按 episode 内类别编号排列。 */
public record EpisodeResult(
        int predictedClass,
        int trueClass,
        double[] probabilities,
        double[] distances,
        double latencyMs,
        boolean transductive
) {
}
