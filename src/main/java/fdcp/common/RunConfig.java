package fdcp.common;

/** 一次小样本运行所需的公共配置。 */
public record RunConfig(
        int nWay,
        int kShot,
        int qQuery,
        int episodes,
        long seed,
        boolean calibrationEnabled,
        double alpha,
        double alignLambda,
        double tau,
        int nIter,
        boolean adaptiveEnabled
) {
    public static RunConfig baseline(int nWay, int kShot, int qQuery, int episodes, long seed) {
        return new RunConfig(nWay, kShot, qQuery, episodes, seed,
                false, 0.7, 0.0, 0.9, 0, false);
    }
}
