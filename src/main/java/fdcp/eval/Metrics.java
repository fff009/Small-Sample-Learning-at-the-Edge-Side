package fdcp.eval;

/** 成员 1：结果统计。 */
public final class Metrics {
    private Metrics() {
    }

    public static double mean(double[] values) {
        throw new UnsupportedOperationException("TODO: arithmetic mean");
    }

    /** 返回 {下界, 上界}。 */
    public static double[] ci95(double[] values) {
        throw new UnsupportedOperationException("TODO: 95 percent confidence interval");
    }
}
