package fdcp.eval;

/**
 * 结果统计。
 *
 * <p>准确率一律使用 0..1。置信区间按 episode 准确率序列计算，采用 95% 正态近似
 * （z = 1.96，样本标准差），与报告中的统计口径保持一致。</p>
 */
public final class Metrics {

    private static final double Z95 = 1.96;

    private Metrics() {
    }

    public static double mean(double[] values) {
        requireValues(values);
        double sum = 0.0;
        for (double value : values) {
            sum += value;
        }
        return sum / values.length;
    }

    /** 样本标准差（分母 n-1）；只有一个样本时返回 0。 */
    public static double stdDev(double[] values) {
        requireValues(values);
        if (values.length == 1) {
            return 0.0;
        }
        double mean = mean(values);
        double sum = 0.0;
        for (double value : values) {
            double diff = value - mean;
            sum += diff * diff;
        }
        return Math.sqrt(sum / (values.length - 1));
    }

    /** 95% 置信区间的半宽；只有一个样本时为 0。 */
    public static double ci95HalfWidth(double[] values) {
        requireValues(values);
        if (values.length == 1) {
            return 0.0;
        }
        return Z95 * stdDev(values) / Math.sqrt(values.length);
    }

    /** 返回 {下界, 上界}。 */
    public static double[] ci95(double[] values) {
        double mean = mean(values);
        double halfWidth = ci95HalfWidth(values);
        return new double[]{mean - halfWidth, mean + halfWidth};
    }

    private static void requireValues(double[] values) {
        if (values == null) {
            throw new IllegalArgumentException("values must not be null");
        }
        if (values.length == 0) {
            throw new IllegalArgumentException("values must not be empty");
        }
    }
}
