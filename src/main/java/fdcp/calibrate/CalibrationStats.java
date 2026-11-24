package fdcp.calibrate;

import ai.djl.ndarray.NDArray;

/**
 * 成员 3：校准前后分布差异诊断。
 *
 * <p>度量 support 与 query 在特征分布上的偏移：
 * <ul>
 *   <li>meanShift = ‖μ_s − μ_q‖²（逐维均值差的平方和）；</li>
 *   <li>varianceShift = ‖v_s − v_q‖²（逐维方差差的平方和）；</li>
 *   <li>D_shift = meanShift + varianceShift。</li>
 * </ul>
 * 输入数组不被关闭。
 */
public final class CalibrationStats {

    /** 逐维均值差的平方和。 */
    public double meanShift(NDArray zs, NDArray zq) {
        return squaredDiff(columnMean(zs), columnMean(zq));
    }

    /** 逐维方差差的平方和。 */
    public double varianceShift(NDArray zs, NDArray zq) {
        return squaredDiff(columnVariance(zs), columnVariance(zq));
    }

    /** D_shift = meanShift + varianceShift。 */
    public double distributionShift(NDArray zs, NDArray zq) {
        return meanShift(zs, zq) + varianceShift(zs, zq);
    }

    private static double[] columnMean(NDArray features) {
        long[] shape = features.getShape().getShape();
        int n = (int) shape[0];
        int dim = (int) shape[1];
        float[] data = features.toFloatArray();
        double[] mean = new double[dim];
        if (n == 0) {
            return mean;
        }
        for (int i = 0; i < n; i++) {
            int row = i * dim;
            for (int d = 0; d < dim; d++) {
                mean[d] += data[row + d];
            }
        }
        for (int d = 0; d < dim; d++) {
            mean[d] /= n;
        }
        return mean;
    }

    private static double[] columnVariance(NDArray features) {
        long[] shape = features.getShape().getShape();
        int n = (int) shape[0];
        int dim = (int) shape[1];
        float[] data = features.toFloatArray();
        double[] mean = new double[dim];
        double[] var = new double[dim];
        if (n == 0) {
            return var;
        }
        for (int i = 0; i < n; i++) {
            int row = i * dim;
            for (int d = 0; d < dim; d++) {
                mean[d] += data[row + d];
            }
        }
        for (int d = 0; d < dim; d++) {
            mean[d] /= n;
        }
        for (int i = 0; i < n; i++) {
            int row = i * dim;
            for (int d = 0; d < dim; d++) {
                double diff = data[row + d] - mean[d];
                var[d] += diff * diff;
            }
        }
        for (int d = 0; d < dim; d++) {
            var[d] /= n;
        }
        return var;
    }

    private static double squaredDiff(double[] a, double[] b) {
        double sum = 0.0;
        int dim = Math.min(a.length, b.length);
        for (int d = 0; d < dim; d++) {
            double diff = a[d] - b[d];
            sum += diff * diff;
        }
        return sum;
    }
}
