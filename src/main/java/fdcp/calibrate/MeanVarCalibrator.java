package fdcp.calibrate;

import ai.djl.ndarray.NDArray;

/** 成员 3：均值方差仿射校准，K=1 时使用 base 统计量兜底。 */
public final class MeanVarCalibrator implements Calibrator {
    private final double alpha;
    private final double eps;
    private final NDArray muBase;
    private final NDArray varBase;

    public MeanVarCalibrator(double alpha, double eps, NDArray muBase, NDArray varBase) {
        this.alpha = alpha;
        this.eps = eps;
        this.muBase = muBase;
        this.varBase = varBase;
    }

    @Override
    public NDArray[] calibrate(NDArray zs, NDArray zq) {
        throw new UnsupportedOperationException("TODO: shared mean/variance calibration");
    }
}
