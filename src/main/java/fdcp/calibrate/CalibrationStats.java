package fdcp.calibrate;

import ai.djl.ndarray.NDArray;

/** 成员 3：校准前后分布差异诊断。 */
public final class CalibrationStats {
    public double meanShift(NDArray zs, NDArray zq) {
        throw new UnsupportedOperationException("TODO: squared mean difference");
    }

    public double varianceShift(NDArray zs, NDArray zq) {
        throw new UnsupportedOperationException("TODO: squared variance difference");
    }

    public double distributionShift(NDArray zs, NDArray zq) {
        throw new UnsupportedOperationException("TODO: D_shift = mean shift + variance shift");
    }
}
