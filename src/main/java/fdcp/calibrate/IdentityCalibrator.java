package fdcp.calibrate;

import ai.djl.ndarray.NDArray;

/** 已实现：不校准，直接返回原数组，调用方仍按原所有权管理。 */
public final class IdentityCalibrator implements Calibrator {
    @Override
    public NDArray[] calibrate(NDArray zs, NDArray zq) {
        return new NDArray[]{zs, zq};
    }
}
