package fdcp.calibrate;

import ai.djl.ndarray.NDArray;

public interface Calibrator {
    /** 返回 {校准后的 support, 校准后的 query}，两者共用统计量。 */
    NDArray[] calibrate(NDArray zs, NDArray zq);
}
