package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 成员 4：高置信 query 的带门控、动量原型更新。 */
public final class AdaptivePrototypeUpdater {
    private final int nIter;
    private final double alpha;
    private final double tau;

    public AdaptivePrototypeUpdater(int nIter, double alpha, double tau) {
        this.nIter = nIter;
        this.alpha = alpha;
        this.tau = tau;
    }

    public NDArray update(NDArray prototypes, NDArray zq) {
        if (nIter == 0) {
            return prototypes;
        }
        throw new UnsupportedOperationException("TODO: confidence-gated prototype adaptation");
    }
}
