package fdcp.proto;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.NDIndex;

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
        if (nIter == 0) return prototypes;

        NDArray logits = Prototypes.logits(zq, prototypes, 10.0);
        NDArray expLogits = logits.exp();
        NDArray probs = expLogits.div(expLogits.sum(1).expandDims(1));
        NDArray maxProbs = probs.max(new int[]{1});
        NDArray predClasses = probs.argMax(1);
        NDArray updatedPrototypes = prototypes.duplicate();

        int qCount = (int) zq.getShape().get(0);

        try {
            for (int i = 0; i < qCount; i++) {
                float prob = maxProbs.getFloat(i);
                if (prob > tau) {
                    int predClass = predClasses.getInt(i);
                    NDArray queryFeature = zq.get(i);
                    NDArray currentPrototype = updatedPrototypes.get(predClass);

                    NDArray newPrototype = currentPrototype.mul(1.0 - alpha).add(queryFeature.mul(alpha));
                    updatedPrototypes.set(new NDIndex(predClass), newPrototype);

                    newPrototype.close();
                }
            }
        } finally {
            logits.close();
            expLogits.close();
            probs.close();
            maxProbs.close();
            predClasses.close();
        }
        return updatedPrototypes;
    }
}