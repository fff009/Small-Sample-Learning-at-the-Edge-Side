package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 按最近原型输出 Episode 内类别编号。 */
public final class PrototypeClassifier {
    public int[] predict(NDArray zq, NDArray prototypes) {
        try (NDArray logits = Prototypes.logits(zq, prototypes, 10.0);
             NDArray predictions = logits.argMax(1)) {
            return predictions.toIntArray();
        }
    }
}
