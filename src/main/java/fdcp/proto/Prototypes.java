package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 成员 4：类别均值原型与欧氏距离 logits。 */
public final class Prototypes {
    private Prototypes() {
    }

    public static NDArray build(NDArray zs, int[] labels, int nWay) {
        throw new UnsupportedOperationException("TODO: build class-mean prototypes");
    }

    public static NDArray logits(NDArray zq, NDArray prototypes, double scale) {
        throw new UnsupportedOperationException("TODO: negative squared Euclidean distance logits");
    }
}
