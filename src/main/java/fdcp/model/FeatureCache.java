package fdcp.model;

import ai.djl.ndarray.NDArray;

/** 成员 2：实现缓存时必须明确 NDArray/NDManager 生命周期。 */
public final class FeatureCache {
    public NDArray get(int[] indices) {
        throw new UnsupportedOperationException("TODO: get cached features");
    }

    public void put(int[] indices, NDArray features) {
        throw new UnsupportedOperationException("TODO: cache features with explicit ownership");
    }

    public boolean contains(int[] indices) {
        throw new UnsupportedOperationException("TODO: check feature cache");
    }
}
