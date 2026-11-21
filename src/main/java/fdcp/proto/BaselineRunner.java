package fdcp.proto;

import ai.djl.ndarray.NDArray;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;

/** 成员 4：无校准、无对齐、无自适应的 ProtoNet Baseline。 */
public final class BaselineRunner implements EpisodeEngine {
    @Override
    public EpisodeResult predict(NDArray zs, int[] ys, NDArray zq, int[] yq, RunConfig config) {
        throw new UnsupportedOperationException("TODO: baseline ProtoNet inference");
    }
}
