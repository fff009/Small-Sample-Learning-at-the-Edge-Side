package fdcp.proto;

import ai.djl.ndarray.NDArray;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;

/** 输入已经提取好的特征，允许成员 4 用合成特征独立测试。 */
public interface EpisodeEngine {
    EpisodeResult predict(NDArray zs, int[] ys, NDArray zq, int[] yq, RunConfig config);
}
