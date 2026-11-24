package fdcp.proto;

import ai.djl.ndarray.NDArray;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;

/** 成员 4：无校准、无对齐、无自适应的 ProtoNet Baseline。 */
public final class BaselineRunner implements EpisodeEngine {
    @Override
    public EpisodeResult predict(NDArray zs, int[] ys, NDArray zq, int[] yq, RunConfig config) {
        int nWay = config.nWay();

        // 1. 构建原型 [N, D]
        NDArray prototypes = Prototypes.build(zs, ys, nWay);

        // 2. 算 logits [Q, N]
        NDArray logits = Prototypes.logits(zq, prototypes, 10.0);

        // 3. 算概率 [Q, N]
        NDArray expLogits = logits.exp();
        NDArray probabilities = expLogits.div(expLogits.sum(1).expandDims(1));

        // 4. 预测 [Q]
        NDArray predicted = logits.argMax(1);

        // 5. 距离还原 [Q, N]
        NDArray distances = logits.mul(-1.0 / 10.0);

        // 6. 组装返回结果（这里取 batch 的第一个 Query）
        int predClass = predicted.getInt(0);
        int trueClass = yq.length > 0 ? yq[0] : -1;

        // 取出第 0 个 query 的概率和距离数组
        double[] probs = probabilities.get(0).toDoubleArray();
        double[] dists = distances.get(0).toDoubleArray();

        return new EpisodeResult(predClass, trueClass, probs, dists, 0.0, false);
    }
}