package fdcp.proto;

import ai.djl.ndarray.NDArray;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;
import java.util.Arrays;

/** 成员 4：无校准、无对齐、无自适应的 ProtoNet Baseline。 */
public final class BaselineRunner implements EpisodeEngine {
    @Override
    public EpisodeResult predict(NDArray zs, int[] ys, NDArray zq, int[] yq, RunConfig config) {
        int nWay = config.nWay();

        // 1. 构建原型 [N, D]
        NDArray prototypes = Prototypes.build(zs, ys, nWay);

        // 2. 算 logits [Q, N]
        NDArray logits = Prototypes.logits(zq, prototypes, 10.0);

        int qCount = (int) zq.getShape().get(0);

        // 3. 取出第一个 Query 的结果 (为了适配契约只返回单个 EpisodeResult)
        // 直接在 Java 层做 Softmax 和 ArgMax 计算，绕开 API 限制
        float maxLogit = -Float.MAX_VALUE;
        for (int j = 0; j < nWay; j++) {
            float val = logits.get(0).getFloat(j);
            if (val > maxLogit) maxLogit = val;
        }

        float sumExp = 0.0f;
        float maxProb = -1.0f;
        int predClass = -1;
        double[] probs = new double[nWay];
        double[] dists = new double[nWay];

        // 先算分母
        for (int j = 0; j < nWay; j++) {
            probs[j] = Math.exp(logits.get(0).getFloat(j) - maxLogit);
            sumExp += probs[j];
        }

        // 再算概率并找最大值
        for (int j = 0; j < nWay; j++) {
            probs[j] /= sumExp;
            if (probs[j] > maxProb) {
                maxProb = (float) probs[j];
                predClass = j;
            }
            // 距离是 logits 除以 -scale (这里是 10.0)
            dists[j] = -logits.get(0).getFloat(j) / 10.0;
        }

        int trueClass = yq.length > 0 ? yq[0] : -1;

        // 清理临时变量
        prototypes.close();
        logits.close();

        return new EpisodeResult(predClass, trueClass, probs, dists, 0.0, false);
    }
}