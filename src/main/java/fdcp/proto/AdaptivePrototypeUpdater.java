package fdcp.proto;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;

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

        // 1. 计算 Logits
        NDArray logits = Prototypes.logits(zq, prototypes, 10.0);
        int qCount = (int) zq.getShape().get(0);
        int nWay = (int) prototypes.getShape().get(0);

        // 2. Java 内部计算 Softmax
        float[][] probsData = new float[qCount][nWay];
        int[] predClasses = new int[qCount];
        float[] maxProbs = new float[qCount];

        for (int i = 0; i < qCount; i++) {
            float maxLogit = -Float.MAX_VALUE;
            for (int j = 0; j < nWay; j++) {
                float val = logits.get(i).getFloat(j);
                if (val > maxLogit) maxLogit = val;
            }

            float sumExp = 0.0f;
            float maxProb = -1.0f;
            int bestClass = -1;

            for (int j = 0; j < nWay; j++) {
                probsData[i][j] = (float) Math.exp(logits.get(i).getFloat(j) - maxLogit);
                sumExp += probsData[i][j];
            }

            for (int j = 0; j < nWay; j++) {
                probsData[i][j] /= sumExp;
                if (probsData[i][j] > maxProb) {
                    maxProb = probsData[i][j];
                    bestClass = j;
                }
            }
            maxProbs[i] = maxProb;
            predClasses[i] = bestClass;
        }

        // 3. 获取特征维度 D
        int dim = (int) prototypes.getShape().get(1);

        // 4. 准备一个二维浮点数组，承载更新后的所有原型 [N, D]
        float[][] updatedProtoData = new float[nWay][dim];

        for (int c = 0; c < nWay; c++) {
            NDArray currentProto = prototypes.get(c);
            NDArray sumQueryFeats = null;
            int hitCount = 0;

            for (int i = 0; i < qCount; i++) {
                if (predClasses[i] == c && maxProbs[i] > tau) {
                    NDArray qFeat = zq.get(i);
                    if (sumQueryFeats == null) {
                        sumQueryFeats = qFeat.duplicate();
                    } else {
                        NDArray temp = sumQueryFeats.add(qFeat);
                        sumQueryFeats.close();
                        sumQueryFeats = temp;
                    }
                    hitCount++;
                }
            }

            NDArray targetProto;
            if (hitCount > 0) {
                NDArray meanQuery = sumQueryFeats.div(hitCount);
                targetProto = currentProto.mul(1.0 - alpha).add(meanQuery.mul(alpha));
                meanQuery.close();
                sumQueryFeats.close();
            } else {
                targetProto = currentProto;
            }

            // 把更新后的这个类的原型数据，按位置存进 Java 二维数组
            for (int d = 0; d < dim; d++) {
                updatedProtoData[c][d] = targetProto.getFloat(d);
            }

            // 如果是我们新生成的原型，用完关掉它；如果是原对象就不关（因为外面要返回）
            if (hitCount > 0) {
                targetProto.close();
            }
        }

        logits.close();

        // 5. 用 NDManager 直接从 Java 二维数组生成并返回最终的 NDArray
        NDManager manager = prototypes.getManager();
        return manager.create(updatedProtoData);
    }
}