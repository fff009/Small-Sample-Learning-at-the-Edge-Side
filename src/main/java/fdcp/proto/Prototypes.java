package fdcp.proto;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.types.Shape;
import ai.djl.ndarray.NDManager;

/** 成员 4：类别均值原型与欧氏距离 logits。 */
public final class Prototypes {
    private Prototypes() {}

    public static NDArray build(NDArray zs, int[] labels, int nWay) {
        int dim = (int) zs.getShape().get(1);
        float[][] protoData = new float[nWay][dim];

        // 1. 在 Java 内存里累加并求均值
        for (int c = 0; c < nWay; c++) {
            float[] sum = new float[dim];
            int count = 0;

            for (int i = 0; i < labels.length; i++) {
                if (labels[i] == c) {
                    // 直接读取 feature 的每一个 float
                    for (int d = 0; d < dim; d++) {
                        sum[d] += zs.get(i).getFloat(d);
                    }
                    count++;
                }
            }

            // 计算均值
            if (count > 0) {
                for (int d = 0; d < dim; d++) {
                    protoData[c][d] = sum[d] / count;
                }
            }
        }

        // 2. 用 NDManager 直接创建 NDArray 返回
        NDManager manager = zs.getManager();
        return manager.create(protoData);
    }

    public static NDArray logits(NDArray zq, NDArray prototypes, double scale) {
        int qCount = (int) zq.getShape().get(0);
        int nWay = (int) prototypes.getShape().get(0);
        int dim = (int) zq.getShape().get(1);

        float[][] logitsData = new float[qCount][nWay];

        // 1. 在 Java 内存里手动算欧氏距离
        for (int i = 0; i < qCount; i++) {
            for (int c = 0; c < nWay; c++) {
                float distSq = 0.0f;
                for (int d = 0; d < dim; d++) {
                    float diff = zq.get(i).getFloat(d) - prototypes.get(c).getFloat(d);
                    distSq += diff * diff;
                }
                // 取负号并乘以 scale
                logitsData[i][c] = (float) (-distSq * scale);
            }
        }

        // 2. 用 NDManager 直接创建 NDArray 返回
        NDManager manager = zq.getManager();
        return manager.create(logitsData);
    }
}