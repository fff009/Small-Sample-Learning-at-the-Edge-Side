package fdcp.proto;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.Shape;

/** 成员 4：类别均值原型与欧氏距离 logits。 */
public final class Prototypes {
    private Prototypes() {}

    public static NDArray build(NDArray zs, int[] labels, int nWay) {
        long dim = zs.getShape().get(1);
        NDList means = new NDList();

        for (int c = 0; c < nWay; c++) {
            NDList classFeats = new NDList();
            for (int i = 0; i < labels.length; i++) {
                if (labels[i] == c) {
                    classFeats.add(zs.get(i));
                }
            }
            // 取平均得到当前类别的原型 [D]
            NDArray mean = NDArray.concat(classFeats.toArray(new NDArray[0]), 0).mean(0);
            means.add(mean);
        }
        // 组装成 [N, D]
        return NDArray.stack(means.toArray(new NDArray[0]), 0);
    }

    public static NDArray logits(NDArray zq, NDArray prototypes, double scale) {
        // zq: [Q, D], prototypes: [N, D]
        NDArray zqExpanded = zq.expandDims(1); // [Q, 1, D]
        NDArray protoExpanded = prototypes.expandDims(0); // [1, N, D]

        NDArray diff = zqExpanded.sub(protoExpanded); // [Q, N, D]
        NDArray distSq = diff.pow(2).sum(new int[]{2}); // [Q, N]

        // 返回负的欧氏距离平方乘以 scale
        return distSq.mul(-scale);
    }
}