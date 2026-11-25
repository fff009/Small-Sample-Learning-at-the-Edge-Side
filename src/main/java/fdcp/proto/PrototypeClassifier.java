package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 成员 4：按最近原型输出 episode 内类别编号。 */
public final class PrototypeClassifier {
    public int[] predict(NDArray zq, NDArray prototypes) {
        // 使用默认 scale = 10.0 计算距离
        NDArray logits = Prototypes.logits(zq, prototypes, 10.0);
        // 最大的 logits 对应最小距离，即最近的原型
        NDArray preds = logits.argMax(1);
        return preds.toIntArray();
    }

}