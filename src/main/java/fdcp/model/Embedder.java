package fdcp.model;

import ai.djl.ndarray.NDArray;

public interface Embedder {
    /** 输入 [B,3,84,84]，输出 [B,dim]；调用方负责关闭返回特征。 */
    NDArray embed(NDArray images, boolean training);

    int dim();
}
