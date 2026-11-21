package fdcp.calibrate;

import ai.djl.ndarray.NDArray;
import java.nio.file.Path;

/** 成员 3：离线 PCA/t-SNE 坐标导出，前端只负责绘图。 */
public final class FeatureExporter {
    public void export(Path output, NDArray features, int[] labels, String[] kinds) {
        throw new UnsupportedOperationException("TODO: export dimension-reduced feature coordinates");
    }
}
