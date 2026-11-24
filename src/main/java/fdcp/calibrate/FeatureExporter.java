package fdcp.calibrate;

import ai.djl.ndarray.NDArray;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Set;

/**
 * 成员 3：离线 PCA/t-SNE 坐标导出，前端只负责绘图。
 *
 * <p>把高维 support/query/prototype 特征降到二维，导出坐标 JSON；点标签使用全局
 * 类别 ID，物种名称由数据侧映射后展示。特征数组不被关闭。
 *
 * <p>输出结构对齐 {@code contracts/api.md} 的 {@code /api/results/features}：
 * 外层含 {@code method}（baseline/calibrate/calibrate_align/adaptive）、
 * {@code stage}（before/after）与 {@code points}；{@code kind} 只允许
 * {@code support/query/prototype}。
 */
public final class FeatureExporter {

    private static final int PCA_ITERATIONS = 50;
    private static final Set<String> ALLOWED_KINDS = Set.of("support", "query", "prototype");

    /** 导出二维降维坐标到 JSON 文件，默认 method=calibrate、stage=after。 */
    public void export(Path output, NDArray features, int[] labels, String[] kinds) {
        export(output, features, labels, kinds, "calibrate", "after");
    }

    /**
     * 导出二维降维坐标到 JSON 文件。
     *
     * @param method 实验对照方法，对应四组之一
     * @param stage  特征阶段，校准前 {@code before} / 校准后 {@code after}
     */
    public void export(Path output, NDArray features, int[] labels, String[] kinds,
                       String method, String stage) {
        long[] shape = features.getShape().getShape();
        int n = (int) shape[0];
        int dim = (int) shape[1];
        float[] data = features.toFloatArray();
        float[][] x = new float[n][dim];
        for (int i = 0; i < n; i++) {
            System.arraycopy(data, i * dim, x[i], 0, dim);
        }
        validateKinds(kinds, n);
        double[][] coords = pca2d(x);

        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"method\":").append(quote(method)).append(",\n");
        sb.append("  \"stage\":").append(quote(stage)).append(",\n");
        sb.append("  \"points\": [");
        for (int i = 0; i < n; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append("\n    {\"x\":").append(number(coords[i][0]))
                    .append(",\"y\":").append(number(coords[i][1]))
                    .append(",\"kind\":").append(quote(kinds[i]))
                    .append(",\"label\":").append(labels[i])
                    .append('}');
        }
        sb.append("\n  ]\n}\n");

        try {
            Files.createDirectories(output.toAbsolutePath().getParent());
            Files.writeString(output, sb.toString());
        } catch (IOException e) {
            throw new IllegalStateException("写入特征坐标失败: " + output, e);
        }
    }

    private static void validateKinds(String[] kinds, int n) {
        if (kinds == null || kinds.length != n) {
            throw new IllegalArgumentException("kinds 长度必须与特征数一致: " + n);
        }
        for (String kind : kinds) {
            if (!ALLOWED_KINDS.contains(kind)) {
                throw new IllegalArgumentException(
                        "kind 只允许 support/query/prototype，收到: " + kind);
            }
        }
    }

    /** 确定性双主成分投影，输入 [n, D]，输出 [n, 2]。 */
    private static double[][] pca2d(float[][] x) {
        int n = x.length;
        if (n == 0) {
            return new double[0][2];
        }
        int dim = x[0].length;
        double[][] centered = center(x);
        double[] w1 = topComponent(centered, null);
        double[] w2 = topComponent(centered, w1);

        double[][] coords = new double[n][2];
        for (int i = 0; i < n; i++) {
            coords[i][0] = dot(centered[i], w1);
            coords[i][1] = dot(centered[i], w2);
        }
        return coords;
    }

    private static double[][] center(float[][] x) {
        int n = x.length;
        int dim = x[0].length;
        double[][] out = new double[n][dim];
        double[] mean = new double[dim];
        for (float[] row : x) {
            for (int d = 0; d < dim; d++) {
                mean[d] += row[d];
            }
        }
        for (int d = 0; d < dim; d++) {
            mean[d] /= n;
        }
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < dim; d++) {
                out[i][d] = x[i][d] - mean[d];
            }
        }
        return out;
    }

    private static double[] topComponent(double[][] x, double[] exclude) {
        int n = x.length;
        int dim = x[0].length;
        double[] v = new double[dim];
        for (int d = 0; d < dim; d++) {
            v[d] = 1.0 / Math.sqrt(dim);
        }
        for (int it = 0; it < PCA_ITERATIONS; it++) {
            double[] xv = new double[n];
            for (int i = 0; i < n; i++) {
                xv[i] = dot(x[i], v);
            }
            double[] cv = new double[dim];
            for (int i = 0; i < n; i++) {
                double s = xv[i] / n;
                for (int d = 0; d < dim; d++) {
                    cv[d] += s * x[i][d];
                }
            }
            if (exclude != null) {
                double proj = dot(cv, exclude);
                for (int d = 0; d < dim; d++) {
                    cv[d] -= proj * exclude[d];
                }
            }
            v = normalize(cv);
        }
        return v;
    }

    private static double dot(double[] a, double[] b) {
        double s = 0.0;
        for (int i = 0; i < a.length; i++) {
            s += a[i] * b[i];
        }
        return s;
    }

    private static double[] normalize(double[] v) {
        double norm = Math.sqrt(dot(v, v));
        if (norm < 1e-12) {
            double[] unit = new double[v.length];
            unit[0] = 1.0;
            return unit;
        }
        for (int i = 0; i < v.length; i++) {
            v[i] /= norm;
        }
        return v;
    }

    private static String number(double value) {
        if (Double.isNaN(value) || Double.isInfinite(value)) {
            return "0.0";
        }
        return String.format(Locale.ROOT, "%.6f", value);
    }

    private static String quote(String value) {
        if (value == null) {
            return "null";
        }
        return "\"" + value.replace("\\", "\\\\").replace("\"", "\\\"") + "\"";
    }
}
