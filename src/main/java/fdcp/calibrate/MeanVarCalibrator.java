package fdcp.calibrate;

import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * 成员 3：均值方差仿射校准，K=1 时使用 base 统计量兜底。
 *
 * <p>校准流程：
 * <ol>
 *   <li>episode support 经验均值 μ_s、经验方差 v_s（逐维）；</li>
 *   <li>与 base 先验混合：μ = α·μ_s + (1-α)·μ_base，v = α·v_s + (1-α)·v_base；
 *       K=1 时 v_s 不可靠，混合后由 base 统计量兜底，避免除零与 NaN/Inf；</li>
 *   <li>对齐到 base 分布：ẑ = (z − μ) / √(v + ε) · √(v_base + ε) + μ_base。</li>
 * </ol>
 * support 与 query 共用同一组 (μ, v)。返回数组由调用方关闭。
 *
 * <p>base 统计量的离线估计、落盘与加载也收敛在本类内，不另建工具类；
 * {@code muBase/varBase} 由装配侧传入的 {@link NDManager} 托管，随其释放。
 */
public final class MeanVarCalibrator implements Calibrator {
    private final double alpha;
    private final double eps;
    private final NDArray muBase;
    private final NDArray varBase;

    public MeanVarCalibrator(double alpha, double eps, NDArray muBase, NDArray varBase) {
        this.alpha = alpha;
        this.eps = eps;
        this.muBase = muBase;
        this.varBase = varBase;
    }

    @Override
    public NDArray[] calibrate(NDArray zs, NDArray zq) {
        int[] axis = {0};

        // episode support 经验均值、方差（逐维）
        NDArray muSupport = zs.mean(axis);
        NDArray residual = zs.sub(muSupport);
        NDArray residualSquare = residual.square();
        NDArray varSupport = residualSquare.mean(axis);
        residualSquare.close();
        residual.close();

        // 与 base 先验混合：μ = α·μ_s + (1-α)·μ_base，v 同理
        NDArray muSupportA = muSupport.mul(alpha);
        NDArray muBaseOne = muBase.mul(1.0 - alpha);
        NDArray mu = muSupportA.add(muBaseOne);
        muSupportA.close();
        muBaseOne.close();

        NDArray varSupportA = varSupport.mul(alpha);
        NDArray varBaseOne = varBase.mul(1.0 - alpha);
        NDArray var = varSupportA.add(varBaseOne);
        varSupportA.close();
        varBaseOne.close();

        // scale = sqrt(v_base + ε) / sqrt(v + ε)
        NDArray baseVarWithEps = varBase.add(eps);
        NDArray baseStd = baseVarWithEps.sqrt();
        baseVarWithEps.close();
        NDArray varWithEps = var.add(eps);
        NDArray varStd = varWithEps.sqrt();
        varWithEps.close();
        NDArray scale = baseStd.div(varStd);
        baseStd.close();
        varStd.close();

        // 对齐到 base 分布：ẑ = (z − μ) / √(v + ε) · √(v_base + ε) + μ_base
        NDArray zsCentered = zs.sub(mu);
        NDArray zsScaled = zsCentered.mul(scale);
        NDArray zsCalibrated = zsScaled.add(muBase);
        zsCentered.close();
        zsScaled.close();

        NDArray zqCentered = zq.sub(mu);
        NDArray zqScaled = zqCentered.mul(scale);
        NDArray zqCalibrated = zqScaled.add(muBase);
        zqCentered.close();
        zqScaled.close();

        muSupport.close();
        varSupport.close();
        mu.close();
        var.close();
        scale.close();

        return new NDArray[]{zsCalibrated, zqCalibrated};
    }

    /**
     * 从 base 集特征估计逐维均值、方差（总体方差，ddof=0）。
     *
     * @param baseFeatures 形状 [N, D] 的 base 特征，方法不关闭该数组
     * @return {@code [0]=mean, [1]=var}，长度均为 D；N=0 时二者全为 0
     */
    public static float[][] estimateBaseStats(NDArray baseFeatures) {
        long[] shape = baseFeatures.getShape().getShape();
        int n = (int) shape[0];
        int dim = (int) shape[1];
        float[] data = baseFeatures.toFloatArray();

        float[] mean = new float[dim];
        float[] var = new float[dim];
        if (n == 0) {
            return new float[][]{mean, var};
        }

        for (int i = 0; i < n; i++) {
            int row = i * dim;
            for (int d = 0; d < dim; d++) {
                mean[d] += data[row + d];
            }
        }
        for (int d = 0; d < dim; d++) {
            mean[d] /= n;
        }
        for (int i = 0; i < n; i++) {
            int row = i * dim;
            for (int d = 0; d < dim; d++) {
                double diff = data[row + d] - mean[d];
                var[d] += (float) (diff * diff);
            }
        }
        for (int d = 0; d < dim; d++) {
            var[d] /= n;
        }
        return new float[][]{mean, var};
    }

    /**
     * 把 base 均值/方差写入 JSON 文件，父目录不存在时自动创建。
     *
     * @param mean 逐维均值，长度 D
     * @param var  逐维方差，长度必须与均值一致
     */
    public static void saveBaseStats(Path file, float[] mean, float[] var) throws IOException {
        if (mean.length != var.length) {
            throw new IllegalArgumentException("mean/var 长度必须一致");
        }
        StringBuilder sb = new StringBuilder();
        sb.append("{\n");
        sb.append("  \"dim\": ").append(mean.length).append(",\n");
        sb.append("  \"mean\": ").append(floatArray(mean)).append(",\n");
        sb.append("  \"var\": ").append(floatArray(var)).append("\n");
        sb.append("}\n");
        Files.createDirectories(file.toAbsolutePath().getParent());
        Files.writeString(file, sb.toString());
    }

    /**
     * 从 JSON 文件加载 base 统计量并构造校准器。
     *
     * <p>返回校准器内的 {@code muBase/varBase} 由传入的 {@code manager} 创建并托管，
     * 生命周期随该管理器释放，调用方不单独关闭这两个数组。
     *
     * @param manager 用于创建 muBase/varBase，数组生命周期随该管理器
     */
    public static MeanVarCalibrator loadBaseStats(Path file, double alpha, double eps,
                                                   NDManager manager) throws IOException {
        String json = Files.readString(file);
        float[] mean = readArray(json, "mean");
        float[] var = readArray(json, "var");
        if (mean.length != var.length) {
            throw new IllegalStateException("统计量文件中 mean/var 长度不一致: "
                    + mean.length + " / " + var.length);
        }
        NDArray muBase = manager.create(mean, new Shape(mean.length));
        NDArray varBase = manager.create(var, new Shape(var.length));
        return new MeanVarCalibrator(alpha, eps, muBase, varBase);
    }

    private static String floatArray(float[] values) {
        StringBuilder sb = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(number(values[i]));
        }
        return sb.append(']').toString();
    }

    private static float[] readArray(String json, String key) {
        Matcher m = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*\\[([^\\]]*)\\]").matcher(json);
        if (!m.find()) {
            throw new IllegalStateException("统计量文件缺少字段: " + key);
        }
        List<Float> out = new ArrayList<>();
        Matcher nums = Pattern.compile("-?\\d+(?:\\.\\d+)?").matcher(m.group(1));
        while (nums.find()) {
            out.add(Float.parseFloat(nums.group()));
        }
        float[] arr = new float[out.size()];
        for (int i = 0; i < arr.length; i++) {
            arr[i] = out.get(i);
        }
        return arr;
    }

    private static String number(float value) {
        if (Float.isNaN(value) || Float.isInfinite(value)) {
            return "0.0";
        }
        return String.format(Locale.ROOT, "%.6f", value);
    }
}
