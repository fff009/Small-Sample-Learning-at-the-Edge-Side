package fdcp.api;

import fdcp.app.Pipeline;
import fdcp.common.EpisodeResult;
import fdcp.common.RunConfig;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;
import java.util.Objects;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** 成员 3：集成阶段接入 HTTP 框架，当前只固定入口。 */
public final class DemoController {
    private final Pipeline pipeline;
    private final Map<Integer, String> speciesNames;

    /** 无物种目录的构造（目录由成员 1 映射文件接入后补全）。 */
    public DemoController(Pipeline pipeline) {
        this(pipeline, Map.of());
    }

    /** 从 CUB classes.txt 加载全局类别 ID ↔ 物种名目录。 */
    public DemoController(Pipeline pipeline, Path classesFile) throws IOException {
        this(pipeline, loadSpeciesCatalog(classesFile));
    }

    private DemoController(Pipeline pipeline, Map<Integer, String> speciesNames) {
        this.pipeline = Objects.requireNonNull(pipeline, "pipeline");
        this.speciesNames = Map.copyOf(Objects.requireNonNull(speciesNames, "speciesNames"));
    }

    /** POST /api/demo/random-episode：返回本次 episode 的参考物种与待识别物种。 */
    public String randomEpisode(String requestJson) {
        // episode 由成员 1 的采样器在集成阶段提供；接入后在此组装 support/query 视图。
        return notReady("episode 采样尚未接入");
    }

    /** POST /api/demo/predict：返回预测物种、候选概率与原型距离。 */
    public String predict(String requestJson) {
        RunConfig config = parseConfig(requestJson);
        // 集成阶段：成员 1 提供 episode 与全局标签后，调用 pipeline.run(episode, config)，
        // 用 LabelMap 建立局部编号 ↔ 全局 ID 映射，再经 annotate 组装物种名响应。
        return notReady("episode 采样尚未接入，无法执行推理");
    }

    /**
     * 局部编号（0..N-1）↔ 全局类别 ID 双向映射，内嵌为私有内部类，不另建文件。
     * 同一局部编号不得映射到两个不同全局类别。
     */
    private static final class LabelMap {
        private final Map<Integer, Integer> localToGlobal = new HashMap<>();
        private final Map<Integer, Integer> globalToLocal = new HashMap<>();

        LabelMap(int[] localLabels, int[] globalLabels) {
            if (localLabels.length != globalLabels.length) {
                throw new IllegalArgumentException("local/global 标签长度必须一致");
            }
            for (int i = 0; i < localLabels.length; i++) {
                int local = localLabels[i];
                int global = globalLabels[i];
                Integer prev = localToGlobal.putIfAbsent(local, global);
                if (prev != null && prev != global) {
                    throw new IllegalStateException("局部编号 " + local
                            + " 映射到两个不同全局类别: " + prev + ", " + global);
                }
                globalToLocal.putIfAbsent(global, local);
            }
        }

        int globalId(int local) {
            Integer global = localToGlobal.get(local);
            if (global == null) {
                throw new IllegalArgumentException("局部编号不在映射中: " + local);
            }
            return global;
        }

        int localOf(int globalId) {
            return globalToLocal.getOrDefault(globalId, -1);
        }
    }

    /**
     * 把引擎原始结果（episode 内编号）标注为带物种名、全局 ID、候选概率与距离的响应 JSON。
     * 集成阶段由 predict 在拿到 episode 与 LabelMap 后调用。
     */
    private String annotate(EpisodeResult result, LabelMap map, RunConfig config) {
        int predictedLocal = result.predictedClass();
        int trueLocal = result.trueClass();
        int predictedGlobal = map.globalId(predictedLocal);
        int trueGlobal = map.globalId(trueLocal);

        double[] probabilities = result.probabilities();
        double[] distances = result.distances();
        int nWay = probabilities.length;

        StringBuilder candidates = new StringBuilder("[");
        for (int local = 0; local < nWay; local++) {
            int global = map.globalId(local);
            if (local > 0) {
                candidates.append(',');
            }
            double distance = local < distances.length ? distances[local] : Double.NaN;
            candidates.append("{\"globalId\":").append(global)
                    .append(",\"speciesName\":").append(quote(nameById(global)))
                    .append(",\"probability\":").append(number(probabilities[local]))
                    .append(",\"distance\":").append(number(distance))
                    .append('}');
        }
        candidates.append(']');

        return "{"
                + "\"predictedClass\":" + predictedLocal + ","
                + "\"predictedGlobalId\":" + predictedGlobal + ","
                + "\"predictedSpeciesName\":" + quote(nameById(predictedGlobal)) + ","
                + "\"trueClass\":" + trueLocal + ","
                + "\"trueGlobalId\":" + trueGlobal + ","
                + "\"trueSpeciesName\":" + quote(nameById(trueGlobal)) + ","
                + "\"probabilities\":" + doubleArray(probabilities) + ","
                + "\"distances\":" + doubleArray(distances) + ","
                + "\"candidates\":" + candidates + ","
                + "\"latencyMs\":" + number(result.latencyMs()) + ","
                + "\"calibrationEnabled\":" + config.calibrationEnabled() + ","
                + "\"adaptiveEnabled\":" + config.adaptiveEnabled() + ","
                + "\"transductive\":" + result.transductive()
                + "}";
    }

    private String nameById(int globalId) {
        return speciesNames.getOrDefault(globalId, "class-" + globalId);
    }

    private static Map<Integer, String> loadSpeciesCatalog(Path classesFile) throws IOException {
        Map<Integer, String> map = new HashMap<>();
        for (String line : Files.readAllLines(classesFile)) {
            line = line.trim();
            if (line.isEmpty()) {
                continue;
            }
            int sep = line.indexOf(' ');
            if (sep < 0) {
                continue;
            }
            int id = Integer.parseInt(line.substring(0, sep).trim());
            String raw = line.substring(sep + 1).trim();
            map.put(id, prettify(raw));
        }
        return map;
    }

    /** 去掉 CUB 名称序号前缀，下划线转空格并标题化。 */
    private static String prettify(String raw) {
        String noPrefix = raw.replaceFirst("^\\d+\\.", "").replace('_', ' ').trim();
        String[] words = noPrefix.split("\\s+");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < words.length; i++) {
            if (i > 0) {
                sb.append(' ');
            }
            String w = words[i];
            if (!w.isEmpty()) {
                sb.append(Character.toUpperCase(w.charAt(0))).append(w.substring(1));
            }
        }
        return sb.toString();
    }

    private RunConfig parseConfig(String json) {
        return new RunConfig(
                readInt(json, "nWay", 5),
                readInt(json, "kShot", 1),
                readInt(json, "qQuery", 1),
                1,
                (long) readNumber(json, "seed", 42),
                readBoolean(json, "calibrationEnabled", false),
                readNumber(json, "alpha", 0.7),
                readNumber(json, "alignLambda", 0.0),
                readNumber(json, "tau", 0.9),
                readInt(json, "nIter", 0),
                readBoolean(json, "adaptiveEnabled", false));
    }

    private static String notReady(String message) {
        return "{\"error\":\"NOT_READY\",\"message\":\"" + escape(message) + "\"}";
    }

    private static String escape(String value) {
        return value.replace("\\", "\\\\").replace("\"", "\\\"");
    }

    private static String quote(String value) {
        if (value == null) {
            return "null";
        }
        return "\"" + escape(value) + "\"";
    }

    private static String doubleArray(double[] values) {
        StringBuilder sb = new StringBuilder("[");
        if (values != null) {
            for (int i = 0; i < values.length; i++) {
                if (i > 0) {
                    sb.append(',');
                }
                sb.append(number(values[i]));
            }
        }
        return sb.append(']').toString();
    }

    private static String number(double value) {
        if (Double.isNaN(value) || Double.isInfinite(value)) {
            return "0.0";
        }
        return String.format(java.util.Locale.ROOT, "%.6f", value);
    }

    private static double readNumber(String json, String key, double fallback) {
        Matcher m = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)").matcher(json);
        return m.find() ? Double.parseDouble(m.group(1)) : fallback;
    }

    private static int readInt(String json, String key, int fallback) {
        return (int) readNumber(json, key, fallback);
    }

    private static boolean readBoolean(String json, String key, boolean fallback) {
        Matcher m = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*(true|false)").matcher(json);
        return m.find() ? Boolean.parseBoolean(m.group(1)) : fallback;
    }
}
