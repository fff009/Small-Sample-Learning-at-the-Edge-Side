package fdcp.eval;

import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * 实验结果导出。
 *
 * <p>输出均使用 UTF-8，程序生成、程序可重新读取；字段与 {@code contracts/api.md}
 * 中的 {@code method/shot/seed/episodes/accuracyMean/accuracyCi95/shiftBefore/shiftAfter}
 * 保持一致。mock 结果只能通过 {@code mocks/} 提供，本类写出的前端 summary 固定标记
 * {@code "mock": false}，避免 mock 数字进入真实报告。</p>
 */
public final class ResultWriter {

    private static final String CSV_HEADER =
            "method,shot,seed,episodes,accuracyMean,accuracyCi95,shiftBefore,shiftAfter";

    public void writeJsonl(Path output, List<EvalResult> results) {
        Objects.requireNonNull(results, "results");
        StringBuilder builder = new StringBuilder();
        for (EvalResult result : results) {
            builder.append(toJson(result)).append('\n');
        }
        write(output, builder.toString());
    }

    /** 读取 {@link #writeJsonl(Path, List)} 生成的 JSONL，用于结果复核。 */
    public List<EvalResult> readJsonl(Path input) {
        Objects.requireNonNull(input, "input");
        List<String> lines;
        try {
            lines = Files.readAllLines(input, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException("cannot read " + input, e);
        }
        List<EvalResult> results = new ArrayList<>();
        int lineNo = 0;
        for (String line : lines) {
            lineNo++;
            if (line.isBlank()) {
                continue;
            }
            Map<String, String> fields = parseFlatObject(line, lineNo);
            results.add(new EvalResult(
                    requiredString(fields, "method", lineNo),
                    requiredInt(fields, "shot", lineNo),
                    requiredLong(fields, "seed", lineNo),
                    requiredInt(fields, "episodes", lineNo),
                    requiredDouble(fields, "accuracyMean", lineNo),
                    requiredDouble(fields, "accuracyCi95", lineNo),
                    requiredDouble(fields, "shiftBefore", lineNo),
                    requiredDouble(fields, "shiftAfter", lineNo)));
        }
        return results;
    }

    public void writeCsv(Path output, List<EvalResult> results) {
        Objects.requireNonNull(results, "results");
        StringBuilder builder = new StringBuilder();
        builder.append(CSV_HEADER).append('\n');
        for (EvalResult result : results) {
            builder.append(csv(result.method())).append(',')
                    .append(result.shot()).append(',')
                    .append(result.seed()).append(',')
                    .append(result.episodes()).append(',')
                    .append(number(result.accuracyMean())).append(',')
                    .append(number(result.accuracyCi95())).append(',')
                    .append(number(result.shiftBefore())).append(',')
                    .append(number(result.shiftAfter())).append('\n');
        }
        write(output, builder.toString());
    }

    public void writeMarkdownTable(Path output, List<EvalResult> results) {
        Objects.requireNonNull(results, "results");
        StringBuilder builder = new StringBuilder();
        builder.append("| 方法 | shot | seed | Episodes | 准确率 | 95% CI | D_shift(前) | D_shift(后) |\n");
        builder.append("|---|---:|---:|---:|---:|---:|---:|---:|\n");
        for (EvalResult result : results) {
            builder.append("| ").append(markdown(result.method()))
                    .append(" | ").append(result.shot())
                    .append(" | ").append(result.seed())
                    .append(" | ").append(result.episodes())
                    .append(" | ").append(percent(result.accuracyMean()))
                    .append(" | ±").append(percent(result.accuracyCi95()))
                    .append(" | ").append(decimal(result.shiftBefore()))
                    .append(" | ").append(decimal(result.shiftAfter()))
                    .append(" |\n");
        }
        write(output, builder.toString());
    }

    /**
     * 写出前端 {@code /api/results/summary} 所需的 JSON。
     * 结构为 {@code {"mock":false,"results":[...]}}，与 {@code mocks/summary.json} 字段一致，
     * 但明确标记为非 mock 的真实结果。
     */
    public void writeFrontendSummary(Path output, List<EvalResult> results) {
        Objects.requireNonNull(results, "results");
        StringBuilder builder = new StringBuilder();
        builder.append("{\"mock\":false,\"results\":[");
        for (int i = 0; i < results.size(); i++) {
            if (i > 0) {
                builder.append(',');
            }
            builder.append(toJson(results.get(i)));
        }
        builder.append("]}");
        write(output, builder.toString());
    }

    /**
     * 写出逐 query 的原始记录 JSONL，包含方法、shot/seed、完整运行配置和代码版本，
     * 便于把报告数字追溯到单次预测。
     */
    public void writeRawJsonl(Path output, String method, RunConfig config, String codeVersion,
                              List<Evaluator.QueryRecord> queries) {
        Objects.requireNonNull(method, "method");
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(queries, "queries");
        String version = codeVersion == null || codeVersion.isBlank() ? "unknown" : codeVersion;
        StringBuilder builder = new StringBuilder();
        for (Evaluator.QueryRecord query : queries) {
            builder.append('{')
                    .append("\"method\":\"").append(escape(method)).append("\",")
                    .append("\"codeVersion\":\"").append(escape(version)).append("\",")
                    .append("\"nWay\":").append(config.nWay()).append(',')
                    .append("\"kShot\":").append(config.kShot()).append(',')
                    .append("\"qQuery\":").append(config.qQuery()).append(',')
                    .append("\"episodes\":").append(config.episodes()).append(',')
                    .append("\"seed\":").append(config.seed()).append(',')
                    .append("\"calibrationEnabled\":").append(config.calibrationEnabled()).append(',')
                    .append("\"alpha\":").append(number(config.alpha())).append(',')
                    .append("\"alignLambda\":").append(number(config.alignLambda())).append(',')
                    .append("\"tau\":").append(number(config.tau())).append(',')
                    .append("\"nIter\":").append(config.nIter()).append(',')
                    .append("\"adaptiveEnabled\":").append(config.adaptiveEnabled()).append(',')
                    .append("\"episodeIndex\":").append(query.episodeIndex()).append(',')
                    .append("\"queryIndex\":").append(query.queryIndex()).append(',')
                    .append("\"predictedClass\":").append(query.predictedClass()).append(',')
                    .append("\"trueClass\":").append(query.trueClass()).append(',')
                    .append("\"correct\":").append(query.correct()).append(',')
                    .append("\"transductive\":").append(query.transductive())
                    .append("}\n");
        }
        write(output, builder.toString());
    }

    private static String toJson(EvalResult result) {
        return '{'
                + "\"method\":\"" + escape(result.method()) + "\","
                + "\"shot\":" + result.shot() + ','
                + "\"seed\":" + result.seed() + ','
                + "\"episodes\":" + result.episodes() + ','
                + "\"accuracyMean\":" + number(result.accuracyMean()) + ','
                + "\"accuracyCi95\":" + number(result.accuracyCi95()) + ','
                + "\"shiftBefore\":" + number(result.shiftBefore()) + ','
                + "\"shiftAfter\":" + number(result.shiftAfter())
                + '}';
    }

    private static String number(double value) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException("result contains non-finite value: " + value);
        }
        return Double.toString(value);
    }

    private static String percent(double value) {
        return String.format(Locale.ROOT, "%.2f%%", value * 100.0);
    }

    private static String decimal(double value) {
        return String.format(Locale.ROOT, "%.3f", value);
    }

    private static String csv(String value) {
        if (value.indexOf(',') < 0 && value.indexOf('"') < 0
                && value.indexOf('\n') < 0 && value.indexOf('\r') < 0) {
            return value;
        }
        return '"' + value.replace("\"", "\"\"") + '"';
    }

    private static String markdown(String value) {
        return value.replace("|", "\\|");
    }

    private static String escape(String value) {
        StringBuilder builder = new StringBuilder(value.length() + 8);
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '"' -> builder.append("\\\"");
                case '\\' -> builder.append("\\\\");
                case '\n' -> builder.append("\\n");
                case '\r' -> builder.append("\\r");
                case '\t' -> builder.append("\\t");
                default -> {
                    if (c < 0x20) {
                        builder.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                    } else {
                        builder.append(c);
                    }
                }
            }
        }
        return builder.toString();
    }

    private static void write(Path output, String content) {
        Objects.requireNonNull(output, "output");
        try {
            Path parent = output.toAbsolutePath().getParent();
            if (parent != null) {
                Files.createDirectories(parent);
            }
            Files.writeString(output, content, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException("cannot write " + output, e);
        }
    }

    private static String requiredString(Map<String, String> fields, String key, int lineNo) {
        String value = fields.get(key);
        if (value == null) {
            throw new IllegalArgumentException("missing field '" + key + "' at JSONL line " + lineNo);
        }
        return value;
    }

    private static int requiredInt(Map<String, String> fields, String key, int lineNo) {
        String value = requiredString(fields, key, lineNo);
        try {
            return Integer.parseInt(value);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                    "field '" + key + "' is not an int at JSONL line " + lineNo + ": " + value, e);
        }
    }

    private static long requiredLong(Map<String, String> fields, String key, int lineNo) {
        String value = requiredString(fields, key, lineNo);
        try {
            return Long.parseLong(value);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                    "field '" + key + "' is not a long at JSONL line " + lineNo + ": " + value, e);
        }
    }

    private static double requiredDouble(Map<String, String> fields, String key, int lineNo) {
        String value = requiredString(fields, key, lineNo);
        try {
            return Double.parseDouble(value);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                    "field '" + key + "' is not a number at JSONL line " + lineNo + ": " + value, e);
        }
    }

    /** 解析本类写出的扁平 JSON 对象；不支持嵌套结构。 */
    private static Map<String, String> parseFlatObject(String line, int lineNo) {
        int[] cursor = {0};
        Map<String, String> fields = new LinkedHashMap<>();
        skipWhitespace(line, cursor);
        expect(line, cursor, '{', lineNo);
        skipWhitespace(line, cursor);
        if (peek(line, cursor) == '}') {
            cursor[0]++;
        } else {
            while (true) {
                skipWhitespace(line, cursor);
                String key = readString(line, cursor, lineNo);
                skipWhitespace(line, cursor);
                expect(line, cursor, ':', lineNo);
                skipWhitespace(line, cursor);
                String value;
                if (peek(line, cursor) == '"') {
                    value = readString(line, cursor, lineNo);
                } else {
                    int start = cursor[0];
                    while (cursor[0] < line.length()
                            && line.charAt(cursor[0]) != ','
                            && line.charAt(cursor[0]) != '}') {
                        cursor[0]++;
                    }
                    value = line.substring(start, cursor[0]).trim();
                    if (value.isEmpty()) {
                        throw new IllegalArgumentException(
                                "empty value for '" + key + "' at JSONL line " + lineNo);
                    }
                }
                if (fields.put(key, value) != null) {
                    throw new IllegalArgumentException(
                            "duplicate field '" + key + "' at JSONL line " + lineNo);
                }
                skipWhitespace(line, cursor);
                if (cursor[0] >= line.length()) {
                    throw new IllegalArgumentException("unterminated object at JSONL line " + lineNo);
                }
                char separator = line.charAt(cursor[0]);
                if (separator == ',') {
                    cursor[0]++;
                    continue;
                }
                if (separator == '}') {
                    cursor[0]++;
                    break;
                }
                throw new IllegalArgumentException(
                        "unexpected character '" + separator + "' at JSONL line " + lineNo);
            }
        }
        skipWhitespace(line, cursor);
        if (cursor[0] != line.length()) {
            throw new IllegalArgumentException(
                    "trailing content at JSONL line " + lineNo + ": " + line);
        }
        return fields;
    }

    private static String readString(String line, int[] cursor, int lineNo) {
        expect(line, cursor, '"', lineNo);
        StringBuilder builder = new StringBuilder();
        while (cursor[0] < line.length()) {
            char c = line.charAt(cursor[0]++);
            if (c == '"') {
                return builder.toString();
            }
            if (c != '\\') {
                builder.append(c);
                continue;
            }
            if (cursor[0] >= line.length()) {
                throw new IllegalArgumentException("unterminated escape at JSONL line " + lineNo);
            }
            char escaped = line.charAt(cursor[0]++);
            switch (escaped) {
                case '"' -> builder.append('"');
                case '\\' -> builder.append('\\');
                case '/' -> builder.append('/');
                case 'b' -> builder.append('\b');
                case 'f' -> builder.append('\f');
                case 'n' -> builder.append('\n');
                case 'r' -> builder.append('\r');
                case 't' -> builder.append('\t');
                case 'u' -> {
                    if (cursor[0] + 4 > line.length()) {
                        throw new IllegalArgumentException(
                                "invalid unicode escape at JSONL line " + lineNo);
                    }
                    String hex = line.substring(cursor[0], cursor[0] + 4);
                    cursor[0] += 4;
                    try {
                        builder.append((char) Integer.parseInt(hex, 16));
                    } catch (NumberFormatException e) {
                        throw new IllegalArgumentException(
                                "invalid unicode escape at JSONL line " + lineNo, e);
                    }
                }
                default -> throw new IllegalArgumentException(
                        "invalid escape '\\" + escaped + "' at JSONL line " + lineNo);
            }
        }
        throw new IllegalArgumentException("unterminated string at JSONL line " + lineNo);
    }

    private static void expect(String line, int[] cursor, char expected, int lineNo) {
        if (cursor[0] >= line.length() || line.charAt(cursor[0]) != expected) {
            throw new IllegalArgumentException(
                    "expected '" + expected + "' at JSONL line " + lineNo + ": " + line);
        }
        cursor[0]++;
    }

    private static char peek(String line, int[] cursor) {
        return cursor[0] < line.length() ? line.charAt(cursor[0]) : '\0';
    }

    private static void skipWhitespace(String line, int[] cursor) {
        while (cursor[0] < line.length() && Character.isWhitespace(line.charAt(cursor[0]))) {
            cursor[0]++;
        }
    }
}
