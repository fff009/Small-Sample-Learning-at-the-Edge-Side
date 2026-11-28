package fdcp.api;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/** 读取程序生成的真实实验结果，不返回 mock 数字。 */
public final class ResultController {
    private final Path resultsRoot;

    public ResultController() {
        this(Path.of("results", "raw"));
    }

    public ResultController(Path resultsRoot) {
        this.resultsRoot = resultsRoot;
    }

    /** GET /api/results/summary：四方法、不同 seed 的真实评测汇总。 */
    public String summary() {
        return readOrEmpty(resultsRoot.resolve("summary.json"), "{\"mock\":false,\"results\":[]}");
    }

    /** GET /api/results/curves：base 与对齐模型的逐轮训练曲线。 */
    public String curves() {
        return readOrEmpty(resultsRoot.resolve("curves.json"), "{\"curves\":[]}");
    }

    /** GET /api/results/features?method=calibrate&stage=after。 */
    public String features(String method, String stage) {
        String safeMethod = safe(method, "calibrate");
        String safeStage = safe(stage, "after");
        if (!safeStage.equals("before") && !safeStage.equals("after")) {
            throw new IllegalArgumentException("stage must be before or after");
        }
        Path file = resultsRoot.resolve("features").resolve(safeMethod + "-" + safeStage + ".json");
        return readOrEmpty(file, "{\"method\":\"" + safeMethod + "\",\"stage\":\""
                + safeStage + "\",\"points\":[]}");
    }

    private static String safe(String value, String fallback) {
        String selected = value == null || value.isBlank() ? fallback : value;
        if (!selected.matches("[a-z_]+")) {
            throw new IllegalArgumentException("invalid result selector: " + selected);
        }
        return selected;
    }

    private static String readOrEmpty(Path file, String emptyJson) {
        if (!Files.isRegularFile(file)) {
            return emptyJson;
        }
        try {
            return Files.readString(file, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new IllegalStateException("cannot read result file: " + file, e);
        }
    }
}
