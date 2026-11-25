package fdcp.api;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/** 成员 3：读取程序生成的真实结果文件，不返回 mocks 作为实验结果。 */
public final class ResultController {
    private static final Path RESULTS_ROOT = Path.of("results", "raw");

    /** GET /api/results/summary：各组实验准确率与偏移汇总。 */
    public String summary() {
        return readOrEmpty("summary.json", "{\"mock\":false,\"results\":[]}");
    }

    /** GET /api/results/curves：训练曲线。 */
    public String curves() {
        return readOrEmpty("curves.jsonl", "{\"curves\":[]}");
    }

    /** GET /api/results/features：离线降维特征坐标。 */
    public String features() {
        return readOrEmpty("features.json", "{\"points\":[]}");
    }

    private static String readOrEmpty(String fileName, String emptyJson) {
        Path file = RESULTS_ROOT.resolve(fileName);
        if (!Files.exists(file)) {
            return emptyJson;
        }
        try {
            return Files.readString(file);
        } catch (IOException e) {
            return emptyJson;
        }
    }
}
