package fdcp.eval;

import fdcp.common.EvalResult;
import java.nio.file.Path;
import java.util.List;

/** 成员 1：实验输出必须同时保留配置与 seed。 */
public final class ResultWriter {
    public void writeJsonl(Path output, List<EvalResult> results) {
        throw new UnsupportedOperationException("TODO: write experiment JSONL");
    }

    public void writeMarkdownTable(Path output, List<EvalResult> results) {
        throw new UnsupportedOperationException("TODO: write experiment Markdown table");
    }
}
