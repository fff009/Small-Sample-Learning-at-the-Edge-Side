package fdcp.eval;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ResultWriterTest {

    private static List<EvalResult> sampleResults() {
        return List.of(
                new EvalResult("baseline", 1, 42L, 200, 0.50, 0.03, 1.20, 1.20),
                new EvalResult("calibrate", 1, 42L, 200, 0.54, 0.03, 1.20, 0.72),
                new EvalResult("calibrate_align", 5, 7L, 200, 0.56, 0.03, 1.20, 0.65),
                new EvalResult("adaptive", 5, 7L, 200, 0.58, 0.03, 1.20, 0.65));
    }

    @Test
    void jsonlRoundTrips(@TempDir Path temp) throws IOException {
        ResultWriter writer = new ResultWriter();
        Path file = temp.resolve("results/raw.jsonl");
        writer.writeJsonl(file, sampleResults());

        List<EvalResult> read = writer.readJsonl(file);
        assertEquals(sampleResults(), read);
        assertTrue(Files.readString(file).contains("\"method\":\"calibrate_align\""));
    }

    @Test
    void jsonlEscapesSpecialCharacters(@TempDir Path temp) {
        ResultWriter writer = new ResultWriter();
        Path file = temp.resolve("escaped.jsonl");
        EvalResult weird = new EvalResult("method\"with\\special", 1, 1L, 1, 0.5, 0.1, 0.0, 0.0);
        writer.writeJsonl(file, List.of(weird));

        assertEquals(List.of(weird), writer.readJsonl(file));
    }

    @Test
    void writesCsv(@TempDir Path temp) throws IOException {
        ResultWriter writer = new ResultWriter();
        Path file = temp.resolve("results.csv");
        writer.writeCsv(file, sampleResults());

        List<String> lines = Files.readAllLines(file);
        assertEquals(5, lines.size());
        assertEquals("method,shot,seed,episodes,accuracyMean,accuracyCi95,shiftBefore,shiftAfter",
                lines.get(0));
        assertTrue(lines.get(1).startsWith("baseline,1,42,200,0.5,"));
    }

    @Test
    void writesMarkdownTable(@TempDir Path temp) throws IOException {
        ResultWriter writer = new ResultWriter();
        Path file = temp.resolve("results.md");
        writer.writeMarkdownTable(file, sampleResults());

        String text = Files.readString(file);
        assertTrue(text.contains("| 方法 | shot | seed | Episodes | 准确率 | 95% CI |"));
        assertTrue(text.contains("| baseline | 1 | 42 | 200 | 50.00% | ±3.00% |"));
        assertTrue(text.contains("| adaptive | 5 | 7 | 200 | 58.00% | ±3.00% |"));
    }

    @Test
    void writesFrontendSummaryMarkedAsReal(@TempDir Path temp) throws IOException {
        ResultWriter writer = new ResultWriter();
        Path file = temp.resolve("summary.json");
        writer.writeFrontendSummary(file, sampleResults());

        String text = Files.readString(file);
        assertTrue(text.startsWith("{\"mock\":false,\"results\":["));
        assertFalse(text.contains("\"mock\":true"));
        assertTrue(text.contains("\"method\":\"calibrate\""));
        assertTrue(text.contains("\"accuracyMean\":0.5"));
        assertTrue(text.endsWith("]}"));
    }

    @Test
    void writesRawQueryRecordsWithConfigAndVersion(@TempDir Path temp) throws IOException {
        ResultWriter writer = new ResultWriter();
        Path file = temp.resolve("raw-queries.jsonl");
        RunConfig config = RunConfig.baseline(5, 1, 1, 200, 42L);
        List<Evaluator.QueryRecord> queries = List.of(
                new Evaluator.QueryRecord(0, 0, 2, 2, true, false),
                new Evaluator.QueryRecord(1, 0, 1, 0, false, false));
        writer.writeRawJsonl(file, "baseline", config, "commit-abc", queries);

        List<String> lines = Files.readAllLines(file);
        assertEquals(2, lines.size());
        assertTrue(lines.get(0).contains("\"method\":\"baseline\""));
        assertTrue(lines.get(0).contains("\"codeVersion\":\"commit-abc\""));
        assertTrue(lines.get(0).contains("\"nWay\":5"));
        assertTrue(lines.get(0).contains("\"seed\":42"));
        assertTrue(lines.get(0).contains("\"correct\":true"));
        assertTrue(lines.get(1).contains("\"correct\":false"));
        assertTrue(lines.get(1).contains("\"transductive\":false"));
    }
}
