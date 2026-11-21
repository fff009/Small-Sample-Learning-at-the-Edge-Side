package fdcp.api;

import fdcp.app.Pipeline;
import java.util.Objects;

/** 成员 3：集成阶段接入 HTTP 框架，当前只固定入口。 */
public final class DemoController {
    private final Pipeline pipeline;

    public DemoController(Pipeline pipeline) {
        this.pipeline = Objects.requireNonNull(pipeline, "pipeline");
    }

    public String randomEpisode(String requestJson) {
        throw new UnsupportedOperationException("TODO: POST /api/demo/random-episode");
    }

    public String predict(String requestJson) {
        throw new UnsupportedOperationException("TODO: POST /api/demo/predict");
    }
}
