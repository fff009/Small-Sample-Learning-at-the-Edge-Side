package fdcp.common;

import fdcp.data.Episode;
import java.util.List;

/** 评测模块只依赖此接口，因此可先用 MockPipeline 独立开发。 */
public interface EpisodeRunner {
    List<EpisodeResult> run(Episode episode, RunConfig config);
}
