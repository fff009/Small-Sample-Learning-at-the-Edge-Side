package fdcp.eval;

import fdcp.common.EpisodeRunner;
import fdcp.common.EvalResult;
import fdcp.common.RunConfig;
import fdcp.data.Episode;

/** 成员 1：只依赖 EpisodeRunner，可先用 mock 实现独立测试。 */
public final class Evaluator {
    public EvalResult evaluate(Iterable<Episode> episodes, EpisodeRunner runner, RunConfig config) {
        throw new UnsupportedOperationException("TODO: batch episode evaluation");
    }
}
