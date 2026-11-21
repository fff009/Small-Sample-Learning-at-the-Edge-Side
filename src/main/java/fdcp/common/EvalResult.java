package fdcp.common;

/** 一组实验的汇总结果，准确率使用 0..1。 */
public record EvalResult(
        String method,
        int shot,
        long seed,
        int episodes,
        double accuracyMean,
        double accuracyCi95,
        double shiftBefore,
        double shiftAfter
) {
}
