package fdcp.app;

import fdcp.common.EpisodeRunner;
import fdcp.common.RunConfig;
import fdcp.data.Episode;

/** 骨架冒烟入口，不启动真实训练。 */
public final class Main {
    private Main() {
    }

    public static void main(String[] args) {
        RunConfig config = RunConfig.baseline(5, 1, 1, 200, 42L);
        EpisodeRunner runner = new MockPipeline();
        Episode demoEpisode = new Episode(new int[]{0, 1, 2, 3, 4}, new int[]{5, 6});
        int resultCount = runner.run(demoEpisode, config).size();

        System.out.println("FDCP skeleton is ready.");
        System.out.println("Mode: MOCK ONLY (not a real experiment)");
        System.out.println("Mock query results: " + resultCount);
        System.out.println("Next: implement modules in feature branches.");
    }
}
