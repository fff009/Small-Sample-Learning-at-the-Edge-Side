package fdcp.app;

import fdcp.api.ApiServer;
import fdcp.api.DemoController;
import fdcp.api.ResultController;
import fdcp.data.Cub200Dataset;
import fdcp.model.Embedder;
import fdcp.model.ModelIO;
import java.nio.file.Path;

/** 真实前后端联调服务装配。 */
final class ApiServerLauncher {
    private ApiServerLauncher() {
    }

    static void serve(Path cubRoot, Path splits, Path modelDir, Path statsFile,
                      Path alignedModelDir, Path alignedStatsFile,
                      Path resultsDir, int port) throws Exception {
        ModelIO io = new ModelIO();
        Embedder ordinary = io.load(modelDir);
        Embedder aligned = null;
        try {
            if (alignedModelDir != null) {
                aligned = io.load(alignedModelDir);
            }
            try (Cub200Dataset testSet = new Cub200Dataset(cubRoot, splits, "test");
                 DemoController demo = new DemoController(
                         testSet, ordinary, statsFile, aligned, alignedStatsFile);
                 ApiServer server = new ApiServer(port, demo, new ResultController(resultsDir))) {
                ordinary = null;
                aligned = null;
                Runtime.getRuntime().addShutdownHook(new Thread(() -> {
                    try {
                        server.close();
                    } catch (Exception ignored) {
                        // JVM 正在退出，资源由操作系统回收。
                    }
                }));
                server.start();
                System.out.println("Press Ctrl+C to stop the FDCP API server.");
                server.await();
            }
        } finally {
            closeEmbedder(ordinary);
            closeEmbedder(aligned);
        }
    }

    private static void closeEmbedder(Embedder embedder) throws Exception {
        if (embedder instanceof AutoCloseable closeable) {
            closeable.close();
        }
    }
}
