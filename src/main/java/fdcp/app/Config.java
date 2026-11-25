package fdcp.app;

import fdcp.common.RunConfig;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/** 成员 3：从 JSON 读取实验配置，禁止在各模块散落硬编码。 */
public final class Config {

    /** 读取并解析实验配置文件。 */
    public RunConfig load(Path path) throws IOException {
        String json = Files.readString(path);
        return new RunConfig(
                readInt(json, "nWay", 5),
                readInt(json, "kShot", 1),
                readInt(json, "qQuery", 1),
                readInt(json, "episodes", 200),
                (long) readNumber(json, "seed", 42),
                readBoolean(json, "calibrationEnabled", false),
                readNumber(json, "alpha", 0.7),
                readNumber(json, "alignLambda", 0.0),
                readNumber(json, "tau", 0.9),
                readInt(json, "nIter", 0),
                readBoolean(json, "adaptiveEnabled", false));
    }

    private static double readNumber(String json, String key, double fallback) {
        Matcher m = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*(-?\\d+(?:\\.\\d+)?)").matcher(json);
        return m.find() ? Double.parseDouble(m.group(1)) : fallback;
    }

    private static int readInt(String json, String key, int fallback) {
        return (int) readNumber(json, key, fallback);
    }

    private static boolean readBoolean(String json, String key, boolean fallback) {
        Matcher m = Pattern.compile(
                "\"" + Pattern.quote(key) + "\"\\s*:\\s*(true|false)").matcher(json);
        return m.find() ? Boolean.parseBoolean(m.group(1)) : fallback;
    }
}
