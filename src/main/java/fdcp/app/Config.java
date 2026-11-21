package fdcp.app;

import fdcp.common.RunConfig;
import java.nio.file.Path;

/** 成员 3：从 JSON 读取实验配置，禁止在各模块散落硬编码。 */
public final class Config {
    public RunConfig load(Path path) {
        throw new UnsupportedOperationException("TODO: parse experiment JSON config");
    }
}
