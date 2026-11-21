package fdcp.data;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.TreeMap;

/**
 * 全局物种 ID、物种名称与 episode 临时标签之间的映射。
 *
 * <p>全局物种 ID 来自数据集元数据（CUB 为 1..200），在整个项目中保持不变；
 * episode 内的临时标签固定为 {@code 0..N-1}，顺序由采样时选中的类别顺序决定。</p>
 */
public final class SpeciesCatalog {

    private final int[] globalIds;
    private final String[] names;
    private final Map<Integer, Integer> positionById;

    public SpeciesCatalog(Map<Integer, String> idToName) {
        Objects.requireNonNull(idToName, "idToName");
        if (idToName.isEmpty()) {
            throw new IllegalArgumentException("species catalog must not be empty");
        }
        Map<Integer, String> sorted = new TreeMap<>(idToName);
        this.globalIds = new int[sorted.size()];
        this.names = new String[sorted.size()];
        this.positionById = new HashMap<>(sorted.size() * 2);
        int position = 0;
        for (Map.Entry<Integer, String> entry : sorted.entrySet()) {
            int id = entry.getKey();
            String name = entry.getValue();
            if (id < 0) {
                throw new IllegalArgumentException("species id must be non-negative but was " + id);
            }
            if (name == null || name.isBlank()) {
                throw new IllegalArgumentException("species name is blank for id " + id);
            }
            globalIds[position] = id;
            names[position] = name;
            positionById.put(id, position);
            position++;
        }
    }

    /** 读取 CUB 风格的 {@code classes.txt}，每行为 {@code 全局ID 物种名称}。 */
    public static SpeciesCatalog fromClassesFile(Path classesFile) {
        Objects.requireNonNull(classesFile, "classesFile");
        List<String> lines = readLines(classesFile);
        Map<Integer, String> idToName = new HashMap<>();
        int lineNo = 0;
        for (String raw : lines) {
            lineNo++;
            String line = stripComment(raw);
            if (line.isEmpty()) {
                continue;
            }
            String[] parts = line.split("\\s+", 2);
            if (parts.length != 2) {
                throw new IllegalArgumentException(
                        "invalid class line " + lineNo + " in " + classesFile + ": " + raw);
            }
            int id = parseInt(parts[0], "class id", classesFile, lineNo);
            String name = parts[1].trim();
            if (name.isEmpty()) {
                throw new IllegalArgumentException(
                        "blank class name at line " + lineNo + " in " + classesFile);
            }
            if (idToName.put(id, name) != null) {
                throw new IllegalArgumentException(
                        "duplicate class id " + id + " at line " + lineNo + " in " + classesFile);
            }
        }
        if (idToName.isEmpty()) {
            throw new IllegalArgumentException("no class defined in " + classesFile);
        }
        return new SpeciesCatalog(idToName);
    }

    public int size() {
        return globalIds.length;
    }

    public int[] globalIds() {
        return globalIds.clone();
    }

    public boolean contains(int globalId) {
        return positionById.containsKey(globalId);
    }

    public String nameOf(int globalId) {
        Integer position = positionById.get(globalId);
        if (position == null) {
            throw new IllegalArgumentException("unknown species id: " + globalId);
        }
        return names[position];
    }

    public int globalIdOf(String name) {
        Objects.requireNonNull(name, "name");
        for (int i = 0; i < names.length; i++) {
            if (names[i].equals(name)) {
                return globalIds[i];
            }
        }
        throw new IllegalArgumentException("unknown species name: " + name);
    }

    /** 按 episode 中选中的全局 ID 顺序建立临时标签映射。 */
    public LabelMap labelMapFor(int[] episodeGlobalIds) {
        Objects.requireNonNull(episodeGlobalIds, "episodeGlobalIds");
        for (int id : episodeGlobalIds) {
            if (!contains(id)) {
                throw new IllegalArgumentException("episode contains unknown species id: " + id);
            }
        }
        return new LabelMap(episodeGlobalIds);
    }

    /**
     * episode 内临时标签与全局物种 ID 的双向映射。
     * 预测得到的临时编号可通过 {@link #globalIdOf(int)} 还原为真实物种。
     */
    public record LabelMap(int[] globalIds) {

        public LabelMap {
            Objects.requireNonNull(globalIds, "globalIds");
            if (globalIds.length == 0) {
                throw new IllegalArgumentException("episode must contain at least one class");
            }
            int[] copy = globalIds.clone();
            for (int i = 0; i < copy.length; i++) {
                for (int j = i + 1; j < copy.length; j++) {
                    if (copy[i] == copy[j]) {
                        throw new IllegalArgumentException("duplicate species id in episode: " + copy[i]);
                    }
                }
            }
            globalIds = copy;
        }

        public int nWay() {
            return globalIds.length;
        }

        public int globalIdOf(int tempLabel) {
            if (tempLabel < 0 || tempLabel >= globalIds.length) {
                throw new IllegalArgumentException(
                        "temp label " + tempLabel + " out of range 0.." + (globalIds.length - 1));
            }
            return globalIds[tempLabel];
        }

        public int tempLabelOf(int globalId) {
            for (int i = 0; i < globalIds.length; i++) {
                if (globalIds[i] == globalId) {
                    return i;
                }
            }
            throw new IllegalArgumentException("species id " + globalId + " is not in this episode");
        }

        public int[] toGlobal(int[] tempLabels) {
            Objects.requireNonNull(tempLabels, "tempLabels");
            int[] result = new int[tempLabels.length];
            for (int i = 0; i < tempLabels.length; i++) {
                result[i] = globalIdOf(tempLabels[i]);
            }
            return result;
        }

        public String[] names(SpeciesCatalog catalog) {
            Objects.requireNonNull(catalog, "catalog");
            String[] result = new String[globalIds.length];
            for (int i = 0; i < globalIds.length; i++) {
                result[i] = catalog.nameOf(globalIds[i]);
            }
            return result;
        }

        @Override
        public int[] globalIds() {
            return globalIds.clone();
        }
    }

    private static List<String> readLines(Path file) {
        try {
            return new ArrayList<>(Files.readAllLines(file, StandardCharsets.UTF_8));
        } catch (IOException e) {
            throw new IllegalArgumentException("cannot read " + file + ": " + e.getMessage(), e);
        }
    }

    private static int parseInt(String token, String field, Path file, int lineNo) {
        try {
            return Integer.parseInt(token);
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(
                    "invalid " + field + " '" + token + "' at line " + lineNo + " in " + file, e);
        }
    }

    static String stripComment(String raw) {
        if (raw == null) {
            return "";
        }
        String line = raw.replace("\uFEFF", "");
        int hash = line.indexOf('#');
        if (hash >= 0) {
            line = line.substring(0, hash);
        }
        return line.trim();
    }
}
