package fdcp.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class SpeciesCatalogTest {

    @Test
    void readsCubClassesFile() throws IOException {
        Path file = Files.createTempFile("classes", ".txt");
        Files.writeString(file, "\uFEFF1 001.Black_footed_Albatross\n2 002.Laysan_Albatross\n"
                + "# 注释行\n3 003.Sooty_Albatross\n");

        SpeciesCatalog catalog = SpeciesCatalog.fromClassesFile(file);

        assertEquals(3, catalog.size());
        assertArrayEquals(new int[]{1, 2, 3}, catalog.globalIds());
        assertEquals("002.Laysan_Albatross", catalog.nameOf(2));
        assertEquals(3, catalog.globalIdOf("003.Sooty_Albatross"));
        assertTrue(catalog.contains(1));
        assertThrows(IllegalArgumentException.class, () -> catalog.nameOf(99));
        assertThrows(IllegalArgumentException.class, () -> catalog.globalIdOf("不存在"));
    }

    @Test
    void buildsEpisodicLabelMapping(@TempDir Path temp) throws IOException {
        Path file = temp.resolve("classes.txt");
        Files.writeString(file, "10 Alpha\n20 Beta\n30 Gamma\n");
        SpeciesCatalog catalog = SpeciesCatalog.fromClassesFile(file);

        SpeciesCatalog.LabelMap mapping = catalog.labelMapFor(new int[]{30, 10});

        assertEquals(2, mapping.nWay());
        assertEquals(30, mapping.globalIdOf(0));
        assertEquals(10, mapping.globalIdOf(1));
        assertEquals(1, mapping.tempLabelOf(10));
        assertArrayEquals(new int[]{10, 30}, mapping.toGlobal(new int[]{1, 0}));
        assertArrayEquals(new String[]{"Gamma", "Alpha"}, mapping.names(catalog));
        assertArrayEquals(new int[]{30, 10}, mapping.globalIds());
        assertThrows(IllegalArgumentException.class, () -> mapping.globalIdOf(2));
        assertThrows(IllegalArgumentException.class, () -> mapping.tempLabelOf(20));
    }

    @Test
    void rejectsInvalidCatalogAndMapping() {
        assertThrows(IllegalArgumentException.class, () -> new SpeciesCatalog(Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new SpeciesCatalog(Map.of(1, " ")));

        SpeciesCatalog catalog = new SpeciesCatalog(Map.of(1, "A", 2, "B"));
        assertThrows(IllegalArgumentException.class, () -> catalog.labelMapFor(new int[]{1, 1}));
        assertThrows(IllegalArgumentException.class, () -> catalog.labelMapFor(new int[]{3}));
        assertThrows(IllegalArgumentException.class, () -> catalog.labelMapFor(new int[]{}));
    }
}
