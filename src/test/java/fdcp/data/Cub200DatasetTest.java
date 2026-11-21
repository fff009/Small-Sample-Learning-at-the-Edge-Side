package fdcp.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class Cub200DatasetTest {

    private static final int CLASSES = 8;
    private static final int IMAGES_PER_CLASS = 3;
    private static final int IMAGE_SIZE = 84;

    @TempDir
    Path temp;

    private Path root;
    private Path splits;

    @BeforeEach
    void setUp() throws IOException {
        root = temp.resolve("cub200");
        splits = temp.resolve("splits");
        writeDataset(root, CLASSES, IMAGES_PER_CLASS);
        writeSplits(splits, new int[]{1, 2, 3, 4}, new int[]{5, 6}, new int[]{7, 8});
    }

    @Test
    void validatesSplitFilesAndDetectsLeakage() throws IOException {
        SpeciesCatalog catalog = SpeciesCatalog.fromClassesFile(root.resolve("classes.txt"));
        Cub200Dataset.SplitSummary summary = Cub200Dataset.validateSplits(splits, catalog);

        assertEquals(List.of(1, 2, 3, 4), summary.base());
        assertEquals(List.of(5, 6), summary.val());
        assertEquals(List.of(7, 8), summary.test());
        assertEquals(CLASSES, catalog.size());

        writeSplits(splits, new int[]{1, 2, 3}, new int[]{4, 5}, new int[]{5, 6});
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> Cub200Dataset.validateSplits(splits, catalog));
        assertTrue(error.getMessage().contains("class leakage between val and test"));
        assertTrue(error.getMessage().contains("5("));
    }

    @Test
    void loadsRequestedSplitWithGlobalLabels() {
        try (Cub200Dataset dataset = new Cub200Dataset(root, splits, "test", IMAGE_SIZE)) {
            assertEquals("test", dataset.split());
            assertArrayEquals(new int[]{7, 8}, dataset.splitClassIds());
            assertEquals(CLASSES, dataset.numClasses());
            assertEquals(CLASSES, dataset.catalog().size());

            int[] labels = dataset.labels();
            assertEquals(2 * IMAGES_PER_CLASS, labels.length);
            for (int label : labels) {
                assertTrue(label == 7 || label == 8, "test split must not contain other classes");
            }
        }
    }

    @Test
    void samplesEpisodesFromGlobalSpeciesLabels() {
        try (Cub200Dataset dataset = new Cub200Dataset(root, splits, "test", IMAGE_SIZE)) {
            int[] labels = dataset.labels();
            assertEquals(CLASSES, dataset.numClasses());

            EpisodeSampler sampler = new EpisodeSampler(
                    labels, dataset.numClasses(), 2, 1, 1, 4, 21L);
            for (Episode episode : sampler) {
                assertArrayEquals(new int[]{0, 1}, episode.supportLabels(1));
                int[] support = episode.supportIdx();
                int[] query = episode.queryIdx();
                for (int way = 0; way < 2; way++) {
                    int species = labels[support[way]];
                    assertEquals(species, labels[query[way]],
                            "query must share the support species");
                    assertTrue(species >= 7 && species <= 8,
                            "test split species must be 7 or 8 but was " + species);
                }
                assertTrue(labels[support[0]] != labels[support[1]],
                        "episode must contain two different species");
            }
        }
    }

    @Test
    void loadsImagesAsContractBatch() {
        try (Cub200Dataset dataset = new Cub200Dataset(root, splits, "test", IMAGE_SIZE)) {
            Batch batch = dataset.load(new int[]{0, IMAGES_PER_CLASS});
            try {
                assertEquals(new Shape(2, 3, IMAGE_SIZE, IMAGE_SIZE), batch.images.getShape());
                assertEquals(DataType.FLOAT32, batch.images.getDataType());
                assertArrayEquals(new int[]{7, 8}, batch.labels);

                float expectedRed = (3 / 255f - ImagePreprocessor.MEAN_RGB[0]) / ImagePreprocessor.STD_RGB[0];
                assertEquals(expectedRed, batch.images.getFloat(0, 0, 0, 0), 1e-4);
            } finally {
                batch.images.close();
            }
        }
    }

    @Test
    void rejectsMissingImageAtConstruction() throws IOException {
        Path image = imagesDir().resolve("007.Species_007").resolve("img_01.png");
        Files.delete(image);

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new Cub200Dataset(root, splits, "test", IMAGE_SIZE));
        assertTrue(error.getMessage().contains("missing image"));
        assertTrue(error.getMessage().contains("007.Species_007"));
    }

    @Test
    void rejectsCorruptedImageOnLoad() throws IOException {
        Files.writeString(imagesDir().resolve("007.Species_007").resolve("img_01.png"), "not an image");

        try (Cub200Dataset dataset = new Cub200Dataset(root, splits, "test", IMAGE_SIZE)) {
            IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                    () -> dataset.load(new int[]{0}));
            assertTrue(error.getMessage().contains("007.Species_007"),
                    "error must point at the corrupted file, was: " + error.getMessage());
        }
    }

    @Test
    void rejectsEmptyClass() throws IOException {
        removeClassFromMetadata(root, 8, IMAGES_PER_CLASS);

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new Cub200Dataset(root, splits, "test", IMAGE_SIZE));
        assertTrue(error.getMessage().contains("has no image"));
        assertTrue(error.getMessage().contains("8"));
    }

    @Test
    void rejectsUnknownClassInSplitAndInvalidArguments() throws IOException {
        writeSplits(splits, new int[]{1, 2, 3, 4}, new int[]{5, 6}, new int[]{7, 99});
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new Cub200Dataset(root, splits, "test", IMAGE_SIZE));
        assertTrue(error.getMessage().contains("unknown class id 99"));

        assertThrows(IllegalArgumentException.class,
                () -> new Cub200Dataset(root, splits, "train", IMAGE_SIZE));
    }

    @Test
    void rejectsOutOfRangeSampleIndex() {
        try (Cub200Dataset dataset = new Cub200Dataset(root, splits, "test", IMAGE_SIZE)) {
            assertThrows(IllegalArgumentException.class, () -> dataset.load(new int[]{99}));
        }
    }

    private Path imagesDir() {
        return root.resolve("images");
    }

    private static void writeDataset(Path root, int classes, int imagesPerClass) throws IOException {
        Path imagesDir = root.resolve("images");
        Files.createDirectories(imagesDir);
        StringBuilder classesTxt = new StringBuilder();
        StringBuilder imagesTxt = new StringBuilder();
        StringBuilder labelsTxt = new StringBuilder();
        int imageId = 1;
        for (int classId = 1; classId <= classes; classId++) {
            String dirName = String.format("%03d.Species_%03d", classId, classId);
            Path classDir = imagesDir.resolve(dirName);
            Files.createDirectories(classDir);
            for (int i = 1; i <= imagesPerClass; i++) {
                String fileName = String.format("img_%02d.png", i);
                int red = (classId * 37) % 256;
                int green = (i * 53) % 256;
                int blue = (classId * 17 + i * 11) % 256;
                writePng(classDir.resolve(fileName), 40 + classId, 30 + i, new Color(red, green, blue));
                imagesTxt.append(imageId).append(' ').append(dirName).append('/').append(fileName).append('\n');
                labelsTxt.append(imageId).append(' ').append(classId).append('\n');
                imageId++;
            }
            classesTxt.append(classId).append(' ').append(dirName).append('\n');
        }
        Files.writeString(root.resolve("classes.txt"), classesTxt);
        Files.writeString(root.resolve("images.txt"), imagesTxt);
        Files.writeString(root.resolve("image_class_labels.txt"), labelsTxt);
    }

    private static void writeSplits(Path splits, int[] base, int[] val, int[] test) throws IOException {
        Files.createDirectories(splits);
        Files.writeString(splits.resolve("base_classes.txt"), join(base));
        Files.writeString(splits.resolve("val_classes.txt"), join(val));
        Files.writeString(splits.resolve("test_classes.txt"), join(test));
    }

    private static String join(int[] values) {
        StringBuilder builder = new StringBuilder("# test split\n");
        for (int value : values) {
            builder.append(value).append('\n');
        }
        return builder.toString();
    }

    private static void writePng(Path file, int width, int height, Color color) throws IOException {
        BufferedImage image = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = image.createGraphics();
        try {
            graphics.setColor(color);
            graphics.fillRect(0, 0, width, height);
        } finally {
            graphics.dispose();
        }
        ImageIO.write(image, "png", file.toFile());
    }

    private static void removeClassFromMetadata(Path root, int classId, int imagesPerClass)
            throws IOException {
        int from = (classId - 1) * imagesPerClass + 1;
        int to = classId * imagesPerClass;
        Path imagesTxt = root.resolve("images.txt");
        Path labelsTxt = root.resolve("image_class_labels.txt");
        Files.writeString(imagesTxt, filterIds(Files.readAllLines(imagesTxt), from, to));
        Files.writeString(labelsTxt, filterIds(Files.readAllLines(labelsTxt), from, to));
    }

    private static String filterIds(List<String> lines, int from, int to) {
        StringBuilder builder = new StringBuilder();
        for (String line : lines) {
            int id = Integer.parseInt(line.substring(0, line.indexOf(' ')));
            if (id < from || id > to) {
                builder.append(line).append('\n');
            }
        }
        return builder.toString();
    }
}
