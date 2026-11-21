package fdcp.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class ImagePreprocessorTest {

    @Test
    void normalizesToFixedChwShape() {
        BufferedImage image = new BufferedImage(20, 10, BufferedImage.TYPE_INT_RGB);
        Graphics2D graphics = image.createGraphics();
        try {
            graphics.setColor(new Color(255, 0, 0));
            graphics.fillRect(0, 0, 20, 10);
        } finally {
            graphics.dispose();
        }

        float[] values = ImagePreprocessor.normalize(image, 4);
        assertEquals(3 * 4 * 4, values.length);
        float expectedRed = (1.0f - ImagePreprocessor.MEAN_RGB[0]) / ImagePreprocessor.STD_RGB[0];
        float expectedGreen = (0.0f - ImagePreprocessor.MEAN_RGB[1]) / ImagePreprocessor.STD_RGB[1];
        float expectedBlue = (0.0f - ImagePreprocessor.MEAN_RGB[2]) / ImagePreprocessor.STD_RGB[2];

        assertEquals(expectedRed, values[0], 1e-6);
        assertEquals(expectedGreen, values[16], 1e-6);
        assertEquals(expectedBlue, values[32], 1e-6);
        assertArrayEquals(values, ImagePreprocessor.normalize(image, 4), 0f,
                "repeated loads of the same image must be identical");
    }

    @Test
    void reportsMissingAndCorruptedFiles(@TempDir Path temp) throws IOException {
        Path missing = temp.resolve("missing.png");
        IllegalArgumentException missingError = assertThrows(IllegalArgumentException.class,
                () -> ImagePreprocessor.read(missing, 84));
        assertTrue(missingError.getMessage().contains("missing.png"));

        Path corrupted = temp.resolve("corrupted.png");
        Files.writeString(corrupted, "not an image");
        IllegalArgumentException corruptedError = assertThrows(IllegalArgumentException.class,
                () -> ImagePreprocessor.read(corrupted, 84));
        assertTrue(corruptedError.getMessage().contains("corrupted.png"));
    }

    @Test
    void rejectsInvalidSize() {
        BufferedImage image = new BufferedImage(4, 4, BufferedImage.TYPE_INT_RGB);
        assertThrows(IllegalArgumentException.class, () -> ImagePreprocessor.normalize(image, 0));
    }
}
