package fdcp.eval;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class MetricsTest {

    @Test
    void computesMean() {
        assertEquals(0.75, Metrics.mean(new double[]{1.0, 0.0, 1.0, 1.0}), 1e-12);
        assertEquals(0.5, Metrics.mean(new double[]{0.5}), 1e-12);
    }

    @Test
    void computesCi95WithIndependentFormula() {
        double[] values = {0.6, 0.7, 0.8};
        double mean = 0.7;
        double sampleStd = Math.sqrt((Math.pow(0.6 - mean, 2) + Math.pow(0.7 - mean, 2)
                + Math.pow(0.8 - mean, 2)) / 2.0);
        double expectedHalfWidth = 1.96 * sampleStd / Math.sqrt(3.0);

        assertEquals(expectedHalfWidth, Metrics.ci95HalfWidth(values), 1e-12);
        double[] interval = Metrics.ci95(values);
        assertEquals(mean - expectedHalfWidth, interval[0], 1e-12);
        assertEquals(mean + expectedHalfWidth, interval[1], 1e-12);
    }

    @Test
    void singleValueHasZeroWidth() {
        assertEquals(0.0, Metrics.stdDev(new double[]{0.4}), 1e-12);
        assertEquals(0.0, Metrics.ci95HalfWidth(new double[]{0.4}), 1e-12);
    }

    @Test
    void rejectsEmptyInput() {
        assertThrows(IllegalArgumentException.class, () -> Metrics.mean(new double[]{}));
        assertThrows(IllegalArgumentException.class, () -> Metrics.ci95(new double[]{}));
        assertThrows(IllegalArgumentException.class, () -> Metrics.mean(null));
    }
}
