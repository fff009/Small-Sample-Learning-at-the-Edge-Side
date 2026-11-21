package fdcp.data;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;

class EpisodeSamplerTest {

    private static int[] labels(int classes, int perClass) {
        int[] labels = new int[classes * perClass];
        for (int classId = 0; classId < classes; classId++) {
            for (int i = 0; i < perClass; i++) {
                labels[classId * perClass + i] = classId;
            }
        }
        return labels;
    }

    @Test
    void sameSeedProducesIdenticalEpisodeSequence() {
        EpisodeSampler first = new EpisodeSampler(labels(20, 10), 20, 5, 1, 2, 10, 42L);
        EpisodeSampler second = new EpisodeSampler(labels(20, 10), 20, 5, 1, 2, 10, 42L);

        List<Episode> left = first.episodes();
        List<Episode> right = second.episodes();

        assertEquals(10, left.size());
        for (int i = 0; i < left.size(); i++) {
            assertArrayEquals(left.get(i).supportIdx(), right.get(i).supportIdx(), "support of episode " + i);
            assertArrayEquals(left.get(i).queryIdx(), right.get(i).queryIdx(), "query of episode " + i);
            assertArrayEquals(left.get(i).supportIdx(), first.episodeAt(i).supportIdx());
        }
    }

    @Test
    void differentSeedChangesEpisode() {
        EpisodeSampler first = new EpisodeSampler(labels(20, 10), 20, 5, 1, 2, 3, 42L);
        EpisodeSampler second = new EpisodeSampler(labels(20, 10), 20, 5, 1, 2, 3, 43L);
        boolean differs = false;
        for (int i = 0; i < 3; i++) {
            if (!Arrays.equals(first.episodeAt(i).supportIdx(), second.episodeAt(i).supportIdx())) {
                differs = true;
            }
        }
        assertTrue(differs, "different seeds should not produce the same episodes");
    }

    @Test
    void episodeHasCorrectStructureAndLabels() {
        int[] labels = labels(6, 8);
        EpisodeSampler sampler = new EpisodeSampler(labels, 6, 5, 1, 2, 5, 7L);

        for (Episode episode : sampler) {
            assertEquals(5, episode.supportCount());
            assertEquals(10, episode.queryCount());

            assertArrayEquals(new int[]{0, 1, 2, 3, 4}, episode.supportLabels(1));
            assertArrayEquals(new int[]{0, 0, 1, 1, 2, 2, 3, 3, 4, 4}, episode.queryLabels(2));

            int[] support = episode.supportIdx();
            int[] query = episode.queryIdx();

            assertTrue(isDisjoint(support, query), "support and query must not share samples");
            assertTrue(distinct(support), "support samples must be distinct");

            for (int way = 0; way < 5; way++) {
                int supportClass = labels[support[way]];
                for (int q = 0; q < 2; q++) {
                    assertEquals(supportClass, labels[query[way * 2 + q]],
                            "query class must match its support class");
                }
            }
            for (int way = 1; way < 5; way++) {
                assertNotEquals(labels[support[way - 1]], labels[support[way]],
                        "each way must use a different class");
            }
        }
    }

    @Test
    void sampleInsideClassIsNotReusedBetweenSupportAndQuery() {
        int[] labels = labels(5, 2);
        EpisodeSampler sampler = new EpisodeSampler(labels, 5, 5, 1, 1, 20, 11L);
        for (Episode episode : sampler) {
            assertFalse(Arrays.equals(episode.supportIdx(), episode.queryIdx()));
            assertTrue(isDisjoint(episode.supportIdx(), episode.queryIdx()));
            assertArrayEquals(new int[]{0, 1, 2, 3, 4}, episode.supportLabels(1));
            assertArrayEquals(new int[]{0, 1, 2, 3, 4}, episode.queryLabels(1));
        }
    }

    @Test
    void rejectsClassWithInsufficientSamples() {
        int[] labels = labels(5, 3);
        labels[4] = 0;
        labels[5] = 0;
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(labels, 5, 5, 2, 2, 1, 1L));
        assertTrue(error.getMessage().contains("class 1"));
        assertTrue(error.getMessage().contains("needs 4"));
    }

    @Test
    void rejectsTooFewClasses() {
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(labels(3, 10), 3, 5, 1, 1, 1, 1L));
        assertTrue(error.getMessage().contains("5-way"));
    }

    @Test
    void acceptsGlobalSpeciesIdsIncludingUpperBound() {
        int[] labels = {199, 200, 199, 200, 199, 200};
        EpisodeSampler sampler = new EpisodeSampler(labels, 200, 2, 1, 2, 3, 13L);

        for (Episode episode : sampler) {
            assertArrayEquals(new int[]{0, 1}, episode.supportLabels(1));
            int[] support = episode.supportIdx();
            int[] query = episode.queryIdx();
            for (int way = 0; way < 2; way++) {
                assertEquals(labels[support[way]], labels[query[way * 2]]);
                assertEquals(labels[support[way]], labels[query[way * 2 + 1]]);
                assertTrue(labels[support[way]] == 199 || labels[support[way]] == 200);
            }
            assertNotEquals(labels[support[0]], labels[support[1]],
                    "each way must use a different global species");
        }
    }

    @Test
    void rejectsNegativeLabel() {
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(new int[]{0, 1, -1}, 5, 2, 1, 1, 1, 1L));
        assertTrue(error.getMessage().contains("label -1"));
    }

    @Test
    void rejectsNumClassesBelowDistinctLabels() {
        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(new int[]{0, 1, 9, 9}, 2, 2, 1, 1, 1, 1L));
        assertTrue(error.getMessage().contains("2 classes"));
        assertTrue(error.getMessage().contains("3 distinct"));
    }

    @Test
    void rejectsInvalidParametersAndIndices() {
        assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(new int[]{0}, 1, 0, 1, 1, 1, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(new int[]{}, 1, 1, 1, 1, 1, 1L));
        assertThrows(IllegalArgumentException.class,
                () -> new EpisodeSampler(new int[]{0}, 1, 1, 1, 1, 1, 1L).episodeAt(1));

        EpisodeSampler sampler = new EpisodeSampler(labels(5, 5), 5, 5, 1, 1, 2, 5L);
        assertEquals(2, sampler.episodeCount());
        assertEquals(5, sampler.nWay());
        assertEquals(1, sampler.kShot());
        assertEquals(1, sampler.qQuery());
        assertEquals(5L, sampler.seed());
    }

    @Test
    void episodeLabelsAreConsistentWithOrdering() {
        Episode episode = new Episode(new int[]{10, 11, 20, 21}, new int[]{12, 22});
        assertArrayEquals(new int[]{0, 0, 1, 1}, episode.supportLabels(2));
        assertArrayEquals(new int[]{0, 1}, episode.queryLabels(1));
        assertThrows(IllegalArgumentException.class, () -> episode.supportLabels(3));
        assertThrows(IllegalArgumentException.class, () -> episode.queryLabels(0));
    }

    private static boolean isDisjoint(int[] left, int[] right) {
        for (int a : left) {
            for (int b : right) {
                if (a == b) {
                    return false;
                }
            }
        }
        return true;
    }

    private static boolean distinct(int[] values) {
        long count = Arrays.stream(values).distinct().count();
        return count == values.length;
    }
}
