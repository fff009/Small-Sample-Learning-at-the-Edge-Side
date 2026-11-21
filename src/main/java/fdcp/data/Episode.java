package fdcp.data;

/** 一个 episode 中 support 和 query 的全局样本下标。 */
public record Episode(int[] supportIdx, int[] queryIdx) {
}
