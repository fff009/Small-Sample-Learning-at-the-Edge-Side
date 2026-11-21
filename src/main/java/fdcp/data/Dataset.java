package fdcp.data;

public interface Dataset {
    /** 调用方负责关闭返回 Batch 中的图像数组。 */
    Batch load(int[] indices);

    int[] labels();

    int numClasses();
}
