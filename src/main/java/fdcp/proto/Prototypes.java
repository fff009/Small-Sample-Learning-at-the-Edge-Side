package fdcp.proto;

import ai.djl.ndarray.NDArray;

/** 类别均值原型与负平方欧氏距离 logits。 */
public final class Prototypes {
    private Prototypes() {
    }

    public static NDArray build(NDArray zs, int[] labels, int nWay) {
        if (zs.getShape().dimension() != 2) {
            throw new IllegalArgumentException("support features must be [N*K,D]");
        }
        if (nWay <= 0 || labels.length != zs.getShape().get(0)) {
            throw new IllegalArgumentException("support labels do not match feature rows");
        }
        int dim = (int) zs.getShape().get(1);
        float[] support = zs.toFloatArray();
        float[][] prototypes = new float[nWay][dim];
        int[] counts = new int[nWay];
        for (int i = 0; i < labels.length; i++) {
            int label = labels[i];
            if (label < 0 || label >= nWay) {
                throw new IllegalArgumentException("support label " + label + " outside 0.." + (nWay - 1));
            }
            counts[label]++;
            int row = i * dim;
            for (int d = 0; d < dim; d++) {
                prototypes[label][d] += support[row + d];
            }
        }
        for (int c = 0; c < nWay; c++) {
            if (counts[c] == 0) {
                throw new IllegalArgumentException("episode class " + c + " has no support sample");
            }
            for (int d = 0; d < dim; d++) {
                prototypes[c][d] /= counts[c];
            }
        }
        return zs.getManager().create(prototypes);
    }

    public static NDArray logits(NDArray zq, NDArray prototypes, double scale) {
        if (zq.getShape().dimension() != 2 || prototypes.getShape().dimension() != 2) {
            throw new IllegalArgumentException("query and prototypes must both be rank-2 arrays");
        }
        int qCount = (int) zq.getShape().get(0);
        int nWay = (int) prototypes.getShape().get(0);
        int dim = (int) zq.getShape().get(1);
        if (prototypes.getShape().get(1) != dim) {
            throw new IllegalArgumentException("query/prototype feature dimensions differ");
        }
        float[] query = zq.toFloatArray();
        float[] proto = prototypes.toFloatArray();
        float[][] logits = new float[qCount][nWay];
        for (int i = 0; i < qCount; i++) {
            for (int c = 0; c < nWay; c++) {
                double distance = 0.0;
                for (int d = 0; d < dim; d++) {
                    double diff = query[i * dim + d] - proto[c * dim + d];
                    distance += diff * diff;
                }
                logits[i][c] = (float) (-distance * scale);
            }
        }
        return zq.getManager().create(logits);
    }
}
