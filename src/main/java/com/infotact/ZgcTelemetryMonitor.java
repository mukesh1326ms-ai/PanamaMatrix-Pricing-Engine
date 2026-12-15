package com.infotact;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.management.GarbageCollectorMXBean;
import java.lang.management.ManagementFactory;
import java.lang.management.MemoryMXBean;
import java.lang.management.MemoryUsage;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Random;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

public class ZgcTelemetryMonitor {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_256;

    public static void main(String[] args) {
        int numPaths = 1_000_000;
        int simulationBatches = 25;
        long byteSize = (long) numPaths * Float.BYTES;
        ByteOrder nativeOrder = ByteOrder.nativeOrder();

        MemoryMXBean memoryBean = ManagementFactory.getMemoryMXBean();
        List<GarbageCollectorMXBean> gcBeans = ManagementFactory.getGarbageCollectorMXBeans();

        long gcCountBefore = getTotalGcCount(gcBeans);
        long gcTimeBeforeMs = getTotalGcTimeMs(gcBeans);
        long heapBeforeBytes = memoryBean.getHeapMemoryUsage().getUsed();

        double cumulativeOptionPrice = 0.0;

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment zSegment = arena.allocate(byteSize);
            MemorySegment spotSegment = arena.allocate(byteSize);

            Random random = new Random(42);
            for (int i = 0; i < numPaths; i++) {
                long offset = (long) i * Float.BYTES;
                zSegment.set(ValueLayout.JAVA_FLOAT, offset, (float) random.nextGaussian());
            }

            float s0 = 100.0f;
            float strike = 105.0f;
            float drift = (0.05f - 0.5f * 0.20f * 0.20f) * 1.0f;
            float diffusion = 0.20f;
            float discountFactor = (float) Math.exp(-0.05f);

            // Execute 25 consecutive 1M-path pricing batches (25 million total option paths)
            for (int batch = 0; batch < simulationBatches; batch++) {
                cumulativeOptionPrice += runSimdBatch(
                        zSegment, spotSegment, numPaths,
                        s0, strike, drift, diffusion, discountFactor, nativeOrder);
            }
        }

        long gcCountAfter = getTotalGcCount(gcBeans);
        long gcTimeAfterMs = getTotalGcTimeMs(gcBeans);
        MemoryUsage heapAfter = memoryBean.getHeapMemoryUsage();
        long heapDeltaKb = Math.max(0L, (heapAfter.getUsed() - heapBeforeBytes) / 1024L);

        System.out.println("=== PanamaMatrix Day 6: Generational ZGC & Off-Heap Telemetry ===");
        System.out.println("Total Simulated Paths : " + (numPaths * simulationBatches) + " (" + simulationBatches + " batches x 1M)");
        System.out.println("Mean Call Price ($)   : $" + String.format("%.4f", cumulativeOptionPrice / simulationBatches));
        System.out.println("Off-Heap Arena Memory : " + (byteSize * 2) / (1024 * 1024) + " MB (Reclaimed deterministically on close)");
        System.out.println("Heap Growth During Run: " + heapDeltaKb + " KB");
        System.out.println("Active GC Collectors  :");
        for (GarbageCollectorMXBean gc : gcBeans) {
            System.out.println("  - " + gc.getName()
                    + " | count=" + gc.getCollectionCount()
                    + " | time=" + gc.getCollectionTime() + " ms");
        }
        System.out.println("Delta GC Events       : " + (gcCountAfter - gcCountBefore)
                + " | Delta GC Time: " + (gcTimeAfterMs - gcTimeBeforeMs) + " ms");
    }

    private static float runSimdBatch(
            MemorySegment zSeg,
            MemorySegment outSpotSeg,
            int numPaths,
            float s0,
            float strike,
            float drift,
            float diffusion,
            float discountFactor,
            ByteOrder order) {

        FloatVector vS0 = FloatVector.broadcast(SPECIES, s0);
        FloatVector vStrike = FloatVector.broadcast(SPECIES, strike);
        FloatVector vDrift = FloatVector.broadcast(SPECIES, drift);
        FloatVector vDiffusion = FloatVector.broadcast(SPECIES, diffusion);
        FloatVector vZero = FloatVector.zero(SPECIES);
        FloatVector vSum = FloatVector.zero(SPECIES);

        int i = 0;
        int upperBound = SPECIES.loopBound(numPaths);

        for (; i < upperBound; i += SPECIES.length()) {
            long offset = (long) i * Float.BYTES;
            FloatVector vZ = FloatVector.fromMemorySegment(SPECIES, zSeg, offset, order);
            FloatVector vSpot = vS0.mul(vZ.mul(vDiffusion).add(vDrift).lanewise(VectorOperators.EXP));
            vSpot.intoMemorySegment(outSpotSeg, offset, order);
            vSum = vSum.add(vSpot.sub(vStrike).max(vZero));
        }

        float totalPayoff = vSum.reduceLanes(VectorOperators.ADD);
        for (; i < numPaths; i++) {
            long offset = (long) i * Float.BYTES;
            float z = zSeg.get(ValueLayout.JAVA_FLOAT, offset);
            float spot = s0 * (float) Math.exp(drift + diffusion * z);
            outSpotSeg.set(ValueLayout.JAVA_FLOAT, offset, spot);
            totalPayoff += Math.max(0.0f, spot - strike);
        }

        return discountFactor * (totalPayoff / numPaths);
    }

    private static long getTotalGcCount(List<GarbageCollectorMXBean> gcBeans) {
        long total = 0;
        for (GarbageCollectorMXBean gc : gcBeans) {
            if (gc.getCollectionCount() > 0) {
                total += gc.getCollectionCount();
            }
        }
        return total;
    }

    private static long getTotalGcTimeMs(List<GarbageCollectorMXBean> gcBeans) {
        long total = 0;
        for (GarbageCollectorMXBean gc : gcBeans) {
            if (gc.getCollectionTime() > 0) {
                total += gc.getCollectionTime();
            }
        }
        return total;
    }
}