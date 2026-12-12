package com.infotact;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.time.Duration;
import java.time.Instant;
import java.util.Random;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;

public class SimdVectorPricingEngine {

    // 256-bit SIMD register holds 8 x 32-bit floats simultaneously (AVX2)
    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_256;

    public static void main(String[] args) {
        int numOptions = 1_000_000; // 1 million derivative paths
        long byteSize = (long) numOptions * Float.BYTES;
        ByteOrder nativeOrder = ByteOrder.nativeOrder();

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment spotSegment = arena.allocate(byteSize);
            MemorySegment strikeSegment = arena.allocate(byteSize);
            MemorySegment payoffSegment = arena.allocate(byteSize);

            // Populate identical mock market data off-heap (seed = 42)
            Random random = new Random(42);
            for (int i = 0; i < numOptions; i++) {
                long offset = (long) i * Float.BYTES;
                spotSegment.set(ValueLayout.JAVA_FLOAT, offset, 100.0f + (random.nextFloat() * 50.0f));
                strikeSegment.set(ValueLayout.JAVA_FLOAT, offset, 120.0f);
            }

            // Warm up JIT compiler so C2 generates native AVX2 SIMD machine instructions
            runVectorizedPricing(spotSegment, strikeSegment, payoffSegment, numOptions, nativeOrder);

            Instant start = Instant.now();

            // Execute hardware-accelerated SIMD pricing over off-heap memory
            float averagePrice = runVectorizedPricing(spotSegment, strikeSegment, payoffSegment, numOptions, nativeOrder);

            Instant end = Instant.now();
            long elapsedMicros = Duration.between(start, end).toNanos() / 1_000;
            double elapsedMs = elapsedMicros / 1000.0;

            System.out.println("=== PanamaMatrix Week 2: SIMD Vector API (256-bit AVX2) Engine ===");
            System.out.println("SIMD Vector Width : " + SPECIES.vectorBitSize() + "-bit (" + SPECIES.length() + " floats/cycle)");
            System.out.println("Off-Heap Memory   : " + (byteSize * 3) / (1024 * 1024) + " MB (Zero GC Overhead)");
            System.out.println("Simulated Options : " + numOptions);
            System.out.println("Average Payoff    : $" + String.format("%.4f", averagePrice));
            System.out.println("Execution Time    : " + String.format("%.3f", elapsedMs) + " ms (" + elapsedMicros + " µs)");
        }
    }

    private static float runVectorizedPricing(
            MemorySegment spotSeg,
            MemorySegment strikeSeg,
            MemorySegment payoffSeg,
            int numOptions,
            ByteOrder order) {

        FloatVector zeroVec = FloatVector.zero(SPECIES);
        FloatVector accVec = FloatVector.zero(SPECIES);

        int i = 0;
        int upperBound = SPECIES.loopBound(numOptions);

        // Main SIMD vectorized loop: processes 8 options per iteration
        for (; i < upperBound; i += SPECIES.length()) {
            long offset = (long) i * Float.BYTES;
            FloatVector vSpot = FloatVector.fromMemorySegment(SPECIES, spotSeg, offset, order);
            FloatVector vStrike = FloatVector.fromMemorySegment(SPECIES, strikeSeg, offset, order);

            // Single-instruction vector subtraction + branchless max(0, spot - strike)
            FloatVector vPayoff = vSpot.sub(vStrike).max(zeroVec);
            vPayoff.intoMemorySegment(payoffSeg, offset, order);

            accVec = accVec.add(vPayoff);
        }

        // Horizontal reduction across all 8 vector lanes
        float totalPayoff = accVec.reduceLanes(VectorOperators.ADD);

        // Scalar tail loop for any remaining elements not divisible by 8
        for (; i < numOptions; i++) {
            long offset = (long) i * Float.BYTES;
            float diff = spotSeg.get(ValueLayout.JAVA_FLOAT, offset) - strikeSeg.get(ValueLayout.JAVA_FLOAT, offset);
            float payoff = Math.max(0.0f, diff);
            payoffSeg.set(ValueLayout.JAVA_FLOAT, offset, payoff);
            totalPayoff += payoff;
        }

        return totalPayoff / numOptions;
    }
}