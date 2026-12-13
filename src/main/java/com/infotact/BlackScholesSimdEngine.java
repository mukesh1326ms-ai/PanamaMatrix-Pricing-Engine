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

public class BlackScholesSimdEngine {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_256;

    public static void main(String[] args) {
        int numPaths = 1_000_000; // 1 million Monte Carlo paths
        long byteSize = (long) numPaths * Float.BYTES;
        ByteOrder nativeOrder = ByteOrder.nativeOrder();

        // Standard European Call Option parameters
        float s0 = 100.0f;           // Initial stock price ($100)
        float strike = 105.0f;       // Strike price ($105)
        float riskFreeRate = 0.05f;  // 5% annual risk-free rate
        float volatility = 0.20f;    // 20% annual volatility
        float timeToMaturity = 1.0f; // 1 year

        float drift = (riskFreeRate - 0.5f * volatility * volatility) * timeToMaturity;
        float diffusion = volatility * (float) Math.sqrt(timeToMaturity);
        float discountFactor = (float) Math.exp(-riskFreeRate * timeToMaturity);

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment zRandomSegment = arena.allocate(byteSize);
            MemorySegment terminalPriceSegment = arena.allocate(byteSize);

            // Populate 1,000,000 standard normal random variates N(0,1) off-heap
            Random random = new Random(42);
            for (int i = 0; i < numPaths; i++) {
                long offset = (long) i * Float.BYTES;
                zRandomSegment.set(ValueLayout.JAVA_FLOAT, offset, (float) random.nextGaussian());
            }

            // Warm up C2 JIT compiler (50 passes) to emit native AVX2 SIMD instructions
            for (int w = 0; w < 50; w++) {
                priceEuropeanCallSimd(zRandomSegment, terminalPriceSegment, numPaths,
                        s0, strike, drift, diffusion, discountFactor, nativeOrder);
            }

            Instant start = Instant.now();

            float optionPrice = priceEuropeanCallSimd(zRandomSegment, terminalPriceSegment, numPaths,
                    s0, strike, drift, diffusion, discountFactor, nativeOrder);

            Instant end = Instant.now();
            long elapsedMicros = Duration.between(start, end).toNanos() / 1_000;
            double elapsedMs = elapsedMicros / 1000.0;

            System.out.println("=== PanamaMatrix Day 4: SIMD Geometric Brownian Motion Engine ===");
            System.out.println("Model Parameters  : S0=$" + s0 + ", K=$" + strike + ", r=5%, sigma=20%, T=1.0y");
            System.out.println("SIMD Vector Width : " + SPECIES.vectorBitSize() + "-bit (" + SPECIES.length() + " paths/cycle)");
            System.out.println("Off-Heap Buffers  : " + (byteSize * 2) / (1024 * 1024) + " MB (Zero GC Overhead)");
            System.out.println("Monte Carlo Paths : " + numPaths);
            System.out.println("European Call ($) : $" + String.format("%.4f", optionPrice) + " (Analytical BS: ~$8.0214)");
            System.out.println("Execution Time    : " + String.format("%.3f", elapsedMs) + " ms (" + elapsedMicros + " µs)");
        }
    }

    public static float priceEuropeanCallSimd(
            MemorySegment zSeg,
            MemorySegment outPriceSeg,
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
        FloatVector vPayoffSum = FloatVector.zero(SPECIES);

        int i = 0;
        int upperBound = SPECIES.loopBound(numPaths);

        for (; i < upperBound; i += SPECIES.length()) {
            long offset = (long) i * Float.BYTES;
            FloatVector vZ = FloatVector.fromMemorySegment(SPECIES, zSeg, offset, order);

            // Geometric Brownian Motion: S_T = S0 * exp(drift + diffusion * Z)
            FloatVector vExponent = vZ.mul(vDiffusion).add(vDrift);
            FloatVector vTerminalSpot = vS0.mul(vExponent.lanewise(VectorOperators.EXP));
            vTerminalSpot.intoMemorySegment(outPriceSeg, offset, order);

            // European Call Payoff: max(0, S_T - K)
            FloatVector vPayoff = vTerminalSpot.sub(vStrike).max(vZero);
            vPayoffSum = vPayoffSum.add(vPayoff);
        }

        float totalPayoff = vPayoffSum.reduceLanes(VectorOperators.ADD);

        // Scalar tail loop for remaining paths
        for (; i < numPaths; i++) {
            long offset = (long) i * Float.BYTES;
            float z = zSeg.get(ValueLayout.JAVA_FLOAT, offset);
            float terminalSpot = s0 * (float) Math.exp(drift + diffusion * z);
            outPriceSeg.set(ValueLayout.JAVA_FLOAT, offset, terminalSpot);
            totalPayoff += Math.max(0.0f, terminalSpot - strike);
        }

        return discountFactor * (totalPayoff / numPaths);
    }
}