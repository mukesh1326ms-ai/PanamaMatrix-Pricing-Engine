package com.infotact;

import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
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

public class PanamaMatrixBenchmarkSuite {

    private static final VectorSpecies<Float> SPECIES = FloatVector.SPECIES_256;
    private static final int NUM_PATHS = 1_000_000;
    private static final int WARMUP_RUNS = 40;
    private static final int MEASURED_RUNS = 20;

    public static void main(String[] args) throws Throwable {
        float s0 = 100.0f;
        float strike = 105.0f;
        float riskFreeRate = 0.05f;
        float volatility = 0.20f;
        float timeToMaturity = 1.0f;

        float drift = (riskFreeRate - 0.5f * volatility * volatility) * timeToMaturity;
        float diffusion = volatility * (float) Math.sqrt(timeToMaturity);
        float discountFactor = (float) Math.exp(-riskFreeRate * timeToMaturity);

        // 1. Exact Analytical Black-Scholes Ground Truth via Native C FFM Linker
        double exactBsPrice = NativeMathLinker.analyticalBlackScholesCall(
                s0, strike, riskFreeRate, volatility, timeToMaturity);

        // Prepare identical N(0,1) random variates (seed = 42) for Heap & Off-Heap
        float[] zHeap = new float[NUM_PATHS];
        float[] spotHeap = new float[NUM_PATHS];
        long byteSize = (long) NUM_PATHS * Float.BYTES;
        ByteOrder nativeOrder = ByteOrder.nativeOrder();

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment zOffHeap = arena.allocate(byteSize);
            MemorySegment spotOffHeap = arena.allocate(byteSize);

            Random random = new Random(42);
            for (int i = 0; i < NUM_PATHS; i++) {
                float z = (float) random.nextGaussian();
                zHeap[i] = z;
                zOffHeap.set(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES, z);
            }

            // Warm up all three execution modes so C2 JIT optimizes each path equally
            for (int w = 0; w < WARMUP_RUNS; w++) {
                runHeapScalar(zHeap, spotHeap, s0, strike, drift, diffusion, discountFactor);
                runOffHeapScalar(zOffHeap, spotOffHeap, s0, strike, drift, diffusion, discountFactor);
                BlackScholesSimdEngine.priceEuropeanCallSimd(
                        zOffHeap, spotOffHeap, NUM_PATHS, s0, strike, drift, diffusion, discountFactor, nativeOrder);
            }

            // Benchmark Mode A: Standard JVM Heap Scalar
            double heapPrice = 0.0;
            Instant t1 = Instant.now();
            for (int r = 0; r < MEASURED_RUNS; r++) {
                heapPrice = runHeapScalar(zHeap, spotHeap, s0, strike, drift, diffusion, discountFactor);
            }
            double heapAvgMs = (Duration.between(t1, Instant.now()).toNanos() / 1_000_000.0) / MEASURED_RUNS;

            // Benchmark Mode B: Off-Heap FFM Scalar
            double offHeapScalarPrice = 0.0;
            Instant t2 = Instant.now();
            for (int r = 0; r < MEASURED_RUNS; r++) {
                offHeapScalarPrice = runOffHeapScalar(zOffHeap, spotOffHeap, s0, strike, drift, diffusion, discountFactor);
            }
            double offHeapScalarAvgMs = (Duration.between(t2, Instant.now()).toNanos() / 1_000_000.0) / MEASURED_RUNS;

            // Benchmark Mode C: Off-Heap FFM + 256-bit AVX2 SIMD
            double simdPrice = 0.0;
            Instant t3 = Instant.now();
            for (int r = 0; r < MEASURED_RUNS; r++) {
                simdPrice = BlackScholesSimdEngine.priceEuropeanCallSimd(
                        zOffHeap, spotOffHeap, NUM_PATHS, s0, strike, drift, diffusion, discountFactor, nativeOrder);
            }
            double simdAvgMs = (Duration.between(t3, Instant.now()).toNanos() / 1_000_000.0) / MEASURED_RUNS;

            double heapThroughput = (NUM_PATHS / 1_000_000.0) / (heapAvgMs / 1000.0);
            double offHeapThroughput = (NUM_PATHS / 1_000_000.0) / (offHeapScalarAvgMs / 1000.0);
            double simdThroughput = (NUM_PATHS / 1_000_000.0) / (simdAvgMs / 1000.0);

            System.out.println("=====================================================================================");
            System.out.println("       PanamaMatrix Day 7: Unified Quantitative Pricing Engine Benchmark Suite       ");
            System.out.println("=====================================================================================");
            System.out.printf("Paths: %,d | Warmup: %d runs | Measured: %d runs | Analytical BS: $%.6f%n",
                    NUM_PATHS, WARMUP_RUNS, MEASURED_RUNS, exactBsPrice);
            System.out.println("-------------------------------------------------------------------------------------");
            System.out.printf("%-26s | %-10s | %-10s | %-11s | %-12s | %-8s%n",
                    "Execution Engine", "Price ($)", "Abs Error", "Avg Time", "Throughput", "Speedup");
            System.out.println("-------------------------------------------------------------------------------------");
            System.out.printf("%-26s | $%-9.4f | $%-9.5f | %7.3f ms | %7.1f M/s | %6.2fx%n",
                    "1. JVM Heap Scalar", heapPrice, Math.abs(heapPrice - exactBsPrice),
                    heapAvgMs, heapThroughput, 1.00);
            System.out.printf("%-26s | $%-9.4f | $%-9.5f | %7.3f ms | %7.1f M/s | %6.2fx%n",
                    "2. Off-Heap FFM Scalar", offHeapScalarPrice, Math.abs(offHeapScalarPrice - exactBsPrice),
                    offHeapScalarAvgMs, offHeapThroughput, heapAvgMs / offHeapScalarAvgMs);
            System.out.printf("%-26s | $%-9.4f | $%-9.5f | %7.3f ms | %7.1f M/s | %6.2fx%n",
                    "3. Off-Heap 256-bit SIMD", simdPrice, Math.abs(simdPrice - exactBsPrice),
                    simdAvgMs, simdThroughput, heapAvgMs / simdAvgMs);
            System.out.println("=====================================================================================");

            exportCsv("benchmark_results.csv", exactBsPrice,
                    heapPrice, heapAvgMs, heapThroughput,
                    offHeapScalarPrice, offHeapScalarAvgMs, offHeapThroughput,
                    simdPrice, simdAvgMs, simdThroughput);
        }
    }

    private static float runHeapScalar(
            float[] zArr, float[] outSpotArr,
            float s0, float strike, float drift, float diffusion, float discountFactor) {
        float totalPayoff = 0.0f;
        for (int i = 0; i < zArr.length; i++) {
            float spot = s0 * (float) Math.exp(drift + diffusion * zArr[i]);
            outSpotArr[i] = spot;
            totalPayoff += Math.max(0.0f, spot - strike);
        }
        return discountFactor * (totalPayoff / zArr.length);
    }

    private static float runOffHeapScalar(
            MemorySegment zSeg, MemorySegment outSpotSeg,
            float s0, float strike, float drift, float diffusion, float discountFactor) {
        float totalPayoff = 0.0f;
        for (int i = 0; i < NUM_PATHS; i++) {
            long offset = (long) i * Float.BYTES;
            float z = zSeg.get(ValueLayout.JAVA_FLOAT, offset);
            float spot = s0 * (float) Math.exp(drift + diffusion * z);
            outSpotSeg.set(ValueLayout.JAVA_FLOAT, offset, spot);
            totalPayoff += Math.max(0.0f, spot - strike);
        }
        return discountFactor * (totalPayoff / NUM_PATHS);
    }

    private static void exportCsv(
            String fileName, double exactBs,
            double heapPrice, double heapMs, double heapMps,
            double offHeapPrice, double offHeapMs, double offHeapMps,
            double simdPrice, double simdMs, double simdMps) {
        try (PrintWriter writer = new PrintWriter(new FileWriter(fileName))) {
            writer.println("Engine,OptionPrice,AnalyticalBS,AbsError,AvgLatencyMs,ThroughputMillionPathsPerSec,SpeedupVsHeap");
            writer.printf("JVM_Heap_Scalar,%.6f,%.6f,%.6f,%.4f,%.2f,%.2f%n",
                    heapPrice, exactBs, Math.abs(heapPrice - exactBs), heapMs, heapMps, 1.0);
            writer.printf("OffHeap_FFM_Scalar,%.6f,%.6f,%.6f,%.4f,%.2f,%.2f%n",
                    offHeapPrice, exactBs, Math.abs(offHeapPrice - exactBs), offHeapMs, offHeapMps, heapMs / offHeapMs);
            writer.printf("OffHeap_FFM_SIMD_256bit,%.6f,%.6f,%.6f,%.4f,%.2f,%.2f%n",
                    simdPrice, exactBs, Math.abs(simdPrice - exactBs), simdMs, simdMps, heapMs / simdMs);
            System.out.println("CSV Report Exported: " + fileName);
        } catch (IOException e) {
            System.err.println("Failed to write CSV report: " + e.getMessage());
        }
    }
}