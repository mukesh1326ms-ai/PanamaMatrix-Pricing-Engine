package com.infotact;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.time.Duration;
import java.time.Instant;
import java.util.Random;

public class OffHeapMatrixEngine {

    public static void main(String[] args) {
        int numOptions = 1_000_000; // 1 million derivative paths
        long byteSize = (long) numOptions * Float.BYTES; // 4 MB per off-heap buffer

        // Arena.ofConfined() allocates native RAM outside the JVM heap and frees it immediately at block end
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment spotSegment = arena.allocate(byteSize);
            MemorySegment strikeSegment = arena.allocate(byteSize);
            MemorySegment payoffSegment = arena.allocate(byteSize);

            // Write raw float market data directly into off-heap MemorySegments
            Random random = new Random(42);
            for (int i = 0; i < numOptions; i++) {
                long offset = (long) i * Float.BYTES;
                spotSegment.set(ValueLayout.JAVA_FLOAT, offset, 100.0f + (random.nextFloat() * 50.0f));
                strikeSegment.set(ValueLayout.JAVA_FLOAT, offset, 120.0f);
            }

            Instant start = Instant.now();

            // Read and compute payoffs strictly off-heap (zero heap object allocation)
            float totalPayoff = 0.0f;
            for (int i = 0; i < numOptions; i++) {
                long offset = (long) i * Float.BYTES;
                float spot = spotSegment.get(ValueLayout.JAVA_FLOAT, offset);
                float strike = strikeSegment.get(ValueLayout.JAVA_FLOAT, offset);
                float diff = spot - strike;
                float payoff = diff > 0.0f ? diff : 0.0f;
                payoffSegment.set(ValueLayout.JAVA_FLOAT, offset, payoff);
                totalPayoff += payoff;
            }

            Instant end = Instant.now();
            long elapsedMs = Duration.between(start, end).toMillis();
            float averagePrice = totalPayoff / numOptions;

            System.out.println("=== PanamaMatrix Week 1: Off-Heap MemorySegment Engine ===");
            System.out.println("Off-Heap Allocated: " + (byteSize * 3) / (1024 * 1024) + " MB (Outside JVM Heap)");
            System.out.println("Simulated Options : " + numOptions);
            System.out.println("Average Payoff    : $" + String.format("%.4f", averagePrice));
            System.out.println("Execution Time    : " + elapsedMs + " ms");
        }
        System.out.println("Arena Status      : Closed (Off-heap memory returned to OS without GC)");
    }
}