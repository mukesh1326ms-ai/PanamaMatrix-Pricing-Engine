package com.infotact;

import java.time.Duration;
import java.time.Instant;
import java.util.Random;

public class MonteCarloScalarBaseline {

    public static void main(String[] args) {
        int numOptions = 1_000_000; // 1 million derivative paths
        float[] spotPrices = new float[numOptions];
        float[] strikePrices = new float[numOptions];
        float[] payoffs = new float[numOptions];

        // Populate mock market data on the standard JVM heap
        Random random = new Random(42);
        for (int i = 0; i < numOptions; i++) {
            spotPrices[i] = 100.0f + (random.nextFloat() * 50.0f);
            strikePrices[i] = 120.0f;
        }

        Instant start = Instant.now();

        // Scalar baseline loop: calculates one option payoff at a time
        float totalPayoff = 0.0f;
        for (int i = 0; i < numOptions; i++) {
            float diff = spotPrices[i] - strikePrices[i];
            payoffs[i] = diff > 0.0f ? diff : 0.0f;
            totalPayoff += payoffs[i];
        }

        Instant end = Instant.now();
        long elapsedMs = Duration.between(start, end).toMillis();
        float averagePrice = totalPayoff / numOptions;

        System.out.println("=== PanamaMatrix Week 1: Scalar Heap Baseline ===");
        System.out.println("Simulated Options : " + numOptions);
        System.out.println("Average Payoff    : $" + String.format("%.4f", averagePrice));
        System.out.println("Execution Time    : " + elapsedMs + " ms");
    }
}