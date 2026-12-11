package com.infotact.aerothread;

import java.time.Duration;
import java.time.Instant;
import java.util.concurrent.Executors;
import java.util.stream.IntStream;

public class ThreadBenchmark {
    public static void main(String[] args) {
        int taskCount = 100_000;
        Instant start = Instant.now();

        try (var executor = Executors.newVirtualThreadPerTaskExecutor()) {
            IntStream.range(0, taskCount).forEach(i -> {
                executor.submit(() -> {
                    Thread.sleep(Duration.ofSeconds(1));
                    return i;
                });
            });
        }

        Instant end = Instant.now();
        long usedMemoryMB = (Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory()) / (1024 * 1024);

        System.out.println("Completed " + taskCount + " virtual threads in: " + Duration.between(start, end).toMillis() + " ms");
        System.out.println("Memory Consumed: " + usedMemoryMB + " MB");
    }
}