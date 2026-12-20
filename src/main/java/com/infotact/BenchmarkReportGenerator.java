package com.infotact;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.io.IOException;
import java.io.PrintWriter;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.ArrayList;
import java.util.List;

public class BenchmarkReportGenerator {

    private static final String INPUT_CSV = "benchmark_results.csv";
    private static final String OUTPUT_MD = "BENCHMARK_REPORT.md";

    public record BenchmarkRow(
            String engine,
            double optionPrice,
            double analyticalBs,
            double absError,
            double avgLatencyMs,
            double throughputMps,
            double speedupVsHeap
    ) {}

    public static void main(String[] args) {
        File csvFile = new File(INPUT_CSV);
        if (!csvFile.exists()) {
            System.err.println("ERROR: '" + INPUT_CSV + "' not found.");
            System.err.println("Run com.infotact.PanamaMatrixBenchmarkSuite first to generate it.");
            return;
        }

        List<BenchmarkRow> rows = readCsv(csvFile);
        if (rows.isEmpty()) {
            System.err.println("ERROR: No benchmark rows found in '" + INPUT_CSV + "'.");
            return;
        }

        writeMarkdownReport(rows, OUTPUT_MD);
        printSummary(rows);
    }

    private static List<BenchmarkRow> readCsv(File csvFile) {
        List<BenchmarkRow> rows = new ArrayList<>();
        try (BufferedReader reader = new BufferedReader(new FileReader(csvFile))) {
            String header = reader.readLine(); // skip header
            if (header == null) {
                return rows;
            }
            String line;
            while ((line = reader.readLine()) != null) {
                line = line.trim();
                if (line.isEmpty()) {
                    continue;
                }
                String[] parts = line.split(",");
                if (parts.length < 7) {
                    continue;
                }
                rows.add(new BenchmarkRow(
                        parts[0].trim(),
                        Double.parseDouble(parts[1].trim()),
                        Double.parseDouble(parts[2].trim()),
                        Double.parseDouble(parts[3].trim()),
                        Double.parseDouble(parts[4].trim()),
                        Double.parseDouble(parts[5].trim()),
                        Double.parseDouble(parts[6].trim())
                ));
            }
        } catch (IOException | NumberFormatException e) {
            System.err.println("Failed to parse " + INPUT_CSV + ": " + e.getMessage());
        }
        return rows;
    }

    private static void writeMarkdownReport(List<BenchmarkRow> rows, String outputPath) {
        BenchmarkRow fastest = rows.get(0);
        BenchmarkRow mostAccurate = rows.get(0);

        for (BenchmarkRow row : rows) {
            if (row.avgLatencyMs() < fastest.avgLatencyMs()) {
                fastest = row;
            }
            if (row.absError() < mostAccurate.absError()) {
                mostAccurate = row;
            }
        }

        String timestamp = LocalDateTime.now().format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss"));
        double analyticalBs = rows.get(0).analyticalBs();

        try (PrintWriter out = new PrintWriter(new FileWriter(outputPath))) {
            out.println("# PanamaMatrix Benchmark Report");
            out.println();
            out.println("- **Project:** PanamaMatrix — Off-Heap Quantitative Pricing Engine (`ITS/JD/1405`)");
            out.println("- **Generated:** " + timestamp);
            out.println("- **Source CSV:** `" + INPUT_CSV + "`");
            out.printf("- **Analytical Black-Scholes Ground Truth:** `$%.6f`%n", analyticalBs);
            out.println();
            out.println("## Performance Comparison");
            out.println();
            out.println("| Execution Engine | Option Price ($) | Abs Error ($) | Avg Latency (ms) | Throughput (M paths/s) | Speedup vs Heap |");
            out.println("| :--- | ---: | ---: | ---: | ---: | ---: |");
            for (BenchmarkRow r : rows) {
                out.printf("| `%s` | $%.6f | $%.6f | %.4f | %.2f | %.2fx |%n",
                        r.engine(), r.optionPrice(), r.absError(),
                        r.avgLatencyMs(), r.throughputMps(), r.speedupVsHeap());
            }
            out.println();
            out.println("## Highlights");
            out.println();
            out.printf("- **Fastest Engine:** `%s` (`%.4f ms`, `%.2f M paths/s`, `%.2fx` vs JVM Heap Scalar)%n",
                    fastest.engine(), fastest.avgLatencyMs(), fastest.throughputMps(), fastest.speedupVsHeap());
            out.printf("- **Closest to Analytical BS:** `%s` (abs error `$%.6f`)%n",
                    mostAccurate.engine(), mostAccurate.absError());
            out.println();
            out.println("## Architecture Notes");
            out.println();
            out.println("- **Off-Heap Memory:** Java 21 FFM API (`Arena.ofConfined()` + `MemorySegment`) with deterministic deallocation.");
            out.println("- **SIMD Vectorization:** 256-bit AVX2 lanes via `jdk.incubator.vector` (`FloatVector.SPECIES_256`).");
            out.println("- **Native Math Interop:** Zero-JNI FFM downcalls to native C `erfc`/`exp` via `Linker.nativeLinker()`.");
            out.println("- **Garbage Collector:** Generational ZGC (`-XX:+UseZGC -XX:+ZGenerational`).");
            System.out.println("Markdown report generated: " + outputPath);
        } catch (IOException e) {
            System.err.println("Failed to write " + outputPath + ": " + e.getMessage());
        }
    }

    private static void printSummary(List<BenchmarkRow> rows) {
        System.out.println("=== PanamaMatrix Day 10: Benchmark Report Summary ===");
        for (BenchmarkRow r : rows) {
            System.out.printf("  %-24s | $%.6f | %7.3f ms | %6.2f M/s | %5.2fx%n",
                    r.engine(), r.optionPrice(), r.avgLatencyMs(), r.throughputMps(), r.speedupVsHeap());
        }
    }
}
