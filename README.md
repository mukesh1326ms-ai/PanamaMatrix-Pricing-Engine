# PanamaMatrix — Off-Heap Quantitative Pricing Engine

High-throughput quantitative option pricing engine built with Java 21+ Project Panama (`java.lang.foreign`), SIMD Vector API (`jdk.incubator.vector`), and Generational ZGC.

## Architecture & Progress
- **Week 1:** Scalar Heap Baseline (`MonteCarloScalarBaseline.java`) & Off-Heap `Arena` / `MemorySegment` Engine (`OffHeapMatrixEngine.java`)
- **Week 2:** 256-bit SIMD Vectorized Pricing Engine (`FloatVector.SPECIES_256`)
