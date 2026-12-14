package com.infotact;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.time.Duration;
import java.time.Instant;

public class NativeMathLinker {

    private static final MethodHandle NATIVE_ERFC;
    private static final MethodHandle NATIVE_EXP;

    static {
        try {
            // Obtain the platform native linker (Windows x64 / Linux SysV)
            Linker linker = Linker.nativeLinker();
            SymbolLookup defaultLookup = linker.defaultLookup();

            // Resolve native C runtime 'erfc' (complementary error function) and 'exp'
            FunctionDescriptor unaryDoubleDesc = FunctionDescriptor.of(
                    ValueLayout.JAVA_DOUBLE, ValueLayout.JAVA_DOUBLE);

            NATIVE_ERFC = linker.downcallHandle(
                    defaultLookup.find("erfc").orElseThrow(() ->
                            new UnsatisfiedLinkError("Native symbol 'erfc' not found")),
                    unaryDoubleDesc);

            NATIVE_EXP = linker.downcallHandle(
                    defaultLookup.find("exp").orElseThrow(() ->
                            new UnsatisfiedLinkError("Native symbol 'exp' not found")),
                    unaryDoubleDesc);

        } catch (Throwable t) {
            throw new ExceptionInInitializerError(t);
        }
    }

    /**
     * Computes exact Standard Normal Cumulative Distribution Function N(x)
     * via native C runtime erfc(): N(x) = 0.5 * erfc(-x / sqrt(2))
     */
    public static double nativeNormalCdf(double x) throws Throwable {
        double scaled = -x / Math.sqrt(2.0);
        double erfcVal = (double) NATIVE_ERFC.invokeExact(scaled);
        return 0.5 * erfcVal;
    }

    /**
     * Exact Analytical Black-Scholes European Call Option Price powered by
     * Project Panama FFM downcalls into native C math routines.
     */
    public static double analyticalBlackScholesCall(
            double s0, double strike, double riskFreeRate, double volatility, double timeToMaturity)
            throws Throwable {

        double sqrtT = Math.sqrt(timeToMaturity);
        double d1 = (Math.log(s0 / strike) + (riskFreeRate + 0.5 * volatility * volatility) * timeToMaturity)
                / (volatility * sqrtT);
        double d2 = d1 - volatility * sqrtT;

        double nd1 = nativeNormalCdf(d1);
        double nd2 = nativeNormalCdf(d2);
        double discountFactor = (double) NATIVE_EXP.invokeExact(-riskFreeRate * timeToMaturity);

        return (s0 * nd1) - (strike * discountFactor * nd2);
    }

    public static void main(String[] args) throws Throwable {
        double s0 = 100.0;
        double strike = 105.0;
        double riskFreeRate = 0.05;
        double volatility = 0.20;
        double timeToMaturity = 1.0;

        // Warm up native MethodHandle downcalls
        for (int i = 0; i < 10_000; i++) {
            analyticalBlackScholesCall(s0, strike, riskFreeRate, volatility, timeToMaturity);
        }

        Instant start = Instant.now();
        double exactPrice = analyticalBlackScholesCall(s0, strike, riskFreeRate, volatility, timeToMaturity);
        Instant end = Instant.now();

        long elapsedNanos = Duration.between(start, end).toNanos();

        System.out.println("=== PanamaMatrix Day 5: Project Panama Native C FFM Math Linker ===");
        System.out.println("FFM Linker Mode   : Linker.nativeLinker() (Zero-JNI DowncallHandle)");
        System.out.println("Bound C Symbols   : double erfc(double), double exp(double)");
        System.out.println("Option Parameters : S0=$" + s0 + ", K=$" + strike + ", r=5%, sigma=20%, T=1.0y");
        System.out.println("Exact BS Call ($) : $" + String.format("%.6f", exactPrice));
        System.out.println("Downcall Latency  : " + elapsedNanos + " ns");
    }
}