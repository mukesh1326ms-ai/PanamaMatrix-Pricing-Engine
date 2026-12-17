package com.infotact;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Random;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;

public class PricingEngineValidationTest {

    private static final float S0 = 100.0f;
    private static final float STRIKE = 105.0f;
    private static final float RISK_FREE_RATE = 0.05f;
    private static final float VOLATILITY = 0.20f;
    private static final float TIME_TO_MATURITY = 1.0f;

    @Test
    @DisplayName("Native C FFM Black-Scholes matches known reference price ($8.021352)")
    void testNativeAnalyticalBlackScholes() throws Throwable {
        double exactPrice = NativeMathLinker.analyticalBlackScholesCall(
                S0, STRIKE, RISK_FREE_RATE, VOLATILITY, TIME_TO_MATURITY);
        assertEquals(8.021352, exactPrice, 1e-4,
                "Analytical Black-Scholes price via FFM erfc/exp should match reference value");
    }

    @Test
    @DisplayName("Native Normal CDF satisfies N(0) = 0.5 and symmetry N(x) + N(-x) = 1")
    void testNativeNormalCdfProperties() throws Throwable {
        assertEquals(0.5, NativeMathLinker.nativeNormalCdf(0.0), 1e-12);
        double pos = NativeMathLinker.nativeNormalCdf(1.25);
        double neg = NativeMathLinker.nativeNormalCdf(-1.25);
        assertEquals(1.0, pos + neg, 1e-12);
    }

    @Test
    @DisplayName("Off-heap 256-bit SIMD Monte Carlo converges closely to analytical Black-Scholes")
    void testSimdMonteCarloMatchesAnalytical() throws Throwable {
        int numPaths = 1_000_000;
        long byteSize = (long) numPaths * Float.BYTES;
        ByteOrder order = ByteOrder.nativeOrder();

        float drift = (RISK_FREE_RATE - 0.5f * VOLATILITY * VOLATILITY) * TIME_TO_MATURITY;
        float diffusion = VOLATILITY * (float) Math.sqrt(TIME_TO_MATURITY);
        float discountFactor = (float) Math.exp(-RISK_FREE_RATE * TIME_TO_MATURITY);

        double exactBs = NativeMathLinker.analyticalBlackScholesCall(
                S0, STRIKE, RISK_FREE_RATE, VOLATILITY, TIME_TO_MATURITY);

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment zSeg = arena.allocate(byteSize);
            MemorySegment outSpotSeg = arena.allocate(byteSize);

            Random random = new Random(42);
            for (int i = 0; i < numPaths; i++) {
                zSeg.set(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES, (float) random.nextGaussian());
            }

            float simdPrice = BlackScholesSimdEngine.priceEuropeanCallSimd(
                    zSeg, outSpotSeg, numPaths, S0, STRIKE, drift, diffusion, discountFactor, order);

            assertEquals(exactBs, simdPrice, 0.05,
                    "1M-path SIMD Monte Carlo price should fall within $0.05 of analytical Black-Scholes");
        }
    }

    @Test
    @DisplayName("SIMD engine matches scalar tail/reference math for identical random paths")
    void testSimdMatchesScalarEquivalence() {
        int numPaths = 10_003; // Intentionally not divisible by 8 to exercise scalar tail loop
        long byteSize = (long) numPaths * Float.BYTES;
        ByteOrder order = ByteOrder.nativeOrder();

        float drift = (RISK_FREE_RATE - 0.5f * VOLATILITY * VOLATILITY) * TIME_TO_MATURITY;
        float diffusion = VOLATILITY * (float) Math.sqrt(TIME_TO_MATURITY);
        float discountFactor = (float) Math.exp(-RISK_FREE_RATE * TIME_TO_MATURITY);

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment zSeg = arena.allocate(byteSize);
            MemorySegment outSpotSeg = arena.allocate(byteSize);

            Random random = new Random(123);
            double scalarPayoffSum = 0.0;
            for (int i = 0; i < numPaths; i++) {
                float z = (float) random.nextGaussian();
                zSeg.set(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES, z);
                float spot = S0 * (float) Math.exp(drift + diffusion * z);
                scalarPayoffSum += Math.max(0.0f, spot - STRIKE);
            }
            double scalarPrice = discountFactor * (scalarPayoffSum / numPaths);

            float simdPrice = BlackScholesSimdEngine.priceEuropeanCallSimd(
                    zSeg, outSpotSeg, numPaths, S0, STRIKE, drift, diffusion, discountFactor, order);

            assertEquals(scalarPrice, simdPrice, 1e-3,
                    "SIMD price (including scalar tail loop) should match scalar math closely");
        }
    }

    @Test
    @DisplayName("Deep out-of-the-money call option prices near zero")
    void testDeepOutOfTheMoneyCall() throws Throwable {
        double price = NativeMathLinker.analyticalBlackScholesCall(50.0, 200.0, 0.05, 0.20, 1.0);
        assertTrue(price >= 0.0 && price < 1e-4, "Deep OTM call should be non-negative and near zero");
    }
}