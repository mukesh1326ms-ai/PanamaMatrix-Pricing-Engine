package com.infotact;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.time.Duration;
import java.time.Instant;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

public class PortfolioRiskAggregator {

    public record OptionPosition(
            String ticker,
            double spot,
            double strike,
            double riskFreeRate,
            double volatility,
            double timeToMaturity,
            int contracts
    ) {}

    public static void main(String[] args) throws Throwable {
        int numPaths = 250_000;
        long byteSize = (long) numPaths * Float.BYTES;
        ByteOrder order = ByteOrder.nativeOrder();

        List<OptionPosition> portfolio = List.of(
                new OptionPosition("AAPL-C105", 100.0, 105.0, 0.05, 0.20, 1.00, 100),
                new OptionPosition("MSFT-C110", 108.0, 110.0, 0.05, 0.22, 0.75, 150),
                new OptionPosition("NVDA-C120", 115.0, 120.0, 0.05, 0.35, 0.50, 80),
                new OptionPosition("AMZN-C095", 98.0, 95.0, 0.05, 0.24, 1.00, 120),
                new OptionPosition("GOOG-C100", 102.0, 100.0, 0.05, 0.21, 0.50, 90)
        );

        double totalAnalytical = 0.0;
        double totalSimd = 0.0;
        double totalDelta = 0.0;
        double totalVega = 0.0;
        double totalRho = 0.0;

        float[] portfolioPnl = new float[numPaths];

        Instant start = Instant.now();

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment zSeg = arena.allocate(byteSize);
            MemorySegment outSpotSeg = arena.allocate(byteSize);

            Random random = new Random(42);
            for (int i = 0; i < numPaths; i++) {
                zSeg.set(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES, (float) random.nextGaussian());
            }

            System.out.println("==============================================================================================");
            System.out.println("                PanamaMatrix Day 9: Off-Heap Portfolio Risk & Greeks Aggregator               ");
            System.out.println("==============================================================================================");
            System.out.printf("%-10s | %-4s | %-11s | %-11s | %-9s | %-9s | %-9s%n",
                    "Ticker", "Qty", "BS Value", "SIMD Value", "Delta", "Vega(1%)", "Rho(1%)");
            System.out.println("----------------------------------------------------------------------------------------------");

            for (OptionPosition pos : portfolio) {
                double bsUnit = NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot(), pos.strike(), pos.riskFreeRate(), pos.volatility(), pos.timeToMaturity());

                float drift = (float) ((pos.riskFreeRate() - 0.5 * pos.volatility() * pos.volatility())
                        * pos.timeToMaturity());
                float diffusion = (float) (pos.volatility() * Math.sqrt(pos.timeToMaturity()));
                float discountFactor = (float) Math.exp(-pos.riskFreeRate() * pos.timeToMaturity());

                float simdUnit = BlackScholesSimdEngine.priceEuropeanCallSimd(
                        zSeg, outSpotSeg, numPaths,
                        (float) pos.spot(), (float) pos.strike(), drift, diffusion, discountFactor, order);

                // Central finite-difference Greeks via Native C FFM analytical pricing
                double ds = 0.01;
                double dVol = 0.01;
                double dRate = 0.0001;

                double deltaUnit = (NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot() + ds, pos.strike(), pos.riskFreeRate(), pos.volatility(), pos.timeToMaturity())
                        - NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot() - ds, pos.strike(), pos.riskFreeRate(), pos.volatility(), pos.timeToMaturity()))
                        / (2.0 * ds);

                double vega1PctUnit = (NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot(), pos.strike(), pos.riskFreeRate(), pos.volatility() + dVol, pos.timeToMaturity())
                        - NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot(), pos.strike(), pos.riskFreeRate(), pos.volatility() - dVol, pos.timeToMaturity()))
                        / 2.0;

                double rho1PctUnit = (NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot(), pos.strike(), pos.riskFreeRate() + dRate, pos.volatility(), pos.timeToMaturity())
                        - NativeMathLinker.analyticalBlackScholesCall(
                        pos.spot(), pos.strike(), pos.riskFreeRate() - dRate, pos.volatility(), pos.timeToMaturity()))
                        / (2.0 * dRate) * 0.01;

                double posBs = bsUnit * pos.contracts();
                double posSimd = simdUnit * pos.contracts();
                double posDelta = deltaUnit * pos.contracts();
                double posVega = vega1PctUnit * pos.contracts();
                double posRho = rho1PctUnit * pos.contracts();

                totalAnalytical += posBs;
                totalSimd += posSimd;
                totalDelta += posDelta;
                totalVega += posVega;
                totalRho += posRho;

                // Accumulate discounted scenario P&L across all off-heap paths for VaR / CVaR
                for (int i = 0; i < numPaths; i++) {
                    float spotT = outSpotSeg.get(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES);
                    float payoff = Math.max(0.0f, spotT - (float) pos.strike());
                    float pvPayoff = payoff * discountFactor;
                    portfolioPnl[i] += (pvPayoff - (float) bsUnit) * pos.contracts();
                }

                System.out.printf("%-10s | %4d | $%10.2f | $%10.2f | %9.2f | $%8.2f | $%8.2f%n",
                        pos.ticker(), pos.contracts(), posBs, posSimd, posDelta, posVega, posRho);
            }
        }

        // Sort P&L distribution ascending to extract tail risk percentiles
        Arrays.sort(portfolioPnl);
        int idx95 = (int) Math.floor(0.05 * numPaths);
        int idx99 = (int) Math.floor(0.01 * numPaths);

        double var95 = -portfolioPnl[idx95];
        double var99 = -portfolioPnl[idx99];

        double tailSum95 = 0.0;
        for (int i = 0; i <= idx95; i++) {
            tailSum95 += portfolioPnl[i];
        }
        double cvar95 = -(tailSum95 / (idx95 + 1));

        long elapsedMs = Duration.between(start, Instant.now()).toMillis();

        System.out.println("----------------------------------------------------------------------------------------------");
        System.out.printf("%-10s | %4s | $%10.2f | $%10.2f | %9.2f | $%8.2f | $%8.2f%n",
                "TOTAL", "", totalAnalytical, totalSimd, totalDelta, totalVega, totalRho);
        System.out.println("==============================================================================================");
        System.out.printf("Scenarios Evaluated : %,d paths x %d positions (Off-Heap Arena)%n", numPaths, portfolio.size());
        System.out.printf("95%% VaR (1-Period)  : $%,.2f%n", var95);
        System.out.printf("95%% CVaR (ES)       : $%,.2f%n", cvar95);
        System.out.printf("99%% VaR (1-Period)  : $%,.2f%n", var99);
        System.out.printf("Total Runtime       : %d ms%n", elapsedMs);
    }
}