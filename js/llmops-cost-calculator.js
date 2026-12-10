(() => {
    const calculator = document.getElementById("llm-caching-cost-calculator");
    if (!calculator) return;

    const inputs = Object.fromEntries(
        Array.from(calculator.querySelectorAll("input[name]"), input => [input.name, input])
    );
    const priceInputs = new Set([inputs.inputPrice, inputs.cachedPrice, inputs.outputPrice]);
    const lastValidPrices = new Map();
    const readouts = calculator.querySelectorAll("[data-value]");
    const totals = calculator.querySelectorAll("[data-total]");
    const comparisons = calculator.querySelectorAll("[data-cost]");
    const bars = calculator.querySelectorAll("[data-bar]");
    const status = calculator.querySelector("[data-status]");
    const wholeNumber = new Intl.NumberFormat("en-US");
    const percentage = new Intl.NumberFormat("en-US", { style: "percent" });
    const dollars = new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" });

    function readPrice(input, commit = false) {
        const value = input.valueAsNumber;
        const minimum = Number(input.min);
        const maximum = Number(input.max);
        if (value >= minimum && value <= maximum) {
            lastValidPrices.set(input, value);
            return value;
        }

        const lastValid = lastValidPrices.get(input) ?? minimum;
        if (!commit) return lastValid;

        const corrected = Number.isFinite(value)
            ? Math.min(maximum, Math.max(minimum, value))
            : lastValid;
        input.value = String(corrected);
        lastValidPrices.set(input, corrected);
        return corrected;
    }

    function calculateCosts() {
        const monthlyRequests = inputs.monthlyRequests.valueAsNumber;
        const inputTokens = inputs.inputTokens.valueAsNumber;
        const outputTokens = inputs.outputTokens.valueAsNumber;
        const inputPrice = readPrice(inputs.inputPrice);
        const cachedPrice = readPrice(inputs.cachedPrice);
        const outputPrice = readPrice(inputs.outputPrice);
        const providerShare = inputs.providerCachedShare.valueAsNumber / 100;
        const remainingRequests = monthlyRequests * (1 - inputs.redisHitRate.valueAsNumber / 100);
        const fullRequestCost = (inputTokens * inputPrice + outputTokens * outputPrice) / 1_000_000;
        const blendedInputPrice = (1 - providerShare) * inputPrice + providerShare * cachedPrice;
        const blendedRequestCost = (inputTokens * blendedInputPrice + outputTokens * outputPrice) / 1_000_000;
        const baseline = monthlyRequests * fullRequestCost;
        const combined = remainingRequests * blendedRequestCost;
        const monthlySavings = baseline - combined;

        return {
            baseline,
            redis: remainingRequests * fullRequestCost,
            combined,
            "monthly-savings": monthlySavings,
            "annual-savings": monthlySavings * 12,
        };
    }

    function formatCost(cost) {
        return dollars.format(Math.abs(cost) < 0.005 ? 0 : cost);
    }

    function render(announce = false) {
        const costs = calculateCosts();
        const highestCost = Math.max(costs.baseline, costs.redis, costs.combined);

        for (const readout of readouts) {
            const input = inputs[readout.dataset.value];
            const value = input.valueAsNumber;
            const label = input === inputs.redisHitRate || input === inputs.providerCachedShare
                ? percentage.format(value / 100)
                : wholeNumber.format(value);
            readout.textContent = label;
            input.setAttribute("aria-valuetext", label);
        }

        for (const total of totals) {
            const cost = costs[total.dataset.total];
            total.textContent = formatCost(cost);
            total.classList.toggle("is-negative", cost <= -0.005);
        }

        for (const comparison of comparisons) {
            comparison.textContent = formatCost(costs[comparison.dataset.cost]);
        }

        for (const bar of bars) {
            const width = highestCost > 0 ? costs[bar.dataset.bar] / highestCost * 100 : 0;
            bar.style.width = `${width}%`;
        }

        if (announce) {
            status.textContent = `Combined monthly cost ${formatCost(costs.combined)}. Monthly savings ${formatCost(costs["monthly-savings"])}.`;
        }
    }

    calculator.addEventListener("input", () => render());
    calculator.addEventListener("change", event => {
        if (priceInputs.has(event.target)) readPrice(event.target, true);
        render(true);
    });
    calculator.addEventListener("focusout", event => {
        if (priceInputs.has(event.target)) {
            readPrice(event.target, true);
            render();
        }
    });
    render();
})();
