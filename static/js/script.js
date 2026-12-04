(() => {
  const palette = {
    navy: "#17243a",
    muted: "#8792a2",
    orange: "#f47b3f",
    blue: "#5277d5",
    purple: "#8e79d6",
    green: "#36a889",
    grid: "rgba(28, 43, 64, .07)",
  };
  const modelColors = [palette.blue, palette.orange, palette.green, palette.purple, "#58a6b8"];

  const readJson = (id) => {
    const node = document.getElementById(id);
    if (!node) return null;
    try {
      return JSON.parse(node.textContent);
    } catch (error) {
      console.error(`Could not read chart data from ${id}.`, error);
      return null;
    }
  };

  const money = (value) => `₹${Number(value).toLocaleString("en-IN", { maximumFractionDigits: 0 })}`;
  const commonOptions = {
    responsive: true,
    maintainAspectRatio: false,
    animation: { duration: 650 },
    plugins: {
      legend: { display: false },
      tooltip: {
        backgroundColor: "#142238",
        titleFont: { family: "DM Sans", weight: "600" },
        bodyFont: { family: "DM Sans" },
        padding: 11,
        cornerRadius: 9,
      },
    },
    scales: {
      x: {
        grid: { display: false },
        border: { display: false },
        ticks: { color: palette.muted, font: { family: "DM Sans", size: 10 }, maxRotation: 0 },
      },
      y: {
        grid: { color: palette.grid },
        border: { display: false, dash: [3, 5] },
        ticks: { color: palette.muted, font: { family: "DM Sans", size: 10 } },
      },
    },
  };

  const drawBar = (id, labels, values, options = {}) => {
    const canvas = document.querySelector(`[data-chart-id="${id}"]`);
    if (!canvas || typeof Chart === "undefined" || !labels?.length) return;
    const horizontal = options.horizontal === true;
    const config = {
      type: options.type || "bar",
      data: {
        labels,
        datasets: [{
          data: values,
          backgroundColor: options.colors || palette.blue,
          borderRadius: options.radius ?? 6,
          borderSkipped: false,
          maxBarThickness: options.maxBarThickness || 34,
          borderWidth: 0,
          ...(options.extraDataset || {}),
        }],
      },
      options: {
        ...commonOptions,
        indexAxis: horizontal ? "y" : "x",
        scales: {
          ...commonOptions.scales,
          ...(horizontal ? {
            x: { ...commonOptions.scales.y, beginAtZero: true },
            y: { ...commonOptions.scales.x, grid: { display: false }, ticks: { ...commonOptions.scales.x.ticks, autoSkip: false } },
          } : {}),
          ...(options.scales || {}),
        },
        plugins: {
          ...commonOptions.plugins,
          tooltip: {
            ...commonOptions.plugins.tooltip,
            callbacks: options.tooltip || {},
          },
        },
      },
    };
    new Chart(canvas, config);
  };

  const drawGroupedBar = (id, labels, datasets) => {
    const canvas = document.querySelector(`[data-chart-id="${id}"]`);
    if (!canvas || typeof Chart === "undefined") return;
    new Chart(canvas, {
      type: "bar",
      data: { labels, datasets },
      options: {
        ...commonOptions,
        scales: {
          ...commonOptions.scales,
          x: { ...commonOptions.scales.x, ticks: { ...commonOptions.scales.x.ticks, maxRotation: 35 } },
          y: { ...commonOptions.scales.y, beginAtZero: true },
        },
        plugins: {
          ...commonOptions.plugins,
          legend: {
            display: true,
            position: "bottom",
            labels: { color: palette.muted, boxWidth: 9, font: { family: "DM Sans", size: 9 } },
          },
        },
      },
    });
  };

  const performance = readJson("performance-data");
  if (performance && typeof Chart !== "undefined") {
    const entries = Object.entries(performance.metrics);
    const labels = entries.map(([, metric]) => metric.name.replace(" Regressor", ""));
    drawBar(
      "cv-mae-chart",
      labels,
      entries.map(([, metric]) => metric.cv_mae),
      { colors: modelColors, tooltip: { label: (ctx) => ` Grouped CV MAE: ${money(ctx.raw)}` } },
    );
    drawBar(
      "mae-chart",
      labels,
      entries.map(([, metric]) => metric.mae),
      { colors: modelColors, tooltip: { label: (ctx) => ` Test MAE: ${money(ctx.raw)}` } },
    );
    drawBar(
      "rmse-chart",
      labels,
      entries.map(([, metric]) => metric.rmse),
      { colors: modelColors, tooltip: { label: (ctx) => ` RMSE: ${money(ctx.raw)}` } },
    );
    drawBar(
      "r2-chart",
      labels,
      entries.map(([, metric]) => metric.r2),
      {
        colors: modelColors,
        scales: { y: { ...commonOptions.scales.y, beginAtZero: false } },
        tooltip: { label: (ctx) => ` R²: ${Number(ctx.raw).toFixed(4)}` },
      },
    );
    drawGroupedBar("train-test-chart", labels, [
      { label: "Training MAE", data: entries.map(([, metric]) => metric.train_mae), backgroundColor: palette.blue, borderRadius: 5 },
      { label: "Held-out test MAE", data: entries.map(([, metric]) => metric.mae), backgroundColor: palette.orange, borderRadius: 5 },
    ]);
    const learning = performance.learning_curve;
    if (learning && document.querySelector('[data-chart-id="learning-curve-chart"]')) {
      new Chart(document.querySelector('[data-chart-id="learning-curve-chart"]'), {
        type: "line",
        data: {
          labels: learning.sizes,
          datasets: [
            { label: "Training MAE", data: learning.train_mae, borderColor: palette.blue, backgroundColor: "rgba(82,119,213,.12)", tension: .25 },
            { label: "Grouped CV MAE", data: learning.validation_mae, borderColor: palette.orange, backgroundColor: "rgba(244,123,63,.12)", tension: .25 },
          ],
        },
        options: {
          ...commonOptions,
          plugins: {
            ...commonOptions.plugins,
            legend: { display: true, position: "bottom", labels: { color: palette.muted, font: { family: "DM Sans", size: 9 } } },
            tooltip: { ...commonOptions.plugins.tooltip, callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${money(ctx.raw)}` } },
          },
          scales: {
            ...commonOptions.scales,
            x: { ...commonOptions.scales.x, title: { display: true, text: "Training rows", color: palette.muted } },
            y: { ...commonOptions.scales.y, title: { display: true, text: "MAE (₹)", color: palette.muted }, ticks: { ...commonOptions.scales.y.ticks, callback: (v) => money(v) } },
          },
        },
      });
    }
    const scatterCanvas = document.querySelector('[data-chart-id="scatter-chart"]');
    if (scatterCanvas && performance.actual_vs_predicted) {
      const points = performance.actual_vs_predicted.actual.map((actual, index) => ({
        x: actual,
        y: performance.actual_vs_predicted.predicted[index],
      }));
      const endpoints = points.reduce((range, point) => ({
        min: Math.min(range.min, point.x, point.y),
        max: Math.max(range.max, point.x, point.y),
      }), { min: Infinity, max: -Infinity });
      new Chart(scatterCanvas, {
        type: "scatter",
        data: { datasets: [
          { label: "Perfect prediction", data: [{ x: endpoints.min, y: endpoints.min }, { x: endpoints.max, y: endpoints.max }], showLine: true, pointRadius: 0, borderColor: palette.muted, borderDash: [5, 5] },
          { label: "Held-out predictions", data: points, backgroundColor: "rgba(244, 123, 63, .58)", borderColor: palette.orange, pointRadius: 4, pointHoverRadius: 6 },
        ] },
        options: {
          ...commonOptions,
          scales: {
            x: { ...commonOptions.scales.x, title: { display: true, text: "Actual price", color: palette.muted }, ticks: { ...commonOptions.scales.x.ticks, callback: (v) => money(v) } },
            y: { ...commonOptions.scales.y, title: { display: true, text: "Predicted price", color: palette.muted }, ticks: { ...commonOptions.scales.y.ticks, callback: (v) => money(v) } },
          },
          plugins: {
            ...commonOptions.plugins,
            tooltip: {
              ...commonOptions.plugins.tooltip,
              callbacks: {
                label: (ctx) => ` Actual ${money(ctx.raw.x)} · Predicted ${money(ctx.raw.y)}`,
              },
            },
          },
        },
      });
    }
    const residuals = performance.residuals || [];
    if (residuals.length) {
      const predicted = performance.actual_vs_predicted.predicted;
      const actual = performance.actual_vs_predicted.actual;
      const residualPoints = residuals.map((residual, index) => ({
        x: predicted[index],
        y: residual,
        actual: actual[index],
      }));
      const minResidual = Math.min(...residuals);
      const maxResidual = Math.max(...residuals);
      const binCount = 14;
      const width = (maxResidual - minResidual) / binCount || 1;
      const bins = Array.from({ length: binCount }, () => 0);
      residuals.forEach((value) => {
        bins[Math.min(binCount - 1, Math.floor((value - minResidual) / width))] += 1;
      });
      drawBar(
        "residual-distribution-chart",
        bins.map((_, index) => `${money(minResidual + index * width)}–${money(minResidual + (index + 1) * width)}`),
        bins,
        { colors: "rgba(142, 121, 214, .75)", maxBarThickness: 26, tooltip: { label: (ctx) => ` ${ctx.raw} held-out records` } },
      );
      const residualCanvas = document.querySelector('[data-chart-id="residual-scatter-chart"]');
      if (residualCanvas) new Chart(residualCanvas, {
        type: "scatter",
        data: { datasets: [{ label: "Held-out residuals", data: residualPoints, backgroundColor: "rgba(82,119,213,.58)", pointRadius: 3 }] },
        options: {
          ...commonOptions,
          scales: {
            x: { ...commonOptions.scales.x, title: { display: true, text: "Predicted price", color: palette.muted }, ticks: { ...commonOptions.scales.x.ticks, callback: (v) => money(v) } },
            y: { ...commonOptions.scales.y, title: { display: true, text: "Residual (actual − predicted)", color: palette.muted }, ticks: { ...commonOptions.scales.y.ticks, callback: (v) => money(v) } },
          },
          plugins: { ...commonOptions.plugins, tooltip: { ...commonOptions.plugins.tooltip, callbacks: { label: (ctx) => ` Predicted ${money(ctx.raw.x)} · residual ${money(ctx.raw.y)}` } } },
        },
      });
    }
    const importanceByModel = performance.feature_importance_by_model || {};
    const importanceFeatures = [...new Set(Object.values(importanceByModel).flatMap((model) => model.labels))].slice(0, 10);
    const importanceDatasets = Object.entries(importanceByModel).map(([key, model], index) => {
      const values = Object.fromEntries(model.labels.map((label, valueIndex) => [label, model.values[valueIndex]]));
      return {
        label: model.name,
        data: importanceFeatures.map((label) => values[label] || 0),
        backgroundColor: modelColors[index % modelColors.length],
        borderRadius: 4,
      };
    });
    drawGroupedBar("importance-comparison-chart", importanceFeatures, importanceDatasets);
    const importance = performance.feature_importance;
    drawBar("importance-chart", importance?.labels, importance?.values, {
      horizontal: true,
      colors: "rgba(82, 119, 213, .78)",
      maxBarThickness: 15,
      tooltip: { label: (ctx) => ` MAE increase when shuffled: ${money(ctx.raw)}` },
    });
  }

  const shapSummary = readJson("shap-summary-data");
  const shapCanvas = document.querySelector('[data-chart-id="shap-summary"]');
  if (shapSummary?.summary_points?.length && shapCanvas && typeof Chart !== "undefined") {
    const featureValues = shapSummary.summary_features.map((_, index) =>
      shapSummary.summary_points.filter((point) => point.feature_index === index && point.value_numeric !== null)
        .map((point) => point.value_numeric),
    );
    const points = shapSummary.summary_points.map((point, pointIndex) => {
      const values = featureValues[point.feature_index];
      const min = values.length ? Math.min(...values) : 0;
      const max = values.length ? Math.max(...values) : 0;
      const normalized = point.value_numeric === null || max === min
        ? .5
        : (point.value_numeric - min) / (max - min);
      return {
        x: point.shap_value,
        y: point.feature_index + (((pointIndex * 7) % 11) - 5) * .025,
        feature: point.feature,
        value: point.value,
        backgroundColor: `rgba(${Math.round(65 + normalized * 180)}, ${Math.round(115 - normalized * 45)}, ${Math.round(210 - normalized * 130)}, .72)`,
      };
    });
    new Chart(shapCanvas, {
      type: "scatter",
      data: { datasets: [{ label: "SHAP value", data: points, pointRadius: 3, pointBackgroundColor: points.map((point) => point.backgroundColor) }] },
      options: {
        ...commonOptions,
        indexAxis: "y",
        scales: {
          x: { ...commonOptions.scales.x, title: { display: true, text: `SHAP value (${shapSummary.output_scale})`, color: palette.muted } },
          y: { ...commonOptions.scales.y, reverse: true, min: -.5, max: shapSummary.summary_features.length - .5, ticks: { stepSize: 1, callback: (value) => shapSummary.summary_features[value] || "", autoSkip: false } },
        },
        plugins: {
          ...commonOptions.plugins,
          tooltip: { ...commonOptions.plugins.tooltip, callbacks: { label: (ctx) => ` ${ctx.raw.feature}: ${ctx.raw.value} · SHAP ${Number(ctx.raw.x).toFixed(4)}` } },
        },
      },
    });
  }

  const analysis = readJson("analysis-data");
  if (analysis && typeof Chart !== "undefined") {
    drawBar("analysis-price", analysis.price?.labels, analysis.price?.values, {
      colors: "rgba(244, 123, 63, .78)",
      tooltip: { label: (ctx) => ` ${ctx.raw.toLocaleString()} listings` },
    });
    if (analysis.fuel?.labels?.length) {
      const canvas = document.querySelector('[data-chart-id="analysis-fuel"]');
      if (canvas) new Chart(canvas, {
        type: "doughnut",
        data: {
          labels: analysis.fuel.labels,
          datasets: [{ data: analysis.fuel.values, backgroundColor: [palette.orange, palette.blue, palette.green, palette.purple, "#e5b64b", "#58a6b8"], borderWidth: 3, borderColor: "#fff", hoverOffset: 5 }],
        },
        options: { responsive: true, maintainAspectRatio: false, cutout: "68%", plugins: { ...commonOptions.plugins, legend: { display: true, position: "bottom", labels: { usePointStyle: true, boxWidth: 7, padding: 17, color: palette.muted, font: { family: "DM Sans", size: 11 } } } } },
      });
    }
    drawBar("analysis-brand", analysis.brand?.labels, analysis.brand?.values, {
      horizontal: true,
      colors: "rgba(82, 119, 213, .78)",
      maxBarThickness: 16,
      tooltip: { label: (ctx) => ` ${ctx.raw.toLocaleString()} listings` },
    });
    drawBar("analysis-year", analysis.year?.labels, analysis.year?.values, {
      colors: "rgba(54, 168, 137, .75)",
      maxBarThickness: 28,
      tooltip: { label: (ctx) => ` ${ctx.raw.toLocaleString()} listings` },
    });
    drawBar("analysis-distance", analysis.distance?.labels, analysis.distance?.values, {
      colors: "rgba(142, 121, 214, .75)",
      maxBarThickness: 28,
      tooltip: { label: (ctx) => ` ${ctx.raw.toLocaleString()} listings` },
    });
  }

  const homeData = readJson("home-chart-data");
  drawBar("home-price", homeData?.labels, homeData?.values, {
    colors: "rgba(244, 123, 63, .76)",
    maxBarThickness: 22,
    tooltip: { label: (ctx) => ` ${ctx.raw.toLocaleString()} listings` },
  });

  const menuToggle = document.getElementById("menuToggle");
  const sidebar = document.getElementById("sidebar");
  menuToggle?.addEventListener("click", () => sidebar?.classList.toggle("sidebar-open"));
  document.addEventListener("click", (event) => {
    if (sidebar?.classList.contains("sidebar-open") &&
        !sidebar.contains(event.target) && !menuToggle?.contains(event.target)) {
      sidebar.classList.remove("sidebar-open");
    }
  });

  const form = document.querySelector("[data-prediction-form]");
  const errorBox = document.getElementById("predictionError");
  const resultCard = document.getElementById("predictionResult");
  const predictButton = document.getElementById("predictButton");
  const whyPricePanel = document.getElementById("whyPricePanel");
  const distributionWarning = document.getElementById("distributionWarning");
  const similarVehicles = document.getElementById("similarVehicles");
  const reportLink = document.getElementById("predictionReportLink");
  form?.addEventListener("reset", () => {
    if (errorBox) {
      errorBox.hidden = true;
      errorBox.textContent = "";
    }
    resultCard?.classList.remove("has-result");
    resultCard?.querySelector(".result-placeholder")?.removeAttribute("hidden");
    resultCard?.querySelector(".result-success")?.setAttribute("hidden", "");
    const predictionRange = document.getElementById("predictionRange");
    const predictionConfidence = document.getElementById("predictionConfidence");
    if (predictionRange) predictionRange.textContent = "—";
    if (predictionConfidence) predictionConfidence.textContent = "Estimate based on the training data. Actual market prices may vary.";
    if (whyPricePanel) whyPricePanel.hidden = true;
    if (distributionWarning) {
      distributionWarning.hidden = true;
      distributionWarning.replaceChildren();
    }
    if (similarVehicles) similarVehicles.replaceChildren();
    if (reportLink) {
      reportLink.hidden = true;
      reportLink.removeAttribute("href");
    }
    const waterfall = document.querySelector('[data-chart-id="shap-waterfall"]');
    if (waterfall && Chart.getChart(waterfall)) Chart.getChart(waterfall).destroy();
  });
  form?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!form.reportValidity()) return;
    if (errorBox) errorBox.hidden = true;
    predictButton.disabled = true;
    predictButton.innerHTML = '<span class="button-spinner"></span> Calculating...';
    const fields = Object.fromEntries(
      [...form.querySelectorAll("[name]")].filter((field) => field.name !== "model")
        .map((field) => [field.name, field.value]),
    );
    try {
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: document.getElementById("modelSelect").value, features: fields }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "The prediction request failed.");
      document.getElementById("predictedPrice").textContent = result.formatted_price;
      document.getElementById("predictedModel").textContent = result.model_name;
      document.getElementById("predictionRange").textContent =
        `${money(result.lower_estimate)} – ${money(result.upper_estimate)}`;
      document.getElementById("predictionConfidence").textContent = result.confidence_note;
      if (reportLink) {
        reportLink.href = result.report_url;
        reportLink.hidden = false;
      }
      const explanation = result.explanation;
      document.getElementById("shapScaleNote").textContent =
        `Contribution scale: ${explanation.output_scale}; positive pushes up, negative pushes down`;
      const waterfall = document.querySelector('[data-chart-id="shap-waterfall"]');
      if (waterfall && Chart.getChart(waterfall)) Chart.getChart(waterfall).destroy();
      if (waterfall && explanation.features.length) {
        const factors = explanation.features.slice(0, 8);
        new Chart(waterfall, {
          type: "bar",
          data: {
            labels: factors.map((item) => `${item.feature}: ${item.value}`),
            datasets: [{
              data: factors.map((item) => item.contribution),
              backgroundColor: factors.map((item) => item.contribution >= 0 ? "rgba(54,168,137,.78)" : "rgba(244,123,63,.78)"),
              borderRadius: 5,
            }],
          },
          options: {
            ...commonOptions,
            indexAxis: "y",
            scales: {
              x: { ...commonOptions.scales.x, title: { display: true, text: `SHAP value (${explanation.output_scale})`, color: palette.muted } },
              y: { ...commonOptions.scales.y, grid: { display: false }, ticks: { ...commonOptions.scales.y.ticks, autoSkip: false } },
            },
            plugins: { ...commonOptions.plugins, tooltip: { ...commonOptions.plugins.tooltip, callbacks: { label: (ctx) => ` Contribution: ${Number(ctx.raw).toFixed(4)} (${ctx.raw >= 0 ? "raises" : "lowers"} output)` } } },
          },
        });
      }
      if (similarVehicles) {
        similarVehicles.replaceChildren();
        result.similar_vehicles.forEach((car) => {
          const item = document.createElement("article");
          item.className = "similar-vehicle";
          const title = document.createElement("strong");
          title.textContent = [car.brand, car.variant || car.model].filter(Boolean).join(" ");
          const details = document.createElement("small");
          details.textContent = [car.year, car.fuel, car.distance != null ? `${Number(car.distance).toLocaleString("en-IN")} km` : null, car.city].filter(Boolean).join(" · ");
          const price = document.createElement("span");
          price.textContent = `${money(car.listed_price)} · ${car.similarity.toFixed(0)}% similar`;
          item.append(title, details, price);
          similarVehicles.append(item);
        });
      }
      if (distributionWarning) {
        distributionWarning.replaceChildren();
        if (result.distribution_flags.length) {
          const heading = document.createElement("strong");
          heading.textContent = "Outside training-data distribution";
          const list = document.createElement("ul");
          result.distribution_flags.forEach((flag) => {
            const item = document.createElement("li");
            item.textContent = `${flag.feature}: ${flag.reason}`;
            list.append(item);
          });
          distributionWarning.append(heading, list);
          distributionWarning.hidden = false;
        } else {
          distributionWarning.hidden = true;
        }
      }
      if (whyPricePanel) whyPricePanel.hidden = false;
      resultCard?.classList.add("has-result");
      resultCard?.querySelector(".result-placeholder")?.setAttribute("hidden", "");
      resultCard?.querySelector(".result-success")?.removeAttribute("hidden");
    } catch (error) {
      if (errorBox) {
        errorBox.textContent = error.message || "Unable to generate a prediction.";
        errorBox.hidden = false;
      }
    } finally {
      predictButton.disabled = false;
      predictButton.innerHTML = 'Generate estimate <i class="bi bi-arrow-right"></i>';
    }
  });

  const recommendationForm = document.querySelector("[data-recommendation-form]");
  const recommendationError = document.getElementById("recommendationError");
  const recommendationList = document.getElementById("recommendationList");
  const recommendationPlaceholder = document.getElementById("recommendationPlaceholder");
  const recommendationCount = document.getElementById("recommendationCount");
  const recommendationButton = document.getElementById("recommendButton");
  recommendationForm?.addEventListener("reset", () => {
    if (recommendationError) {
      recommendationError.hidden = true;
      recommendationError.textContent = "";
    }
    if (recommendationList) recommendationList.replaceChildren();
    if (recommendationPlaceholder) recommendationPlaceholder.hidden = false;
    if (recommendationCount) {
      recommendationCount.textContent = "Your shortlist";
      recommendationCount.removeAttribute("title");
    }
  });
  recommendationForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!recommendationForm.reportValidity()) return;
    if (recommendationError) recommendationError.hidden = true;
    recommendationButton.disabled = true;
    recommendationButton.innerHTML = '<span class="button-spinner"></span> Finding matches...';
    const preferences = Object.fromEntries(
      [...recommendationForm.querySelectorAll("[name]")].map((field) => [field.name, field.value]),
    );
    try {
      const response = await fetch("/api/recommendations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(preferences),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Could not find recommendations.");
      const minimumPrice =
        preferences.min_price !== "" ? money(preferences.min_price) : null;
      const maximumPrice =
        preferences.max_price !== "" ? money(preferences.max_price) : null;
      recommendationList.replaceChildren();
      recommendationPlaceholder.hidden = result.recommendations.length > 0;
      recommendationCount.textContent = result.count
        ? `${result.recommendations.length} of ${result.count} matching cars`
        : "No matching cars";
      if (!result.count) {
        recommendationPlaceholder.querySelector("p").textContent =
          "No listings match this price range and these preferences. Try widening your filters.";
      }
      result.recommendations.forEach((car) => {
        const card = document.createElement("article");
        card.className = "recommendation-card";
        const heading = document.createElement("div");
        heading.className = "recommendation-card-heading";
        const title = document.createElement("h4");
        title.textContent = [car.brand, car.variant || car.model].filter(Boolean).join(" ");
        const value = document.createElement("span");
        value.className = `recommendation-value value-${car.value_label.toLowerCase().replaceAll(" ", "-")}`;
        value.textContent = car.value_label;
        heading.append(title, value);

        const details = document.createElement("p");
        details.className = "recommendation-details";
        details.textContent = [
          car.year,
          car.fuel,
          car.transmission,
          car.distance != null ? `${Number(car.distance).toLocaleString("en-IN")} km` : null,
          car.city,
        ].filter((item) => item !== null && item !== "").join(" · ");

        const prices = document.createElement("div");
        prices.className = "recommendation-prices";
        const listingPrice = document.createElement("div");
        listingPrice.innerHTML = "<small>DATASET LISTED PRICE</small>";
        const listingAmount = document.createElement("strong");
        listingAmount.textContent = money(car.listed_price);
        listingPrice.append(listingAmount);
        const estimatedPrice = document.createElement("div");
        estimatedPrice.innerHTML = "<small>MODEL ESTIMATE</small>";
        const estimatedAmount = document.createElement("strong");
        estimatedAmount.textContent = money(car.estimated_price);
        estimatedPrice.append(estimatedAmount);
        prices.append(listingPrice, estimatedPrice);

        const range = document.createElement("p");
        range.className = "recommendation-range";
        range.textContent =
          `Listed price is ${Math.abs(car.price_vs_estimate_percent).toFixed(1)}% ` +
          `${car.price_vs_estimate_percent >= 0 ? "below" : "above"} the model estimate. ` +
          `Typical 90% error range: ${money(car.lower_estimate)} – ${money(car.upper_estimate)}.`;
        card.append(heading, details, prices, range);
        recommendationList.append(card);
      });
      if (recommendationCount && result.count) {
        const rangeDescription = [minimumPrice, maximumPrice]
          .filter(Boolean)
          .join(" – ");
        if (rangeDescription) recommendationCount.title = `Price range: ${rangeDescription}`;
      }
    } catch (error) {
      if (recommendationError) {
        recommendationError.textContent = error.message || "Unable to find recommendations.";
        recommendationError.hidden = false;
      }
    } finally {
      recommendationButton.disabled = false;
      recommendationButton.innerHTML = 'Show matching cars <i class="bi bi-arrow-right"></i>';
    }
  });

  const compareForm = document.querySelector("[data-compare-form]");
  const compareError = document.getElementById("compareError");
  const compareButton = document.getElementById("compareButton");
  compareForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!compareForm.reportValidity()) return;
    const recordIds = [...compareForm.querySelectorAll('[name="record_id"]')]
      .map((field) => field.value)
      .filter(Boolean);
    if (recordIds.length < 2) {
      compareError.textContent = "Select at least two cars to compare.";
      compareError.hidden = false;
      return;
    }
    if (new Set(recordIds).size !== recordIds.length) {
      compareError.textContent = "Choose a different listing for each car.";
      compareError.hidden = false;
      return;
    }
    compareError.hidden = true;
    compareButton.disabled = true;
    compareButton.innerHTML = '<span class="button-spinner"></span> Comparing...';
    try {
      const response = await fetch("/api/compare", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ record_ids: recordIds }),
      });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Could not compare cars.");
      const resultsPanel = document.getElementById("compareResults");
      resultsPanel.hidden = false;
      document.getElementById("compareModel").textContent = `Predictions by ${result.model_name}`;
      const summary = document.getElementById("compareSummary");
      summary.replaceChildren();
      [
        ["Lowest estimate", result.summary.lowest_estimate],
        ["Newest", result.summary.newest],
        ["Lowest mileage", result.summary.lowest_mileage],
      ].forEach(([label, value]) => {
        const card = document.createElement("div");
        card.className = "compare-summary-card";
        const caption = document.createElement("small");
        caption.textContent = label;
        const text = document.createElement("strong");
        text.textContent = value;
        card.append(caption, text);
        summary.append(card);
      });
      const headers = ["Specification", ...result.cars.map((car) => `${car.brand} ${car.model}`)];
      const head = document.getElementById("compareHead");
      head.replaceChildren();
      const headerRow = document.createElement("tr");
      headers.forEach((value) => {
        const cell = document.createElement("th");
        cell.textContent = value;
        headerRow.append(cell);
      });
      head.append(headerRow);
      const fields = [
        ["Variant", "variant"],
        ["Manufacturing year", "year"],
        ["Kilometres driven", "distance", (value) => value == null ? "Not available" : `${Number(value).toLocaleString("en-IN")} km`],
        ["Fuel type", "fuel"],
        ["Transmission", "transmission", (value) => value || "Not available in dataset"],
        ["Dataset listed price", "listed_price", money],
        ["Predicted resale price", "predicted_price", money],
        ["Lower estimate", "lower_estimate", money],
        ["Upper estimate", "upper_estimate", money],
      ];
      const body = document.getElementById("compareBody");
      body.replaceChildren();
      fields.forEach(([label, key, format = (value) => value ?? "Not available in dataset"]) => {
        const row = document.createElement("tr");
        const title = document.createElement("th");
        title.textContent = label;
        row.append(title);
        result.cars.forEach((car) => {
          const cell = document.createElement("td");
          cell.textContent = format(car[key]);
          row.append(cell);
        });
        body.append(row);
      });
      const chartCanvas = document.querySelector('[data-chart-id="compare-price-chart"]');
      if (chartCanvas && Chart.getChart(chartCanvas)) Chart.getChart(chartCanvas).destroy();
      if (chartCanvas) new Chart(chartCanvas, {
        type: "bar",
        data: {
          labels: result.cars.map((car) => `${car.brand} ${car.model}`),
          datasets: [
            { label: "Dataset listed price", data: result.cars.map((car) => car.listed_price), backgroundColor: palette.blue, borderRadius: 5 },
            { label: "Lower estimate", data: result.cars.map((car) => car.lower_estimate), backgroundColor: "rgba(54,168,137,.42)", borderRadius: 5 },
            { label: "Predicted price", data: result.cars.map((car) => car.predicted_price), backgroundColor: palette.orange, borderRadius: 5 },
            { label: "Upper estimate", data: result.cars.map((car) => car.upper_estimate), backgroundColor: "rgba(244,123,63,.32)", borderRadius: 5 },
          ],
        },
        options: {
          ...commonOptions,
          scales: {
            ...commonOptions.scales,
            y: { ...commonOptions.scales.y, beginAtZero: true, ticks: { ...commonOptions.scales.y.ticks, callback: (v) => money(v) } },
          },
          plugins: {
            ...commonOptions.plugins,
            legend: { display: true, position: "bottom", labels: { color: palette.muted, font: { family: "DM Sans", size: 9 } } },
            tooltip: { ...commonOptions.plugins.tooltip, callbacks: { label: (ctx) => ` ${ctx.dataset.label}: ${money(ctx.raw)}` } },
          },
        },
      });
      resultsPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
      compareError.textContent = error.message || "Unable to compare cars.";
      compareError.hidden = false;
    } finally {
      compareButton.disabled = false;
      compareButton.innerHTML = 'Compare selected cars <i class="bi bi-arrow-right"></i>';
    }
  });

  document.querySelectorAll(".delete-history-record").forEach((button) => {
    button.addEventListener("click", async () => {
      if (!window.confirm("Delete this prediction record?")) return;
      button.disabled = true;
      try {
        const response = await fetch(`/api/history/${button.dataset.recordId}`, { method: "DELETE" });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Could not delete the prediction.");
        window.location.reload();
      } catch (error) {
        const toast = document.getElementById("historyToast");
        if (toast) {
          toast.textContent = error.message || "Could not delete the prediction.";
          toast.hidden = false;
        }
        button.disabled = false;
      }
    });
  });

  const clearButton = document.getElementById("clearHistory");
  clearButton?.addEventListener("click", async () => {
    if (!window.confirm("Clear all saved prediction history? This cannot be undone.")) return;
    clearButton.disabled = true;
    try {
      const response = await fetch("/api/history", { method: "DELETE" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "Could not clear prediction history.");
      window.location.reload();
    } catch (error) {
      const toast = document.getElementById("historyToast");
      if (toast) {
        toast.textContent = error.message;
        toast.hidden = false;
      }
      clearButton.disabled = false;
    }
  });
})();
