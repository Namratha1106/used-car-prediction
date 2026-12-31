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
  const configureBrandModelOptions = (form, configurationId) => {
    if (!form) return;
    const configuration = readJson(configurationId);
    if (!configuration) return;
    const brandField = [...form.elements].find(
      (field) => field.name === configuration.brand_field,
    );
    const modelField = [...form.elements].find(
      (field) => field.name === configuration.model_field,
    );
    if (!brandField || !modelField) return;

    const modelList = modelField.list;
    const allModels = modelField.tagName === "SELECT"
      ? [...modelField.options]
          .filter((option) => option.value)
          .map((option) => option.value)
      : [...(modelList?.options || [])].map((option) => option.value);
    const setModelOptions = (models) => {
      if (modelField.tagName === "SELECT") {
        [...modelField.options]
          .filter((option) => option.value)
          .forEach((option) => option.remove());
        models.forEach((model) => {
          const option = document.createElement("option");
          option.value = model;
          option.textContent = model;
          modelField.append(option);
        });
      } else if (modelList) {
        modelList.replaceChildren(
          ...models.map((model) => {
            const option = document.createElement("option");
            option.value = model;
            return option;
          }),
        );
      }
      if (
        modelField.value &&
        !models.some(
          (model) =>
            model.toLocaleLowerCase() ===
            modelField.value.trim().toLocaleLowerCase(),
        )
      ) {
        modelField.value = "";
      }
    };
    const updateModelsForBrand = () => {
      const brand = brandField.value.trim().toLocaleLowerCase();
      const models = brand
        ? configuration.models_by_brand[brand] || []
        : allModels;
      setModelOptions(models);
    };
    brandField.addEventListener("change", updateModelsForBrand);
    brandField.addEventListener("input", updateModelsForBrand);
    form.addEventListener("reset", () => {
      window.setTimeout(() => {
        modelField.value = "";
        brandField.dispatchEvent(new Event("change"));
      }, 0);
    });
  };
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
  configureBrandModelOptions(form, "prediction-brand-model-options");
  const errorBox = document.getElementById("predictionError");
  const resultCard = document.getElementById("predictionResult");
  const predictButton = document.getElementById("predictButton");
  const predictionFormula = document.getElementById("predictionFormula");
  const predictionCalculationValues = document.getElementById("predictionCalculationValues");
  const predictionCalculationDetails = document.getElementById("predictionCalculationDetails");
  const predictionCalculationDetailsSummary = document.getElementById("predictionCalculationDetailsSummary");
  const predictionCalculationDetailsBody = document.getElementById("predictionCalculationDetailsBody");
  const predictionCalculationNote = document.getElementById("predictionCalculationNote");
  const savedStatus = document.getElementById("predictionSavedStatus");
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
    if (savedStatus) savedStatus.hidden = true;
    const predictionRange = document.getElementById("predictionRange");
    const predictionConfidence = document.getElementById("predictionConfidence");
    if (predictionRange) predictionRange.textContent = "—";
    if (predictionConfidence) predictionConfidence.textContent = "Estimate based on the training data. Actual market prices may vary.";
    if (predictionFormula) predictionFormula.textContent = "";
    if (predictionCalculationValues) predictionCalculationValues.replaceChildren();
    if (predictionCalculationDetails) {
      predictionCalculationDetails.hidden = true;
      predictionCalculationDetails.open = false;
    }
    if (predictionCalculationDetailsSummary) {
      predictionCalculationDetailsSummary.textContent = "";
    }
    if (predictionCalculationDetailsBody) {
      predictionCalculationDetailsBody.replaceChildren();
    }
    if (predictionCalculationNote) predictionCalculationNote.textContent = "";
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
      if (savedStatus) savedStatus.hidden = false;
      if (reportLink) {
        reportLink.href = result.report_url;
        reportLink.hidden = false;
      }
      const explanation = result.explanation;
      document.getElementById("shapScaleNote").textContent =
        `Contribution scale: ${explanation.output_scale}; positive pushes up, negative pushes down`;
      const calculation = result.calculation;
      const isLogPrice = calculation.is_log_price;
      const preciseMoney = (value) =>
        `${value < 0 ? "-" : ""}₹${Math.abs(value).toLocaleString("en-IN", {
          minimumFractionDigits: 2,
          maximumFractionDigits: 2,
        })}`;
      const modelOutputText = (value) =>
        isLogPrice ? Number(value).toFixed(6) : preciseMoney(Number(value));
      const signedModelOutputText = (value) =>
        `${value > 0 ? "+" : ""}${modelOutputText(value)}`;
      predictionCalculationValues.replaceChildren();
      predictionCalculationDetails.hidden = true;
      predictionCalculationDetails.open = false;
      predictionCalculationDetailsBody.replaceChildren();
      const addCalculationValue = (label, value) => {
        const item = document.createElement("div");
        item.className = "prediction-calculation-value";
        const itemLabel = document.createElement("span");
        itemLabel.textContent = label;
        const itemValue = document.createElement("strong");
        itemValue.textContent = value;
        item.append(itemLabel, itemValue);
        predictionCalculationValues.append(item);
      };
      const showCalculationDetails = (summary, content) => {
        predictionCalculationDetailsSummary.textContent = summary;
        predictionCalculationDetailsBody.append(content);
        predictionCalculationDetails.hidden = false;
      };
      const renderTable = (headers, rows) => {
        const wrapper = document.createElement("div");
        wrapper.className = "calculation-table-scroll";
        const table = document.createElement("table");
        table.className = "calculation-terms-table";
        const head = document.createElement("thead");
        const headerRow = document.createElement("tr");
        headers.forEach((text) => {
          const cell = document.createElement("th");
          cell.textContent = text;
          headerRow.append(cell);
        });
        head.append(headerRow);
        const body = document.createElement("tbody");
        rows.forEach((row) => {
          const tableRow = document.createElement("tr");
          row.forEach((text) => {
            const cell = document.createElement("td");
            cell.textContent = text;
            tableRow.append(cell);
          });
          body.append(tableRow);
        });
        table.append(head, body);
        wrapper.append(table);
        return wrapper;
      };

      if (calculation.kind === "linear_regression") {
        const sumOfTerms = calculation.terms.reduce(
          (sum, term) => sum + Number(term.contribution),
          0,
        );
        predictionFormula.textContent =
          `Linear regression: output = intercept + sum(coefficient x transformed input)` +
          (isLogPrice ? "; resale value = exp(output)" : "; resale value = output");
        addCalculationValue("Intercept", modelOutputText(calculation.intercept));
        addCalculationValue("Sum of coefficient x input terms", signedModelOutputText(sumOfTerms));
        addCalculationValue(
          isLogPrice ? "Resale value after exp()" : "Predicted resale value",
          money(result.predicted_price),
        );
        const headers = ["Transformed feature", "Input", "Coefficient", "Contribution"];
        const rows = calculation.terms.map((term) => [
          term.feature.replace(/^(numeric|categorical)__/, ""),
          Number(term.input).toFixed(5),
          Number(term.coefficient).toFixed(5),
          signedModelOutputText(Number(term.contribution)),
        ]);
        showCalculationDetails(
          `Show ${calculation.terms.length} coefficient calculations`,
          renderTable(headers, rows),
        );
        predictionCalculationNote.textContent =
          "The model standardizes numeric inputs and one-hot encodes categories before applying these learned coefficients.";
      } else if (calculation.kind === "decision_tree") {
        predictionFormula.textContent =
          `Decision tree: output = average training price stored at the reached leaf` +
          (isLogPrice ? "; resale value = exp(output)" : "; resale value = output");
        addCalculationValue("Split decisions followed", calculation.split_count.toLocaleString("en-IN"));
        addCalculationValue("Reached leaf", calculation.leaf_id.toLocaleString("en-IN"));
        addCalculationValue("Leaf value", modelOutputText(calculation.leaf_value));
        addCalculationValue(
          isLogPrice ? "Resale value after exp()" : "Predicted resale value",
          money(result.predicted_price),
        );
        predictionCalculationNote.textContent =
          "The tree applies its learned yes/no rules to the car details and returns the value stored at the final leaf.";
      } else if (["random_forest", "extra_trees"].includes(calculation.kind)) {
        const isRandomForest = calculation.kind === "random_forest";
        const modelType = isRandomForest ? "Random Forest" : "Extra Trees";
        const averageFormula =
          `${modelType}: y-hat = (T1(x) + ... + T${calculation.tree_count}(x)) / ${calculation.tree_count}`;
        predictionFormula.textContent = isLogPrice
          ? `${averageFormula}; resale price = exp(y-hat)`
          : `${averageFormula}; resale price = y-hat`;
        addCalculationValue("Number of trees averaged", calculation.tree_count.toLocaleString("en-IN"));
        addCalculationValue("Average tree output", modelOutputText(calculation.model_output));
        if (isLogPrice) {
          addCalculationValue("Resale value after exp()", money(result.predicted_price));
        } else {
          addCalculationValue("Predicted resale value", money(result.predicted_price));
        }
        const treeOutputs = document.createElement("ol");
        treeOutputs.className = "prediction-tree-output-list";
        calculation.tree_predictions.forEach((value, index) => {
          const item = document.createElement("li");
          item.textContent = `Tree ${index + 1}: ${modelOutputText(value)}`;
          treeOutputs.append(item);
        });
        showCalculationDetails(
          `Show outputs from all ${calculation.tree_count} trees`,
          treeOutputs,
        );
        const ensembleDescription = isRandomForest
          ? "Random Forest averages trees trained on bootstrap samples of the data."
          : "Extra Trees averages trees whose split thresholds are randomized for additional tree diversity.";
        predictionCalculationNote.textContent = isLogPrice
          ? `${ensembleDescription} This log-price version averages natural-log outputs, then exp() converts the average back to rupees.`
          : ensembleDescription;
      } else if (calculation.kind === "median_baseline") {
        predictionFormula.textContent =
          "Median baseline: predicted resale value = median resale price in the training data";
        addCalculationValue("Training-data median", money(calculation.baseline));
        addCalculationValue("Predicted resale value", money(result.predicted_price));
        predictionCalculationNote.textContent =
          "This reference model returns the same training-data median for every car; it does not adjust the value based on the entered details.";
      } else {
        throw new Error("The selected model's calculation details are unavailable.");
      }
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
  const noMatchExplanation = document.getElementById("noMatchExplanation");
  const noMatchExplanationText = document.getElementById("noMatchExplanationText");
  const requestedRequirements = document.getElementById("requestedRequirements");
  const requestedRequirementsList = document.getElementById("requestedRequirementsList");
  configureBrandModelOptions(recommendationForm, "brand-model-options");
  recommendationForm?.addEventListener("reset", () => {
    if (recommendationError) {
      recommendationError.hidden = true;
      recommendationError.textContent = "";
    }
    if (recommendationList) recommendationList.replaceChildren();
    if (requestedRequirements) requestedRequirements.hidden = true;
    if (requestedRequirementsList) requestedRequirementsList.replaceChildren();
    if (noMatchExplanation) noMatchExplanation.hidden = true;
    if (noMatchExplanationText) noMatchExplanationText.textContent = "";
    if (recommendationPlaceholder) recommendationPlaceholder.hidden = false;
    if (recommendationCount) {
      recommendationCount.textContent = "Your shortlist";
      recommendationCount.removeAttribute("title");
    }
    if (recommendationPlaceholder?.querySelector("p")) {
      recommendationPlaceholder.querySelector("p").textContent =
        "Choose a price range or leave it open to see matching cars from the available dataset.";
    }
  });
  recommendationForm?.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (!recommendationForm.reportValidity()) return;
    if (recommendationError) recommendationError.hidden = true;
    if (noMatchExplanation) noMatchExplanation.hidden = true;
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
      const selectedValue = (name) => String(preferences[name] || "").trim();
      const selectedRequirements = [];
      const minimumPriceValue = selectedValue("min_price");
      const maximumPriceValue = selectedValue("max_price");
      if (minimumPriceValue || maximumPriceValue) {
        const priceRange = [
          minimumPriceValue ? money(minimumPriceValue) : "No minimum",
          maximumPriceValue ? money(maximumPriceValue) : "No maximum",
        ].join(" – ");
        selectedRequirements.push(["Price range", priceRange]);
      }
      for (const [name, label] of [
        ["brand", "Brand"],
        ["model", "Model"],
        ["fuel", "Fuel"],
        ["city", "City"],
      ]) {
        const value = selectedValue(name);
        if (value) selectedRequirements.push([label, value]);
      }
      const minimumYear = selectedValue("min_year");
      if (minimumYear) selectedRequirements.push(["Minimum year", minimumYear]);
      const maximumDistance = selectedValue("max_distance");
      if (maximumDistance) {
        selectedRequirements.push([
          "Maximum distance",
          `${Number(maximumDistance).toLocaleString("en-IN")} km`,
        ]);
      }
      if (!selectedRequirements.length) {
        selectedRequirements.push(["Search", "Any available listing"]);
      }
      requestedRequirementsList.replaceChildren();
      selectedRequirements.forEach(([label, value]) => {
        const chip = document.createElement("span");
        chip.className = "requested-requirement-chip";
        const chipLabel = document.createElement("strong");
        chipLabel.textContent = `${label}: `;
        chip.append(chipLabel, document.createTextNode(value));
        requestedRequirementsList.append(chip);
      });
      requestedRequirements.hidden = false;
      const minimumPrice =
        preferences.min_price !== "" ? money(preferences.min_price) : null;
      const maximumPrice =
        preferences.max_price !== "" ? money(preferences.max_price) : null;
      recommendationList.replaceChildren();
      const hasExactMatches = result.recommendations.length > 0;
      const carsToShow = hasExactMatches
        ? result.recommendations
        : result.alternatives || [];
      recommendationPlaceholder.hidden = carsToShow.length > 0;
      if (noMatchExplanation && noMatchExplanationText) {
        const diagnostics = result.filter_diagnostics || [];
        noMatchExplanation.hidden = hasExactMatches;
        if (!noMatchExplanation.hidden) {
          const firstEmptyFilter = diagnostics.find(
            (item) => item.remaining === 0,
          );
          const title = document.createElement("strong");
          title.className = "no-match-explanation-title";
          title.textContent = "Why weren't exact matches found?";
          noMatchExplanationText.replaceChildren(title);

          if (firstEmptyFilter && result.dataset_count > 0) {
            const intro = document.createElement("p");
            intro.textContent =
              `A car must meet every selected need. Starting with ${result.dataset_count.toLocaleString("en-IN")} listings, the filters narrow the list like this:`;
            noMatchExplanationText.append(intro);

            const steps = document.createElement("ol");
            steps.className = "no-match-steps";
            const firstEmptyIndex = diagnostics.indexOf(firstEmptyFilter);
            diagnostics.slice(0, firstEmptyIndex + 1).forEach((item) => {
              const step = document.createElement("li");
              if (item.label === "Price range") {
                const priceRange = minimumPriceValue && maximumPriceValue
                  ? `${money(minimumPriceValue)} to ${money(maximumPriceValue)}`
                  : minimumPriceValue
                    ? `at least ${money(minimumPriceValue)}`
                    : `up to ${money(maximumPriceValue)}`;
                step.textContent = item.remaining === 0
                  ? `No listings fall within your selected price range (${priceRange}).`
                  : `${item.remaining.toLocaleString("en-IN")} listings fall within your selected price range (${priceRange}).`;
              } else {
                step.textContent = item.remaining === 0
                  ? `No listings remain after ${item.label}.`
                  : `${item.remaining.toLocaleString("en-IN")} listings remain after ${item.label}.`;
              }
              if (item === firstEmptyFilter) step.className = "no-match-step-zero";
              steps.append(step);
            });
            noMatchExplanationText.append(steps);

            const firstEmptyNote = document.createElement("p");
            firstEmptyNote.textContent =
              `"${firstEmptyFilter.label}" is the first requirement that leaves no candidates. Filters after it also show 0 because there are no listings left to narrow down.`;
            noMatchExplanationText.append(firstEmptyNote);
          } else {
            const summary = document.createElement("p");
            summary.textContent = result.dataset_count === 0
              ? "There are no listings in the available dataset to compare with your needs."
              : "No listing matched the complete combination of your selected needs. Try broadening one or more filters and search again.";
            noMatchExplanationText.append(summary);
          }

          const nextStep = document.createElement("p");
          nextStep.className = "no-match-next-step";
          nextStep.textContent = carsToShow.length
            ? "Closest cars are shown below as alternatives, not exact matches. Each card lists the requirements it misses."
            : firstEmptyFilter
              ? `Try changing or clearing "${firstEmptyFilter.label}", then search again.`
              : "Try broadening one or more requirements, then search again.";
          noMatchExplanationText.append(nextStep);
        }
      }
      recommendationCount.textContent = result.count
        ? `${result.recommendations.length} of ${result.count} matching cars`
        : carsToShow.length
          ? `No exact matches · showing ${carsToShow.length} closest alternatives from ${result.alternative_count} listings`
          : "No matching cars";
      if (!result.count) {
        recommendationPlaceholder.querySelector("p").textContent =
          carsToShow.length
            ? "No listing met every filter. The alternatives shown below miss some requirements."
            : "No listings match all the selected filters. Use the explanation above to see where results dropped to zero.";
      }
      carsToShow.forEach((car) => {
        const card = document.createElement("article");
        card.className = "recommendation-card";
        const heading = document.createElement("div");
        heading.className = "recommendation-card-heading";
        const title = document.createElement("h4");
        title.textContent = [car.brand, car.variant || car.model].filter(Boolean).join(" ");
        const value = document.createElement("span");
        value.className = `recommendation-value value-${car.value_label.toLowerCase().replaceAll(" ", "-")}`;
        value.textContent = car.value_label;
        if (car.missed_filters?.length) {
          const nearMatch = document.createElement("span");
          nearMatch.className = "recommendation-near-match";
          nearMatch.textContent = "Closest alternative";
          heading.append(title, nearMatch, value);
        } else {
          heading.append(title, value);
        }

        const details = document.createElement("p");
        details.className = "recommendation-details";
        details.textContent = [
          car.year,
          car.fuel,
          car.distance != null ? `${Number(car.distance).toLocaleString("en-IN")} km` : null,
          car.city,
        ].filter((item) => item !== null && item !== "").join(" · ");

        let missedRequirements;
        if (car.missed_filters?.length) {
          missedRequirements = document.createElement("p");
          missedRequirements.className = "recommendation-misses";
          missedRequirements.textContent = `Does not meet: ${car.missed_filters.join("; ")}`;
        }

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
        card.append(heading, details);
        if (missedRequirements) card.append(missedRequirements);
        card.append(prices, range);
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
      const text = await response.text();
      let result;
      try {
        result = JSON.parse(text);
      } catch (_) {
        throw new Error(
          response.redirected
            ? "Your session has expired. Please log in again."
            : "The server returned an invalid comparison response.",
        );
      }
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
