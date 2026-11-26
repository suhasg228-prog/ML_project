const form = document.querySelector("#risk-form");
const runButton = document.querySelector("#run-prediction");
const modelStatus = document.querySelector("#model-status");
const estimate = document.querySelector("#estimate");
const meter = document.querySelector("#probability-bar");
const predictionLabel = document.querySelector("#prediction-label");
const explanation = document.querySelector("#result-explanation");

let model = null;

function formatPercent(value, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`;
}

function showDatasetSummary(loadedModel) {
  const dataset = loadedModel.dataset;
  const evaluation = loadedModel.evaluation;
  document.querySelector("#hero-rows").textContent = dataset.rows.toLocaleString();
  document.querySelector("#stat-records").textContent = dataset.rows.toLocaleString();
  document.querySelector("#stat-features").textContent = String(dataset.predictors).padStart(2, "0");
  document.querySelector("#stat-positive").textContent = `${dataset.positive_percent.toFixed(1)}%`;
  document.querySelector("#class-total").textContent = `${dataset.rows.toLocaleString()} rows`;
  document.querySelector("#positive-count").textContent = dataset.positive.toLocaleString();
  document.querySelector("#negative-count").textContent = dataset.negative.toLocaleString();
  document.querySelector("#positive-percent").textContent = formatPercent(dataset.positive / dataset.rows);
  document.querySelector("#negative-percent").textContent = formatPercent(dataset.negative / dataset.rows);
  document.querySelector("#positive-bar").style.width = `${100 * dataset.positive / dataset.rows}%`;
  document.querySelector("#negative-bar").style.width = `${100 * dataset.negative / dataset.rows}%`;
  document.querySelector("#metric-accuracy").textContent = formatPercent(evaluation.accuracy, 1);
  document.querySelector("#metric-recall").textContent = formatPercent(evaluation.recall, 1);
  document.querySelector("#metric-auc").textContent = evaluation.roc_auc.toFixed(3);
}

function stableSigmoid(value) {
  if (value >= 0) {
    return 1 / (1 + Math.exp(-value));
  }
  const expValue = Math.exp(value);
  return expValue / (1 + expValue);
}

function estimateScore(values) {
  let logOdds = model.intercept;
  const missingSentinels = new Set(model.zero_as_missing);

  model.features.forEach((feature, index) => {
    const originalValue = values[feature];
    const value = missingSentinels.has(feature) && originalValue === 0
      ? model.medians[index]
      : originalValue;
    const standardizedValue = (value - model.means[index]) / model.scales[index];
    logOdds += standardizedValue * model.coefficients[index];
  });

  return stableSigmoid(logOdds);
}

function renderResult(probability) {
  const percent = probability * 100;
  const threshold = model.threshold;
  const aboveThreshold = probability >= threshold;

  estimate.innerHTML = `${percent.toFixed(1)}<span>%</span>`;
  meter.style.width = `${percent}%`;
  predictionLabel.textContent = aboveThreshold
    ? "Above the educational demo threshold"
    : "Below the educational demo threshold";
  predictionLabel.classList.toggle("above", aboveThreshold);
  explanation.textContent = "This is a score from one small benchmark model, not an individual's likelihood of having diabetes. It is not a diagnosis.";
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!model) return;

  const values = {};
  for (const feature of model.features) {
    const input = form.elements.namedItem(feature);
    const value = Number(input.value);
    if (!input.value.trim() || !Number.isFinite(value) || !input.checkValidity()) {
      input.reportValidity();
      input.focus();
      return;
    }
    values[feature] = value;
  }

  renderResult(estimateScore(values));
});

async function loadModel() {
  try {
    const response = await fetch("/model.json", { cache: "no-cache" });
    if (!response.ok) throw new Error(`Model file returned ${response.status}`);
    model = await response.json();
    showDatasetSummary(model);
    modelStatus.textContent = "Model ready · local";
    modelStatus.classList.add("ready");
    runButton.disabled = false;
  } catch (error) {
    modelStatus.textContent = "Model unavailable";
    modelStatus.classList.add("error");
    predictionLabel.textContent = "Could not load the model";
    explanation.textContent = "Refresh the page to try again. No values have been stored or sent.";
    console.error("GlucoseML model load failed:", error);
  }
}

loadModel();
