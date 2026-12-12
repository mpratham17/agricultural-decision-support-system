const state = {
  catalog: null,
  candidateMarkets: [],
};

const els = {
  form: document.getElementById("recommend-form"),
  district: document.getElementById("district"),
  market: document.getElementById("market"),
  commodity: document.getElementById("commodity"),
  variety: document.getElementById("variety"),
  grade: document.getElementById("grade"),
  quantity: document.getElementById("quantity"),
  currentPrice: document.getElementById("current-price"),
  latestPriceHint: document.getElementById("latest-price-hint"),
  targetDate: document.getElementById("target-date"),
  horizonDays: document.getElementById("horizon-days"),
  candDistrict: document.getElementById("cand-district"),
  candMarket: document.getElementById("cand-market"),
  candDistance: document.getElementById("cand-distance"),
  addCandBtn: document.getElementById("add-cand-btn"),
  candList: document.getElementById("cand-list"),
  submitBtn: document.getElementById("submit-btn"),
  submitSpinner: document.getElementById("submit-spinner"),
  submitText: document.getElementById("submit-text"),
  errorBanner: document.getElementById("error-banner"),
  emptyState: document.getElementById("empty-state"),
  resultsPanel: document.getElementById("results-panel"),
  heroBanner: document.getElementById("hero-banner"),
  heroBadge: document.getElementById("hero-badge"),
  heroMeta: document.getElementById("hero-meta"),
  heroHeadline: document.getElementById("hero-headline"),
  heroProfit: document.getElementById("hero-profit"),
  heroGain: document.getElementById("hero-gain"),
  optionsGrid: document.getElementById("options-grid"),
  forecastSubtitle: document.getElementById("forecast-subtitle"),
  forecastRangePill: document.getElementById("forecast-range-pill"),
  forecastChartWrap: document.getElementById("forecast-chart-wrap"),
};

function formatINR(value) {
  return "₹" + Number(value).toLocaleString("en-IN", {
    minimumFractionDigits: 2,
    maximumFractionDigits: 2,
  });
}

function setSelectOptions(selectEl, items, preferred) {
  selectEl.innerHTML = "";
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = item;
    opt.textContent = item;
    selectEl.appendChild(opt);
  }
  if (preferred && items.includes(preferred)) {
    selectEl.value = preferred;
  }
}

function populateMarkets(preferredMarket) {
  const dist = els.district.value;
  const markets = state.catalog.markets_by_district[dist] || [];
  setSelectOptions(els.market, markets, preferredMarket);
  updateLatestPriceHint();
}

function populateVarieties(preferredVariety, preferredGrade) {
  const comm = els.commodity.value;
  const varieties = state.catalog.varieties_by_commodity[comm] || [];
  setSelectOptions(els.variety, varieties, preferredVariety);
  populateGrades(preferredGrade);
}

function populateGrades(preferredGrade) {
  const key = `${els.commodity.value}||${els.variety.value}`;
  const grades = state.catalog.grades_by_commodity_variety[key] || ["FAQ"];
  setSelectOptions(els.grade, grades, preferredGrade || (grades.includes("FAQ") ? "FAQ" : grades[0]));
  updateLatestPriceHint();
}

function populateCandidateMarkets() {
  const dist = els.candDistrict.value;
  els.candMarket.innerHTML = '<option value="">Select market</option>';
  if (!dist) return;
  const markets = state.catalog.markets_by_district[dist] || [];
  for (const m of markets) {
    const opt = document.createElement("option");
    opt.value = m;
    opt.textContent = m;
    els.candMarket.appendChild(opt);
  }
}

function updateLatestPriceHint() {
  if (!state.catalog) return;
  const key = [
    els.district.value,
    els.market.value,
    els.commodity.value,
    els.variety.value,
    els.grade.value,
  ].join("||");

  const info = state.catalog.series_latest[key];
  if (info) {
    els.latestPriceHint.textContent =
      `Latest mandi record: ${formatINR(info.latest_price)} / quintal (on ${info.latest_date})`;
  } else {
    els.latestPriceHint.textContent =
      "No exact local series on file — Random Forest will estimate using commodity trends.";
  }
}

function applyPreset(name) {
  const presets = {
    tomato: { district: "Kolar", market: "Kolar", commodity: "Tomato", variety: "Tomato", grade: "FAQ", qty: 10 },
    copra: { district: "Tumkur", market: "Tiptur", commodity: "Copra", variety: "Copra", grade: "FAQ", qty: 20 },
    potato: { district: "Kolar", market: "Bangarpet", commodity: "Potato", variety: "Local", grade: "FAQ", qty: 15 },
  };
  const p = presets[name];
  if (!p || !state.catalog) return;

  els.district.value = p.district;
  populateMarkets(p.market);
  els.commodity.value = p.commodity;
  populateVarieties(p.variety, p.grade);
  els.quantity.value = p.qty;
  els.currentPrice.value = "";
  runRecommendation();
}

function describeActionHeadline(winner) {
  const d = winner.details;
  if (winner.action === "SELL_NOW") {
    return `Sell Today at ${d.market} (${d.district})`;
  }
  if (winner.action === "STORE_AND_SELL") {
    return `Store in ${d.storage_option.replace(/_/g, " ")} for ${d.hold_days} Days (Sell ${d.sell_date})`;
  }
  const approx = d.distance_is_approximate ? "approx. " : "";
  return `Transport & Sell at ${d.destination_market} (${d.destination_district}, ${approx}${d.distance_km} km)`;
}

function actionLabel(action) {
  if (action === "SELL_NOW") return "Sell Today";
  if (action === "STORE_AND_SELL") return "Store & Sell Later";
  return "Transport & Sell";
}

function renderForecastChart(forecast) {
  if (!forecast || forecast.length === 0) {
    els.forecastChartWrap.innerHTML = "<p>No forecast data available.</p>";
    return;
  }

  const prices = forecast.map((d) => d.predicted_price);
  const minP = Math.min(...prices);
  const maxP = Math.max(...prices);
  const pad = Math.max(50, (maxP - minP) * 0.18);
  const yMin = Math.max(0, minP - pad);
  const yMax = maxP + pad;

  const w = 680;
  const h = 240;
  const ml = 64;
  const mr = 24;
  const mt = 20;
  const mb = 40;
  const plotW = w - ml - mr;
  const plotH = h - mt - mb;

  const xFor = (i) => ml + (forecast.length === 1 ? plotW / 2 : (i / (forecast.length - 1)) * plotW);
  const yFor = (p) => mt + plotH - ((p - yMin) / (yMax - yMin || 1)) * plotH;

  const points = forecast.map((d, i) => `${xFor(i).toFixed(1)},${yFor(d.predicted_price).toFixed(1)}`);
  const areaPoints = [
    `${xFor(0).toFixed(1)},${(mt + plotH).toFixed(1)}`,
    ...points,
    `${xFor(forecast.length - 1).toFixed(1)},${(mt + plotH).toFixed(1)}`,
  ].join(" ");

  const yTicks = [0, 0.5, 1].map((t) => {
    const val = yMin + t * (yMax - yMin);
    const y = yFor(val);
    return `
      <line x1="${ml}" y1="${y.toFixed(1)}" x2="${w - mr}" y2="${y.toFixed(1)}" stroke="#cce5b3" stroke-dasharray="4 4"/>
      <text x="${ml - 8}" y="${(y + 4).toFixed(1)}" text-anchor="end" font-size="11" fill="#1c4820">₹${Math.round(val).toLocaleString("en-IN")}</text>
    `;
  }).join("");

  const xLabels = forecast
    .filter((_, i) => i === 0 || i === forecast.length - 1 || i % Math.max(1, Math.floor(forecast.length / 4)) === 0)
    .map((d) => {
      const idx = forecast.indexOf(d);
      const x = xFor(idx);
      return `<text x="${x.toFixed(1)}" y="${h - 12}" text-anchor="middle" font-size="11" fill="#1c4820">Day ${d.day_offset}</text>`;
    }).join("");

  const dots = forecast.map((d, i) => `
    <circle cx="${xFor(i).toFixed(1)}" cy="${yFor(d.predicted_price).toFixed(1)}" r="4.5" fill="#2b6830" stroke="#e6f2d7" stroke-width="1.5">
      <title>Day ${d.day_offset} (${d.date}): ${formatINR(d.predicted_price)}/q</title>
    </circle>
  `).join("");

  els.forecastRangePill.textContent = `Range: ₹${Math.round(minP).toLocaleString("en-IN")} – ₹${Math.round(maxP).toLocaleString("en-IN")}/q`;
  els.forecastChartWrap.innerHTML = `
    <svg viewBox="0 0 ${w} ${h}" role="img" aria-label="Random Forest multi-day price forecast">
      <defs>
        <linearGradient id="priceFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#56b054" stop-opacity="0.34"/>
          <stop offset="100%" stop-color="#e6f2d7" stop-opacity="0.06"/>
        </linearGradient>
      </defs>
      ${yTicks}
      <polygon points="${areaPoints}" fill="url(#priceFill)"/>
      <polyline points="${points.join(" ")}" fill="none" stroke="#2b6830" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
      ${dots}
      ${xLabels}
    </svg>
  `;
}

function renderResults(data) {
  els.emptyState.hidden = true;
  els.resultsPanel.hidden = false;

  const winner = data.ranked_options[0];
  els.heroBanner.className = "hero-banner";
  if (winner.action === "STORE_AND_SELL") els.heroBanner.classList.add("action-store");
  if (winner.action === "TRANSPORT_AND_SELL") els.heroBanner.classList.add("action-transport");

  const q = data.query;
  els.heroMeta.textContent = `${q.commodity} (${q.variety}, ${q.grade}) · ${data.quantity_quintals} q · ${q.date}`;
  els.heroHeadline.textContent = describeActionHeadline(winner);
  els.heroProfit.textContent = formatINR(data.best_net_profit);

  const gainSign = data.profit_gain_vs_sell_now >= 0 ? "+" : "";
  els.heroGain.textContent = `${gainSign}${formatINR(data.profit_gain_vs_sell_now)}`;

  els.optionsGrid.innerHTML = "";
  data.ranked_options.forEach((opt, idx) => {
    const card = document.createElement("article");
    card.className = `option-card ${idx === 0 ? "winner" : ""}`;

    let note = "";
    if (opt.action === "SELL_NOW") {
      note = `Immediate sale at ${opt.details.market} (${opt.details.district}) with zero storage or transit spoilage.`;
    } else if (opt.action === "STORE_AND_SELL") {
      note = `${opt.details.storage_option.replace(/_/g, " ")} for ${opt.details.hold_days} days; sell on ${opt.details.sell_date}.`;
    } else {
      const approxTag = opt.details.distance_is_approximate ? " (approx.)" : "";
      note = `Send to ${opt.details.destination_market} (${opt.details.destination_district}), ${opt.details.distance_km} km${approxTag}.`;
    }

    card.innerHTML = `
      <div class="option-top">
        <h4 class="option-title">${actionLabel(opt.action)}</h4>
        <span class="option-rank">${idx === 0 ? "#1 Best" : `#${idx + 1}`}</span>
      </div>
      <div class="option-profit">${formatINR(opt.net_profit)}</div>
      <ul class="option-detail-list">
        <li><span>Expected Price</span><strong>${formatINR(opt.expected_price_per_quintal)}/q</strong></li>
        <li><span>Gross Revenue</span><strong>${formatINR(opt.gross_revenue)}</strong></li>
        <li><span>Total Cost</span><strong>${formatINR(opt.total_cost)}</strong></li>
        <li><span>Spoilage Loss</span><strong>${opt.spoilage_loss_qty} q</strong></li>
        <li><span>Sellable Qty</span><strong>${opt.remaining_qty} q</strong></li>
      </ul>
      <div class="option-note">${note}</div>
    `;
    els.optionsGrid.appendChild(card);
  });

  els.forecastSubtitle.textContent = `Predicted modal price per quintal at ${q.market} (${q.district}) starting ${q.date}.`;
  renderForecastChart(data.price_forecast);
}

function renderCandidateMarkets() {
  els.candList.innerHTML = "";
  state.candidateMarkets.forEach((c, idx) => {
    const li = document.createElement("li");
    li.className = "cand-item";
    const distText = c.distance_km != null ? `${c.distance_km} km` : "auto distance";
    li.innerHTML = `
      <span>${c.market} (${c.district}) · ${distText}</span>
      <button type="button" class="cand-remove" data-idx="${idx}" aria-label="Remove destination">✕</button>
    `;
    li.querySelector(".cand-remove").addEventListener("click", () => {
      state.candidateMarkets.splice(idx, 1);
      renderCandidateMarkets();
    });
    els.candList.appendChild(li);
  });
}

function addCandidateMarket() {
  if (!els.candDistrict.value || !els.candMarket.value) return;
  const entry = {
    district: els.candDistrict.value,
    market: els.candMarket.value,
  };
  if (els.candDistance.value) {
    entry.distance_km = Number(els.candDistance.value);
  }
  const existingIdx = state.candidateMarkets.findIndex(
    (c) => c.district === entry.district && c.market === entry.market
  );
  if (existingIdx >= 0) {
    state.candidateMarkets[existingIdx] = entry;
  } else {
    state.candidateMarkets.push(entry);
  }
  els.candDistance.value = "";
  renderCandidateMarkets();
}

async function runRecommendation() {
  els.errorBanner.hidden = true;
  els.submitBtn.disabled = true;
  els.submitSpinner.hidden = false;
  els.submitText.textContent = "Calculating with Random Forest...";

  const payload = {
    district: els.district.value,
    market: els.market.value,
    commodity: els.commodity.value,
    variety: els.variety.value,
    grade: els.grade.value,
    quantity_quintals: Number(els.quantity.value),
    horizon_days: Number(els.horizonDays.value),
  };

  if (els.targetDate.value) payload.date = els.targetDate.value;
  if (els.currentPrice.value) payload.current_price = Number(els.currentPrice.value);

  const candidates = [...state.candidateMarkets];
  if (els.candDistrict.value && els.candMarket.value) {
    const pending = { district: els.candDistrict.value, market: els.candMarket.value };
    if (els.candDistance.value) pending.distance_km = Number(els.candDistance.value);
    if (!candidates.some((c) => c.district === pending.district && c.market === pending.market)) {
      candidates.push(pending);
    }
  }
  if (candidates.length > 0) {
    payload.candidate_markets = candidates;
  }

  try {
    const res = await fetch("/api/recommend", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const body = await res.json();
    if (!res.ok) {
      throw new Error(body.detail || "Unable to compute recommendation.");
    }
    renderResults(body);
  } catch (err) {
    els.errorBanner.textContent = err.message || "Request failed.";
    els.errorBanner.hidden = false;
  } finally {
    els.submitBtn.disabled = false;
    els.submitSpinner.hidden = true;
    els.submitText.textContent = "Find Best Profit Strategy";
  }
}

async function init() {
  try {
    const res = await fetch("/api/catalog");
    if (!res.ok) throw new Error("Failed to load crop & market catalog.");
    state.catalog = await res.json();

    setSelectOptions(els.district, state.catalog.districts, "Kolar");
    populateMarkets("Kolar");

    setSelectOptions(els.commodity, state.catalog.commodities, "Tomato");
    populateVarieties("Tomato", "FAQ");

    for (const d of state.catalog.districts) {
      const opt = document.createElement("option");
      opt.value = d;
      opt.textContent = d;
      els.candDistrict.appendChild(opt);
    }
  } catch (err) {
    els.errorBanner.textContent = err.message;
    els.errorBanner.hidden = false;
  }
}

els.district.addEventListener("change", () => populateMarkets());
els.market.addEventListener("change", updateLatestPriceHint);
els.commodity.addEventListener("change", () => populateVarieties());
els.variety.addEventListener("change", () => populateGrades());
els.grade.addEventListener("change", updateLatestPriceHint);
els.candDistrict.addEventListener("change", populateCandidateMarkets);
els.addCandBtn.addEventListener("click", addCandidateMarket);

els.form.addEventListener("submit", (e) => {
  e.preventDefault();
  runRecommendation();
});

document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyPreset(btn.dataset.preset));
});

init();
