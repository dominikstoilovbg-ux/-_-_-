/* ============================================================
   Редакция AI — Frontend Application Logic
   ============================================================ */

const CATEGORY_META = {
  спорт: {
    label: "Спорт",
    color: "#10b981",
    icon: `<svg viewBox="0 0 24 24" fill="none"><path d="M8 4H16V9C16 11.76 13.76 14 11 14H13C10.24 14 8 11.76 8 9V4Z" stroke="currentColor" stroke-width="1.8"/><path d="M8 6H5C5 9 6.5 10.5 8 10.8M16 6H19C19 9 17.5 10.5 16 10.8M12 14V18M8.5 20H15.5L14.5 18H9.5L8.5 20Z" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`,
  },
  технологии: {
    label: "Технологии",
    color: "#38bdf8",
    icon: `<svg viewBox="0 0 24 24" fill="none"><rect x="7" y="7" width="10" height="10" rx="2" stroke="currentColor" stroke-width="1.8"/><path d="M9 3V7M15 3V7M9 17V21M15 17V21M3 9H7M3 15H7M17 9H21M17 15H21" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/><rect x="10" y="10" width="4" height="4" rx="1" fill="currentColor"/></svg>`,
  },
  култура: {
    label: "Култура",
    color: "#f59e0b",
    icon: `<svg viewBox="0 0 24 24" fill="none"><path d="M4 6.5C4 5.4 4.9 4.5 6 4.5H18C19.1 4.5 20 5.4 20 6.5V12.5C20 16.6 16.4 20 12 20C7.6 20 4 16.6 4 12.5V6.5Z" stroke="currentColor" stroke-width="1.8"/><circle cx="9.2" cy="10.5" r="1.2" fill="currentColor"/><circle cx="14.8" cy="10.5" r="1.2" fill="currentColor"/><path d="M9 14.5C9.8 15.6 10.8 16 12 16C13.2 16 14.2 15.6 15 14.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/></svg>`,
  },
};

const state = {
  alpha: 1.0,
  keywordWeight: 0.35,
  liveMode: true,
  activeTab: "analyzer",
  activeCmModel: "hybrid",
  metrics: null,
  dataset: null,
  datasetFilter: "all",
  datasetSearch: "",
  history: [],
  debounceTimer: null,
  lastClassifiedText: "",
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

/* ==================== HELPERS ==================== */
function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function fmtPct(val, digits = 1) {
  return `${(val * 100).toFixed(digits)}%`;
}

function showToast(message, type = "success") {
  const container = $("#toastContainer");
  const el = document.createElement("div");
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = "0";
    el.style.transform = "translateY(8px)";
    el.style.transition = "all 0.25s ease";
    setTimeout(() => el.remove(), 260);
  }, 3000);
}

function getCategoryMeta(cat) {
  return (
    CATEGORY_META[cat] || {
      label: cat,
      color: "#38bdf8",
      icon: `<svg viewBox="0 0 24 24" fill="none"><circle cx="12" cy="12" r="8" stroke="currentColor" stroke-width="1.8"/></svg>`,
    }
  );
}

/* ==================== THEME ==================== */
function initTheme() {
  const saved = localStorage.getItem("redakcia-theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);

  $("#themeToggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("redakcia-theme", next);
  });
}

/* ==================== NAVIGATION ==================== */
function switchTab(tabName) {
  state.activeTab = tabName;
  $$(".nav-tab").forEach((btn) => {
    const isActive = btn.dataset.tab === tabName;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });
  $$(".tab-panel").forEach((panel) => {
    panel.classList.toggle("active", panel.id === `tab-${tabName}`);
  });

  if (tabName === "metrics" && !state.metrics) {
    loadMetrics();
  }
  if (tabName === "dataset" && !state.dataset) {
    loadDataset();
  }
}

function initNavigation() {
  $$(".nav-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });
  $("#brandHome").addEventListener("click", (e) => {
    e.preventDefault();
    switchTab("analyzer");
  });
}

/* ==================== RENDERING: PROBABILITY BARS ==================== */
function renderProbBars(container, probs) {
  const entries = Object.entries(probs).sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
  const topCat = entries[0]?.[0];

  container.innerHTML = entries
    .map(([cat, prob]) => {
      const meta = getCategoryMeta(cat);
      const isWinner = cat === topCat;
      return `
        <div class="prob-row ${isWinner ? "winner" : ""}">
          <div class="prob-row-top">
            <span class="prob-cat">
              <span class="chip-dot ${escapeHtml(cat)}"></span>
              ${escapeHtml(meta.label)}
            </span>
            <span class="prob-pct">${fmtPct(prob, 1)}</span>
          </div>
          <div class="prob-track">
            <div class="prob-fill ${escapeHtml(cat)}" style="width: ${(prob * 100).toFixed(2)}%"></div>
          </div>
        </div>
      `;
    })
    .join("");
}

/* ==================== RENDERING: HIGHLIGHTED TEXT ==================== */
function renderHighlightedText(text, highlights) {
  const card = $("#highlightCard");
  const container = $("#highlightedText");
  const countEl = $("#highlightCount");
  const legendEl = $("#highlightLegend");

  if (!highlights || highlights.length === 0) {
    card.classList.remove("hidden");
    countEl.textContent = "0 съвпадения · използван е Naive Bayes";
    container.textContent = text;
    legendEl.innerHTML = `<span>Няма директни съвпадения в речника с ключови думи — хибридният модел разчита изцяло на Multinomial Naive Bayes.</span>`;
    return;
  }

  // Build map from lowercase token/phrase to best highlight entry
  const sorted = [...highlights].sort((a, b) => b.token.length - a.token.length || b.weight - a.weight);
  const lookup = new Map();
  for (const h of sorted) {
    const key = h.token.toLowerCase();
    if (!lookup.has(key)) lookup.set(key, h);
  }

  const escapedPatterns = Array.from(lookup.keys()).map((k) =>
    k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
  );
  // Match whole Cyrillic/Latin words or multi-word phrases
  const regex = new RegExp(`(?<![а-яА-Яa-zA-Z0-9])(${escapedPatterns.join("|")})(?![а-яА-Яa-zA-Z0-9])`, "gi");

  let resultHtml = "";
  let lastIndex = 0;
  let matchCount = 0;

  text.replace(regex, (match, _p1, offset) => {
    resultHtml += escapeHtml(text.slice(lastIndex, offset));
    const info = lookup.get(match.toLowerCase());
    if (info) {
      matchCount += 1;
      const tip = `Категория: ${getCategoryMeta(info.category).label} · Корен: „${info.keyword}“ · Тегло: +${info.weight}`;
      resultHtml += `<mark class="hl-token ${escapeHtml(info.category)}" title="${escapeHtml(tip)}">${escapeHtml(match)}</mark>`;
    } else {
      resultHtml += escapeHtml(match);
    }
    lastIndex = offset + match.length;
    return match;
  });
  resultHtml += escapeHtml(text.slice(lastIndex));

  card.classList.remove("hidden");
  countEl.textContent = `${matchCount} ${matchCount === 1 ? "сигнал" : "сигнала"}`;
  container.innerHTML = resultHtml;
  legendEl.innerHTML = `<span>Задръжте курсора върху маркирана дума, за да видите нейния корен и тегло.</span>`;
}

/* ==================== RENDERING: CLASSIFICATION RESULT ==================== */
function renderClassification(data, saveToHistory = true) {
  const pred = data.hybrid.prediction;
  const meta = getCategoryMeta(pred);
  const confidence = data.hybrid.probabilities[pred] || 0;

  // Dynamic ambient theme accent
  document.body.setAttribute("data-accent", pred);

  const verdictCard = $("#verdictCard");
  verdictCard.classList.remove("cat-спорт", "cat-технологии", "cat-култура");
  verdictCard.classList.add(`cat-${pred}`);

  $("#verdictEmpty").classList.add("hidden");
  $("#verdictContent").classList.remove("hidden");
  $("#insightCard").classList.remove("hidden");
  $("#modelsBreakdown").classList.remove("hidden");

  // Hero icon & label
  const iconEl = $("#verdictIcon");
  iconEl.className = `verdict-icon ${pred}`;
  iconEl.innerHTML = meta.icon;
  $("#verdictLabel").textContent = meta.label;

  // Agreement check
  const kwPred = data.keyword.prediction;
  const nbPred = data.naive_bayes.prediction;
  const kwTotalScore = Object.values(data.keyword.scores || {}).reduce((a, b) => a + b, 0);
  const allAgree = kwTotalScore > 0 && kwPred === nbPred && nbPred === pred;

  if (data.params.used_nb_fallback) {
    $("#verdictSummary").textContent =
      "Не са открити фиксирани ключови думи, затова прогнозата е изчислена изцяло от статистическия модел Naive Bayes.";
  } else if (allAgree) {
    $("#verdictSummary").textContent =
      `И трите класификатора са единодушни за категория „${meta.label}“ с висока увереност.`;
  } else {
    $("#verdictSummary").textContent =
      `Комбинирана оценка (${Math.round(data.params.keyword_weight * 100)}% ключови думи + ${Math.round(data.params.nb_weight * 100)}% Naive Bayes).`;
  }

  // Animated Confidence Ring
  const circumference = 2 * Math.PI * 46;
  const offset = circumference * (1 - confidence);
  const ring = $("#ringProgress");
  ring.style.stroke = meta.color;
  ring.style.strokeDashoffset = String(offset);
  $("#ringValue").textContent = fmtPct(confidence, 1);

  // Main probability bars
  renderProbBars($("#hybridProbBars"), data.hybrid.probabilities);

  // Badges
  const badges = [];
  if (allAgree) {
    badges.push(`<span class="info-badge">✓ Пълен консенсус (3/3)</span>`);
  } else if (data.params.used_nb_fallback) {
    badges.push(`<span class="info-badge">⚡ NB Fallback режим</span>`);
  } else {
    badges.push(`<span class="info-badge">⚖ Различаващи се подмодели</span>`);
  }
  badges.push(`<span class="info-badge">α = ${data.params.alpha.toFixed(2)}</span>`);
  badges.push(`<span class="info-badge">Тегло KW = ${Math.round(data.params.keyword_weight * 100)}%</span>`);
  $("#verdictBadges").innerHTML = badges.join("");

  // Mini insight bar
  $("#agreementValue").textContent = data.params.used_nb_fallback
    ? "Само Naive Bayes"
    : allAgree
      ? "Пълен (3/3)"
      : "Частичен (2/3)";
  $("#matchedNgramsValue").textContent = String(data.naive_bayes.matched_vocab_features || 0);
  $("#hybridModeValue").textContent = data.params.used_nb_fallback ? "NB Fallback" : "Претеглен ансамбъл";

  // Highlighted Text
  renderHighlightedText(data.text, data.keyword.highlights);

  // 3-Model Cards
  const setPill = (el, cat) => {
    el.className = `cat-pill ${cat}`;
    el.textContent = getCategoryMeta(cat).label;
  };

  // Hybrid card
  setPill($("#hybCardPred"), data.hybrid.prediction);
  renderProbBars($("#hybCardBars"), data.hybrid.probabilities);
  $("#hybridFormulaBox").innerHTML = data.params.used_nb_fallback
    ? `Fallback: P = P<sub>NB</sub> (0 ключови думи)`
    : `P = ${data.params.keyword_weight.toFixed(2)} · P<sub>kw</sub> + ${data.params.nb_weight.toFixed(2)} · P<sub>NB</sub>`;

  // Naive Bayes card
  setPill($("#nbCardPred"), data.naive_bayes.prediction);
  renderProbBars($("#nbCardBars"), data.naive_bayes.probabilities);
  const topContribs = data.naive_bayes.top_contributors || [];
  if (topContribs.length === 0) {
    $("#nbFeatureList").innerHTML = `<span class="muted-note">Няма познати n-грами от речника.</span>`;
  } else {
    $("#nbFeatureList").innerHTML = topContribs
      .slice(0, 6)
      .map((item) => {
        const cls = item.score >= 0 ? "pos" : "neg";
        const sign = item.score >= 0 ? "+" : "";
        return `
          <div class="feature-item">
            <span class="feature-name">${escapeHtml(item.feature)}</span>
            <span class="feature-score ${cls}">${sign}${item.score.toFixed(2)}</span>
          </div>
        `;
      })
      .join("");
  }

  // Keyword card
  setPill($("#kwCardPred"), data.keyword.prediction);
  renderProbBars($("#kwCardBars"), data.keyword.probabilities);
  const kwHighlights = data.keyword.highlights || [];
  if (kwHighlights.length === 0) {
    $("#kwMatchesList").innerHTML = `<span class="muted-note">Няма намерени ключови думи в текста.</span>`;
  } else {
    $("#kwMatchesList").innerHTML = kwHighlights
      .map(
        (h) =>
          `<span class="kw-pill ${escapeHtml(h.category)}" title="Корен: ${escapeHtml(h.keyword)}">${escapeHtml(h.token)} +${h.weight}</span>`
      )
      .join("");
  }

  if (saveToHistory) {
    addToHistory(data);
  }
}

/* ==================== API CALLS ==================== */
async function classifyCurrentText(saveToHistory = true) {
  const text = $("#articleInput").value.trim();
  if (!text) {
    if (saveToHistory) {
      showToast("Въведете текст на новина за класификация.", "error");
    }
    return;
  }

  try {
    const res = await fetch("/api/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        text,
        alpha: state.alpha,
        keyword_weight: state.keywordWeight,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Грешка при класификация.");

    const isNewText = text !== state.lastClassifiedText;
    state.lastClassifiedText = text;
    renderClassification(data, saveToHistory && isNewText);
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function loadExamples() {
  try {
    const res = await fetch("/api/examples");
    const data = await res.json();
    const wrap = $("#exampleChips");
    wrap.innerHTML = data.examples
      .map(
        (ex, idx) => `
          <button class="example-chip" type="button" data-idx="${idx}">
            <span class="chip-dot ${escapeHtml(ex.category)}"></span>
            <span>${escapeHtml(ex.title)}</span>
          </button>
        `
      )
      .join("");

    wrap.querySelectorAll(".example-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        const ex = data.examples[Number(btn.dataset.idx)];
        $("#articleInput").value = ex.text;
        updateTextStats();
        classifyCurrentText(true);
      });
    });

    // Load first example immediately so the UI looks alive on arrival
    if (data.examples.length > 0 && !$("#articleInput").value.trim()) {
      $("#articleInput").value = data.examples[0].text;
      updateTextStats();
      classifyCurrentText(true);
    }
  } catch (err) {
    console.error("Failed to load examples:", err);
  }
}

async function loadMetrics() {
  try {
    const url = `/api/metrics?alpha=${encodeURIComponent(state.alpha)}&keyword_weight=${encodeURIComponent(state.keywordWeight)}`;
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Грешка при зареждане на метриките.");
    state.metrics = data;
    renderMetrics(data);
    $("#modelStatusText").textContent = `${data.dataset.total} статии · готов`;
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderMetrics(data) {
  const models = Object.values(data.models);
  const bestAcc = Math.max(...models.map((m) => m.cross_validation.mean_accuracy));
  const bestF1 = Math.max(...models.map((m) => m.cross_validation.mean_macro_f1));

  $("#kpiAccuracy").textContent = fmtPct(bestAcc, 1);
  $("#kpiF1").textContent = fmtPct(bestF1, 1);
  $("#kpiDataset").textContent = `${data.dataset.total}`;
  $("#kpiSplitSub").textContent = `${data.dataset.train_size} обучение · ${data.dataset.test_size} тест`;
  $("#kpiVocab").textContent = `${data.dataset.vocab_size}`;
  $("#metricsParamsBadge").textContent = `alpha=${data.params.alpha.toFixed(2)} · kw=${data.params.keyword_weight.toFixed(2)}`;

  // CV Table
  $("#cvTableBody").innerHTML = models
    .map((m) => {
      const cv = m.cross_validation;
      return `
        <tr>
          <td><strong>${escapeHtml(m.name)}</strong></td>
          <td>
            <div class="metric-bar-cell">
              <span class="mono-value">${fmtPct(cv.mean_accuracy, 2)}</span>
              <div class="mini-bar"><span style="width: ${(cv.mean_accuracy * 100).toFixed(1)}%"></span></div>
            </div>
          </td>
          <td>
            <div class="metric-bar-cell">
              <span class="mono-value">${fmtPct(cv.mean_macro_f1, 2)}</span>
              <div class="mini-bar"><span style="width: ${(cv.mean_macro_f1 * 100).toFixed(1)}%"></span></div>
            </div>
          </td>
          <td class="mono-value">${fmtPct(cv.min_accuracy, 0)} – ${fmtPct(cv.max_accuracy, 0)}</td>
          <td class="mono-value">${fmtPct(m.holdout.accuracy, 1)}</td>
        </tr>
      `;
    })
    .join("");

  renderConfusionAndPerClass(state.activeCmModel);

  // Top Informative Features
  const tfGrid = $("#topFeaturesGrid");
  const categories = Object.keys(data.top_features);
  tfGrid.innerHTML = categories
    .map((cat) => {
      const items = data.top_features[cat] || [];
      const maxScore = Math.max(...items.map((x) => Math.abs(x.score)), 0.01);
      const meta = getCategoryMeta(cat);
      const rows = items
        .slice(0, 8)
        .map((item) => {
          const pct = Math.min(100, (Math.abs(item.score) / maxScore) * 100);
          return `
            <div class="top-feat-row">
              <div class="top-feat-meta">
                <span class="feature-name">${escapeHtml(item.feature)}</span>
                <span class="mono-meta">+${item.score.toFixed(2)}</span>
              </div>
              <div class="top-feat-bar ${escapeHtml(cat)}">
                <span style="width: ${pct.toFixed(1)}%"></span>
              </div>
            </div>
          `;
        })
        .join("");

      return `
        <article class="card">
          <div class="card-header">
            <span class="cat-pill ${escapeHtml(cat)}">${escapeHtml(meta.label)}</span>
            <span class="mono-meta">Топ 8 признака</span>
          </div>
          ${rows}
        </article>
      `;
    })
    .join("");
}

function renderConfusionAndPerClass(modelKey) {
  if (!state.metrics) return;
  const model = state.metrics.models[modelKey];
  if (!model) return;

  $("#perClassModelName").textContent = model.name;
  const labels = model.holdout.labels;
  const cm = model.holdout.confusion_matrix;

  const wrap = $("#confusionMatrixWrap");
  const cols = labels.length + 1;
  let html = `<div class="cm-grid" style="grid-template-columns: 96px repeat(${labels.length}, 1fr)">`;
  html += `<div></div>`;
  for (const pred of labels) {
    html += `<div class="cm-header">${escapeHtml(getCategoryMeta(pred).label)}</div>`;
  }
  for (const truth of labels) {
    html += `<div class="cm-row-label">${escapeHtml(getCategoryMeta(truth).label)}</div>`;
    for (const pred of labels) {
      const val = cm[truth][pred];
      const cls = truth === pred ? "diag" : val > 0 ? "off-nonzero" : "off-zero";
      html += `<div class="cm-cell ${cls}" title="Истински: ${truth} → Предсказани: ${pred}">${val}</div>`;
    }
  }
  html += `</div>`;
  wrap.innerHTML = html;

  // Per-class table
  $("#perClassBody").innerHTML = labels
    .map((cat) => {
      const m = model.holdout.per_class[cat];
      return `
        <tr>
          <td><span class="cat-pill ${escapeHtml(cat)}">${escapeHtml(getCategoryMeta(cat).label)}</span></td>
          <td class="mono-value">${fmtPct(m.precision, 1)}</td>
          <td class="mono-value">${fmtPct(m.recall, 1)}</td>
          <td class="mono-value">${fmtPct(m.f1, 1)}</td>
          <td class="mono-meta">${m.support}</td>
        </tr>
      `;
    })
    .join("");
}

/* ==================== DATASET ==================== */
async function loadDataset() {
  try {
    const res = await fetch("/api/dataset");
    const data = await res.json();
    state.dataset = data;
    $("#countAll").textContent = data.total;
    $("#countSport").textContent = data.counts["спорт"] || 0;
    $("#countTech").textContent = data.counts["технологии"] || 0;
    $("#countCulture").textContent = data.counts["култура"] || 0;
    $("#modelStatusText").textContent = `${data.total} статии · готов`;
    renderDataset();
  } catch (err) {
    showToast("Неуспешно зареждане на датасета.", "error");
  }
}

function renderDataset() {
  if (!state.dataset) return;
  const query = state.datasetSearch.trim().toLowerCase();
  const items = state.dataset.articles.filter((a) => {
    const catOk = state.datasetFilter === "all" || a.label === state.datasetFilter;
    const textOk = !query || a.text.toLowerCase().includes(query);
    return catOk && textOk;
  });

  const grid = $("#datasetGrid");
  if (items.length === 0) {
    grid.innerHTML = `<div class="card empty-history" style="grid-column: 1 / -1;"><p>Няма намерени статии по зададения филтър.</p></div>`;
    return;
  }

  grid.innerHTML = items
    .map(
      (a) => `
        <article class="card article-card">
          <div class="article-head">
            <span class="cat-pill ${escapeHtml(a.label)}">${escapeHtml(getCategoryMeta(a.label).label)}</span>
            <span class="mono-meta">#${a.id}</span>
          </div>
          <p class="article-text">${escapeHtml(a.text)}</p>
          <div class="article-actions">
            <button class="link-btn" type="button" data-test-id="${a.id}">Тествай в анализатора →</button>
          </div>
        </article>
      `
    )
    .join("");

  grid.querySelectorAll("[data-test-id]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const id = Number(btn.dataset.testId);
      const found = state.dataset.articles.find((x) => x.id === id);
      if (!found) return;
      $("#articleInput").value = found.text;
      updateTextStats();
      switchTab("analyzer");
      classifyCurrentText(true);
    });
  });
}

/* ==================== HISTORY ==================== */
function addToHistory(data) {
  const entry = {
    id: Date.now(),
    time: new Date().toLocaleTimeString("bg-BG", { hour: "2-digit", minute: "2-digit", second: "2-digit" }),
    text: data.text,
    prediction: data.hybrid.prediction,
    confidence: data.hybrid.probabilities[data.hybrid.prediction] || 0,
    kwPred: data.keyword.prediction,
    nbPred: data.naive_bayes.prediction,
  };
  state.history.unshift(entry);
  if (state.history.length > 40) state.history.pop();
  renderHistory();
}

function renderHistory() {
  $("#historyCount").textContent = String(state.history.length);
  const list = $("#historyList");

  if (state.history.length === 0) {
    list.innerHTML = `
      <div class="card empty-history">
        <p>Все още няма запазени анализи в тази сесия. Класифицирайте новина в раздел „Анализатор“.</p>
      </div>
    `;
    return;
  }

  list.innerHTML = state.history
    .map(
      (h, idx) => `
        <article class="card history-item" data-history-idx="${idx}">
          <div class="history-main">
            <p class="history-snippet">${escapeHtml(h.text)}</p>
            <div class="history-meta">
              <span class="mono-meta">${escapeHtml(h.time)}</span>
              <span>·</span>
              <span>NB: ${escapeHtml(getCategoryMeta(h.nbPred).label)}</span>
              <span>·</span>
              <span>Ключови: ${escapeHtml(getCategoryMeta(h.kwPred).label)}</span>
            </div>
          </div>
          <div class="history-right">
            <span class="mono-value">${fmtPct(h.confidence, 1)}</span>
            <span class="cat-pill ${escapeHtml(h.prediction)}">${escapeHtml(getCategoryMeta(h.prediction).label)}</span>
          </div>
        </article>
      `
    )
    .join("");

  list.querySelectorAll(".history-item").forEach((el) => {
    el.addEventListener("click", () => {
      const entry = state.history[Number(el.dataset.historyIdx)];
      if (!entry) return;
      $("#articleInput").value = entry.text;
      updateTextStats();
      switchTab("analyzer");
      classifyCurrentText(false);
    });
  });
}

/* ==================== COMPOSER & EVENTS ==================== */
function updateTextStats() {
  const val = $("#articleInput").value;
  const trimmed = val.trim();
  const words = trimmed ? trimmed.split(/\s+/).length : 0;
  $("#textStats").textContent = `${words} ${words === 1 ? "дума" : "думи"} · ${val.length} символа`;
}

function scheduleLiveClassify() {
  clearTimeout(state.debounceTimer);
  if (!state.liveMode) return;
  const text = $("#articleInput").value.trim();
  if (text.length < 4) return;
  state.debounceTimer = setTimeout(() => classifyCurrentText(false), 260);
}

function initEvents() {
  const input = $("#articleInput");
  input.addEventListener("input", () => {
    updateTextStats();
    scheduleLiveClassify();
  });

  input.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
      e.preventDefault();
      classifyCurrentText(true);
    }
  });

  $("#classifyBtn").addEventListener("click", () => classifyCurrentText(true));

  $("#clearBtn").addEventListener("click", () => {
    input.value = "";
    state.lastClassifiedText = "";
    updateTextStats();
    document.body.setAttribute("data-accent", "default");
    $("#verdictCard").classList.remove("cat-спорт", "cat-технологии", "cat-култура");
    $("#verdictEmpty").classList.remove("hidden");
    $("#verdictContent").classList.add("hidden");
    $("#insightCard").classList.add("hidden");
    $("#highlightCard").classList.add("hidden");
    $("#modelsBreakdown").classList.add("hidden");
    input.focus();
  });

  $("#liveModeToggle").addEventListener("change", (e) => {
    state.liveMode = e.target.checked;
  });

  // Sliders
  const kwSlider = $("#kwWeightSlider");
  const alphaSlider = $("#alphaSlider");

  const syncSliders = () => {
    state.keywordWeight = Number(kwSlider.value);
    state.alpha = Number(alphaSlider.value);
    const kwPct = Math.round(state.keywordWeight * 100);
    $("#kwWeightVal").textContent = `${kwPct}%`;
    $("#nbWeightSub").textContent = `NB: ${100 - kwPct}%`;
    $("#alphaVal").textContent = state.alpha.toFixed(2);
    state.metrics = null; // invalidate metrics cache for new params
    if (input.value.trim()) {
      clearTimeout(state.debounceTimer);
      state.debounceTimer = setTimeout(() => classifyCurrentText(false), 120);
    }
  };

  kwSlider.addEventListener("input", syncSliders);
  alphaSlider.addEventListener("input", syncSliders);

  $("#resetParamsBtn").addEventListener("click", () => {
    kwSlider.value = "0.35";
    alphaSlider.value = "1.0";
    syncSliders();
    showToast("Възстановени са стандартните параметри.");
  });

  // Metrics switches
  $("#cmModelSwitch").addEventListener("click", (e) => {
    const btn = e.target.closest(".seg-btn");
    if (!btn) return;
    $$("#cmModelSwitch .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
    state.activeCmModel = btn.dataset.model;
    renderConfusionAndPerClass(state.activeCmModel);
  });

  $("#refreshMetricsBtn").addEventListener("click", () => {
    state.metrics = null;
    loadMetrics();
    showToast("Метриките са обновени.");
  });

  // Dataset filters & add form
  $("#datasetFilters").addEventListener("click", (e) => {
    const btn = e.target.closest(".filter-pill");
    if (!btn) return;
    $$("#datasetFilters .filter-pill").forEach((b) => b.classList.toggle("active", b === btn));
    state.datasetFilter = btn.dataset.cat;
    renderDataset();
  });

  $("#datasetSearch").addEventListener("input", (e) => {
    state.datasetSearch = e.target.value;
    renderDataset();
  });

  $("#toggleAddFormBtn").addEventListener("click", () => {
    $("#addArticleCard").classList.toggle("hidden");
    $("#newArticleText").focus();
  });
  $("#closeAddFormBtn").addEventListener("click", () => {
    $("#addArticleCard").classList.add("hidden");
  });

  $("#addArticleForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = $("#newArticleText").value.trim();
    const label = $("#newArticleLabel").value;
    try {
      const res = await fetch("/api/dataset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, label }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Грешка при добавяне.");
      $("#newArticleText").value = "";
      $("#addArticleCard").classList.add("hidden");
      state.metrics = null;
      await loadDataset();
      showToast(`Статията е добавена! Моделът е преобучен върху ${data.total} статии.`);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // History clear
  $("#clearHistoryBtn").addEventListener("click", () => {
    state.history = [];
    renderHistory();
    showToast("Историята е изчистена.");
  });
}

/* ==================== BOOTSTRAP ==================== */
document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initNavigation();
  initEvents();
  loadExamples();
  loadDataset();
});

