const state = {
  featureChart: null,
  decisionChart: null,
};

const inr = new Intl.NumberFormat("en-IN", {
  style: "currency",
  currency: "INR",
  maximumFractionDigits: 2,
});

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.remove("hidden");
  clearTimeout(showToast._t);
  showToast._t = setTimeout(() => el.classList.add("hidden"), 3000);
}

async function api(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

async function loadModelMetrics() {
  const m = await api("/api/model/metrics");
  document.getElementById("kpiAuc").textContent = `${m.roc_auc} / ${m.pr_auc}`;
  document.getElementById("kpiF1").textContent =
    `Precision: ${m.precision} | Recall: ${m.recall} | F1: ${m.f1_score}`;
  const cm = m.confusion_matrix;
  document.getElementById("confusionBadge").textContent =
    `TP:${cm.tp} FP:${cm.fp} FN:${cm.fn} TN:${cm.tn}`;

  if (typeof window.Chart !== "undefined") {
    const ctx = document.getElementById("featureChart").getContext("2d");
    if (state.featureChart) state.featureChart.destroy();
    const top = m.top_features.slice(0, 7);
    state.featureChart = new Chart(ctx, {
      type: "bar",
      data: {
        labels: top.map((f) => f.feature),
        datasets: [
          {
            label: "RandomForest Feature Importance",
            data: top.map((f) => f.importance),
            backgroundColor: "rgba(56, 189, 248, 0.78)",
            borderRadius: 6,
          },
        ],
      },
      options: {
        indexAxis: "y",
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { labels: { color: "#cbd5e1" } } },
        scales: {
          x: { ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.08)" } },
          y: { ticks: { color: "#cbd5e1" }, grid: { display: false } },
        },
      },
    });
  }
}

async function loadEvents() {
  const params = new URLSearchParams();
  const decision = document.getElementById("filterDecision").value;
  const channel = document.getElementById("filterChannel").value;
  if (decision) params.set("decision", decision);
  if (channel) params.set("channel", channel);

  const data = await api(`/api/events?${params.toString()}`);
  const s = data.stats;

  document.getElementById("kpiTotal").textContent = s.total_scored;
  document.getElementById("kpiAvgRisk").textContent = `Avg Risk Score: ${s.avg_risk_score}%`;
  document.getElementById("kpiBlocked").textContent = s.blocked;
  document.getElementById("kpiPreventedLoss").textContent = `Prevented Loss: ${inr.format(s.prevented_loss_inr)}`;
  document.getElementById("kpiStepUp").textContent = s.step_up_otp;

  if (typeof window.Chart !== "undefined") {
    const ctx = document.getElementById("decisionChart").getContext("2d");
    if (state.decisionChart) state.decisionChart.destroy();
    state.decisionChart = new Chart(ctx, {
      type: "doughnut",
      data: {
        labels: ["APPROVE", "STEP_UP_OTP", "BLOCK"],
        datasets: [
          {
            data: [s.approved, s.step_up_otp, s.blocked],
            backgroundColor: ["#22c55e", "#f59e0b", "#ef4444"],
            borderColor: "#0f172a",
            borderWidth: 2,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { position: "right", labels: { color: "#cbd5e1", boxWidth: 12 } },
        },
      },
    });
  }

  const tbody = document.getElementById("eventsBody");
  if (!data.events.length) {
    tbody.innerHTML = `<tr><td colspan="9" style="text-align:center;color:#94a3b8;">No matching events.</td></tr>`;
    return;
  }

  tbody.innerHTML = data.events
    .map(
      (ev) => `
      <tr>
        <td><strong>${escapeHtml(ev.tx_ref)}</strong></td>
        <td>${escapeHtml(ev.channel)}</td>
        <td>${escapeHtml(ev.merchant_category)}</td>
        <td class="num">${inr.format(ev.amount)}</td>
        <td class="num">${ev.ml_probability}%</td>
        <td class="num"><strong>${ev.risk_score}%</strong></td>
        <td><span class="decision-pill ${escapeHtml(ev.decision)}">${escapeHtml(ev.decision)}</span></td>
        <td>${escapeHtml(ev.risk_factors.slice(0, 2).join("; "))}</td>
        <td>
          <select onchange="updateReview(${ev.id}, this.value)">
            <option value="UNREVIEWED" ${ev.analyst_status === "UNREVIEWED" ? "selected" : ""}>Unreviewed</option>
            <option value="CONFIRMED_FRAUD" ${ev.analyst_status === "CONFIRMED_FRAUD" ? "selected" : ""}>Confirmed Fraud</option>
            <option value="FALSE_POSITIVE" ${ev.analyst_status === "FALSE_POSITIVE" ? "selected" : ""}>False Positive</option>
          </select>
        </td>
      </tr>
    `
    )
    .join("");
}

window.updateReview = async (id, analyst_status) => {
  await api(`/api/events/${id}`, {
    method: "PATCH",
    body: JSON.stringify({ analyst_status }),
  });
  showToast(`Updated event #${id} status to ${analyst_status}`);
};

function renderLatestVerdict(res) {
  const box = document.getElementById("latestVerdict");
  box.className = `verdict-box ${res.decision}`;
  box.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
      <strong>${escapeHtml(res.tx_ref)} — Decision: ${escapeHtml(res.decision)}</strong>
      <span>Risk Score: <strong>${res.risk_score}%</strong> (ML: ${res.ml_probability}%, Anomaly: ${res.anomaly_score}%)</span>
    </div>
    <ul style="margin:0;padding-left:1.1rem;">
      ${res.risk_factors.map((f) => `<li>${escapeHtml(f)}</li>`).join("")}
    </ul>
  `;
}

document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("fillLegitBtn").addEventListener("click", () => {
    document.getElementById("fChannel").value = "UPI";
    document.getElementById("fCategory").value = "groceries";
    document.getElementById("fAmount").value = "420";
    document.getElementById("fRatio").value = "0.9";
    document.getElementById("fHour").value = "18";
    document.getElementById("fVelocity").value = "1";
    document.getElementById("fGeo").value = "1.5";
    document.getElementById("fFailedPin").value = "0";
    document.getElementById("fNewDevice").checked = false;
    document.getElementById("fIntl").checked = false;
  });

  document.getElementById("fillAttackBtn").addEventListener("click", () => {
    document.getElementById("fChannel").value = "CARD";
    document.getElementById("fCategory").value = "crypto_exchange";
    document.getElementById("fAmount").value = "68000";
    document.getElementById("fRatio").value = "8.5";
    document.getElementById("fHour").value = "2";
    document.getElementById("fVelocity").value = "9";
    document.getElementById("fGeo").value = "1450";
    document.getElementById("fFailedPin").value = "3";
    document.getElementById("fNewDevice").checked = true;
    document.getElementById("fIntl").checked = true;
  });

  document.getElementById("scoreForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const payload = {
      channel: document.getElementById("fChannel").value,
      merchant_category: document.getElementById("fCategory").value,
      amount: Number(document.getElementById("fAmount").value),
      amount_to_avg_ratio: Number(document.getElementById("fRatio").value),
      hour_of_day: Number(document.getElementById("fHour").value),
      tx_velocity_1h: Number(document.getElementById("fVelocity").value),
      geo_distance_km: Number(document.getElementById("fGeo").value),
      failed_pin_attempts: Number(document.getElementById("fFailedPin").value),
      is_new_device: document.getElementById("fNewDevice").checked,
      is_international: document.getElementById("fIntl").checked,
    };
    const res = await api("/api/score", { method: "POST", body: JSON.stringify(payload) });
    renderLatestVerdict(res);
    showToast(`${res.tx_ref}: ${res.decision} (${res.risk_score}% risk)`);
    await loadEvents();
  });

  document.getElementById("simulateStreamBtn").addEventListener("click", async () => {
    const res = await api("/api/simulate?count=8&include_attack=true", { method: "POST" });
    showToast(`Simulated & scored ${res.simulated_count} live transactions`);
    await loadEvents();
  });

  document.getElementById("retrainBtn").addEventListener("click", async () => {
    await api("/api/model/retrain", { method: "POST" });
    showToast("Fraud detection model retrained");
    await loadModelMetrics();
  });

  ["filterDecision", "filterChannel"].forEach((id) => {
    document.getElementById(id).addEventListener("change", () => loadEvents());
  });

  Promise.all([loadModelMetrics(), loadEvents()]).catch((err) => showToast(`Error: ${err.message}`));
});
