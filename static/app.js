async function loadMetrics() {
  const status = document.getElementById("status");
  try {
    const res = await fetch("/metrics");
    if (!res.ok) {
      const err = await res.json();
      status.textContent = " " + (err.error || "No metrics available.");
      return;
    }
    const data = await res.json();
    status.innerHTML = 'Ready! Best model: <strong>' + data.best + '</strong> with ' + (data.best_metrics.accuracy * 100).toFixed(2) + '% accuracy';
    renderMetrics(data.results, data.best);
  } catch (e) {
    status.textContent = "Failed to load metrics: " + e.message;
  }
}

function renderMetrics(results, bestModel) {
  const area = document.getElementById("metrics-area");
  if (!results || results.length === 0) {
    area.textContent = "No metrics found.";
    return;
  }
  
  const table = document.createElement("table");
  table.className = "metrics-table";
  
  const thead = document.createElement("thead");
  const headerRow = document.createElement("tr");
  headerRow.innerHTML = "<th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1-Score</th>";
  thead.appendChild(headerRow);
  table.appendChild(thead);
  
  const tbody = document.createElement("tbody");
  results.sort((a, b) => b.accuracy - a.accuracy);
  
  for (const r of results) {
    const tr = document.createElement("tr");
    if (r.model === bestModel) {
      tr.className = "best-model";
    }
    tr.innerHTML = '<td>' + r.model + '</td><td><span class="accuracy-badge">' + (r.accuracy * 100).toFixed(2) + '%</span></td><td>' + (r.precision * 100).toFixed(2) + '%</td><td>' + (r.recall * 100).toFixed(2) + '%</td><td>' + (r.f1 * 100).toFixed(2) + '%</td>';
    tbody.appendChild(tr);
  }
  
  table.appendChild(tbody);
  area.innerHTML = "";
  area.appendChild(table);
}

async function predictText(text) {
  const res = await fetch("/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text })
  });
  return res;
}

function getEmojiForSentiment(sentiment) {
  const emojis = { "positive": "", "negative": "", "neutral": "" };
  return emojis[sentiment.toLowerCase()] || "";
}

function renderPredictionResult(prediction, probabilities) {
  const predDiv = document.getElementById("prediction");
  const sentiment = prediction.toLowerCase();
  const emoji = getEmojiForSentiment(sentiment);
  predDiv.className = "prediction show " + sentiment;
  
  let html = '<div class="prediction-emoji">' + emoji + '</div><div style="font-size: 1.3em; margin-bottom: 5px;">Sentiment: <strong>' + prediction.toUpperCase() + '</strong></div>';
  
  if (probabilities) {
    html += '<div class="probabilities"><div style="margin-bottom: 10px; font-weight: 600;">Confidence Scores:</div>';
    const sortedProbs = Object.entries(probabilities).sort((a, b) => b[1] - a[1]);
    for (const [label, prob] of sortedProbs) {
      const percentage = (prob * 100).toFixed(1);
      html += '<div class="prob-bar"><div class="prob-label">' + label.charAt(0).toUpperCase() + label.slice(1) + ':</div><div class="prob-track"><div class="prob-fill" style="width: ' + percentage + '%">' + percentage + '%</div></div></div>';
    }
    html += '</div>';
  }
  predDiv.innerHTML = html;
}

document.getElementById("predict-btn").addEventListener("click", async () => {
  const input = document.getElementById("text-input");
  const predDiv = document.getElementById("prediction");
  const btn = document.getElementById("predict-btn");
  const text = input.value.trim();
  
  if (!text) {
    predDiv.className = "prediction show";
    predDiv.innerHTML = "<div> Please enter some review text first!</div>";
    return;
  }
  
  btn.disabled = true;
  btn.textContent = " Analyzing...";
  predDiv.className = "prediction show";
  predDiv.innerHTML = '<div class="loading"></div><div style="margin-top: 10px;">Analyzing sentiment...</div>';
  
  try {
    const res = await predictText(text);
    if (!res.ok) {
      const err = await res.json();
      predDiv.className = "prediction show";
      predDiv.innerHTML = "<div>Error: " + (err.error || res.statusText) + "</div>";
      return;
    }
    const data = await res.json();
    setTimeout(() => {
      renderPredictionResult(data.prediction, data.probabilities);
    }, 300);
  } catch (e) {
    predDiv.className = "prediction show";
    predDiv.innerHTML = "<div>Error: " + e.message + "</div>";
  } finally {
    setTimeout(() => {
      btn.disabled = false;
      btn.textContent = " Predict Sentiment";
    }, 300);
  }
});

document.getElementById("text-input").addEventListener("keypress", (e) => {
  if (e.key === "Enter" && e.ctrlKey) {
    document.getElementById("predict-btn").click();
  }
});

loadMetrics();
