// CHARTS
const __css = getComputedStyle(document.documentElement)
const __text = (__css.getPropertyValue('--text') || '#e5e7eb').trim()
const __muted = (__css.getPropertyValue('--muted') || '#9ca3af').trim()
const __grid = (__css.getPropertyValue('--grid') || 'rgba(255,255,255,0.08)').trim()
const __accentSoft = (__css.getPropertyValue('--accentSoft') || 'rgba(99,91,255,0.14)').trim()
const __palette = [
  (__css.getPropertyValue('--accent') || '#60a5fa').trim(),
  (__css.getPropertyValue('--good') || '#34d399').trim(),
  (__css.getPropertyValue('--warn') || '#fbbf24').trim(),
  (__css.getPropertyValue('--bad') || '#fb7185').trim()
]

Chart.defaults.color = __text
Chart.defaults.font.family = 'Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif'
Chart.defaults.borderColor = __grid

function lineChart(id, labels, series, yLabel, suggestedMin, suggestedMax) {
  const ctx = document.getElementById(id)
  new Chart(ctx, {
    type: 'line',
    data: {
      labels: labels,
      datasets: series.map((s, i) => ({
        label: s.label,
        data: s.data,
        tension: 0.25,
        pointRadius: 2,
        borderWidth: 2,
        borderColor: __palette[i % __palette.length],
        backgroundColor: 'transparent'
      }))
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      plugins: { legend: { labels: { color: __muted } } },
      scales: {
        x: { ticks: { color: __muted }, grid: { color: __grid } },
        y: {
          ticks: { color: __muted },
          grid: { color: __grid },
          title: { display: true, text: yLabel, color: __muted },
          suggestedMin: suggestedMin,
          suggestedMax: suggestedMax
        }
      }
    }
  })
}
function barChart(id, labels, data, yLabel) {
  const ctx = document.getElementById(id)
  new Chart(ctx, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{ label: yLabel, data: data, borderColor: __palette[0], backgroundColor: __accentSoft }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: __muted } } },
      scales: {
        x: { ticks: { color: __muted }, grid: { color: __grid } },
        y: {
          ticks: { color: __muted },
          grid: { color: __grid },
          title: { display: true, text: yLabel, color: __muted }
        }
      }
    }
  })
}
const wn = DATA.weekly_news || []
const labelsWn = wn.map((r) => r.week_start)
lineChart(
  'chartFactual',
  labelsWn,
  [{ label: 'Mean factual score', data: wn.map((r) => r.mean_factual_score) }],
  'Score (0–1)',
  0,
  1
)
lineChart(
  'chartLowFactual',
  labelsWn,
  [{ label: 'Low-factual rate', data: wn.map((r) => r.low_factual_rate) }],
  'Rate (0–1)',
  0,
  1
)
lineChart(
  'chartBias',
  labelsWn,
  [{ label: 'Mean bias score', data: wn.map((r) => r.mean_bias_score) }],
  'Bias (−1 … +1)',
  -1,
  1
)

const wa = DATA.weekly_aff || []
const labelsWa = wa.map((r) => r.week)
lineChart(
  'chartNegLeft',
  labelsWa,
  [{ label: 'Neg rate (left-target)', data: wa.map((r) => r.neg_rate_left_target) }],
  'Rate (0–1)',
  0,
  1
)
lineChart(
  'chartNegRight',
  labelsWa,
  [{ label: 'Neg rate (right-target)', data: wa.map((r) => r.neg_rate_right_target) }],
  'Rate (0–1)',
  0,
  1
)
barChart(
  'chartTargeted',
  labelsWa,
  wa.map((r) => r.targeted_msgs),
  'Targeted mentions'
)
