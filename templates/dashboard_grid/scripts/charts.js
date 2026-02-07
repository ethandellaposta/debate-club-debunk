// CHARTS
const __css = getComputedStyle(document.documentElement)
const __text = (__css.getPropertyValue('--text') || '#0a2540').trim()
const __muted = (__css.getPropertyValue('--muted') || '#425466').trim()
const __grid = (__css.getPropertyValue('--grid') || 'rgba(10,37,64,0.10)').trim()
const __accentSoft = (__css.getPropertyValue('--accentSoft') || 'rgba(99,91,255,0.14)').trim()
const __palette = [
  (__css.getPropertyValue('--accent') || '#635bff').trim(),
  (__css.getPropertyValue('--good') || '#00d924').trim(),
  (__css.getPropertyValue('--warn') || '#ffb300').trim(),
  (__css.getPropertyValue('--bad') || '#ff3d71').trim()
]

Chart.defaults.color = __text
Chart.defaults.font.family = 'Inter, system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif'
Chart.defaults.borderColor = __grid

const elDataset = document.getElementById('vizDataset')
const elType = document.getElementById('vizType')
const elX = document.getElementById('vizX')
const elY = document.getElementById('vizY')
const elFilter = document.getElementById('vizFilter')
const elTitle = document.getElementById('vizTitle')
const elHint = document.getElementById('vizHint')

const elColsToggleAll = document.getElementById('colsToggleAll')
const elColsReset = document.getElementById('colsReset')
const elColPicker = document.getElementById('colPicker')

const elTrainRun = document.getElementById('trainRun')
const elTrainFetchWeb = document.getElementById('trainFetchWeb')
const elTrainPublish = document.getElementById('trainPublish')
const elTrainSeedLabels = document.getElementById('trainSeedLabels')
const elTrainStatus = document.getElementById('trainStatus')
const elTrainLog = document.getElementById('trainLog')

let __chart = null
let __table = null
let __active = null
let __columnState = null

function _getData() {
  return window.__dpdashData || { summary: {}, authors: [], domains: [], weekly_news: [], weekly_aff: [] }
}

function _toStr(v) {
  if (v === null || v === undefined) return ''
  return String(v)
}
function _toNum(v) {
  if (v === null || v === undefined) return null
  const n = Number(v)
  return Number.isFinite(n) ? n : null
}
function _looksNumeric(values) {
  let ok = 0
  let seen = 0
  for (let i = 0; i < values.length; i++) {
    const v = values[i]
    if (v === null || v === undefined || v === '') continue
    seen++
    const n = Number(v)
    if (Number.isFinite(n)) ok++
    if (seen >= 25) break
  }
  return seen > 0 && ok / seen >= 0.7
}
function _uniqueKeys(rows) {
  const set = new Set()
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]
    if (!r) continue
    Object.keys(r).forEach((k) => set.add(k))
  }
  return Array.from(set)
}
function _setOptions(select, opts, value) {
  select.innerHTML = ''
  opts.forEach((o) => {
    const opt = document.createElement('option')
    opt.value = o.value
    opt.textContent = o.label
    select.appendChild(opt)
  })
  if (value !== undefined && value !== null) select.value = value
}

const DATASET_META = [
  {
    key: 'authors',
    label: 'Authors',
    defaults: {
      type: 'scatter',
      x: 'alignment_score',
      y: 'factual_correctness_score'
    }
  },
  {
    key: 'domains',
    label: 'Domains',
    defaults: { type: 'scatter', x: 'bias_score', y: 'factual_score' }
  },
  {
    key: 'weekly_news',
    label: 'Weekly news',
    defaults: { type: 'line', x: 'week_start', y: 'mean_factual_score' }
  },
  {
    key: 'weekly_aff',
    label: 'Weekly affect',
    defaults: { type: 'line', x: 'week', y: 'targeted_msgs' }
  }
]

function _rowsFor(key) {
  const DATA = _getData()
  if (key === 'authors') return DATA.authors || []
  if (key === 'domains') return DATA.domains || []
  if (key === 'weekly_news') return DATA.weekly_news || []
  if (key === 'weekly_aff') return DATA.weekly_aff || []
  return []
}

function _metaFor(key) {
  return DATASET_META.find((d) => d.key === key) || DATASET_META[0]
}

_setOptions(
  elDataset,
  DATASET_META.map((d) => ({ value: d.key, label: d.label })),
  DATASET_META[0]?.key
)

function _applyFilter(rows, q) {
  const qq = (q || '').trim().toLowerCase()
  if (!qq) return rows
  const out = []
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]
    if (!r) continue
    const blob = Object.values(r)
      .map((v) => _toStr(v).toLowerCase())
      .join(' | ')
    if (blob.includes(qq)) out.push(r)
  }
  return out
}

function _groupBy(rows, key) {
  const m = new Map()
  for (let i = 0; i < rows.length; i++) {
    const r = rows[i]
    const k = _toStr(r?.[key] ?? '—') || '—'
    if (!m.has(k)) m.set(k, [])
    m.get(k).push(r)
  }
  return m
}

function _buildTable(rows) {
  if (__table) {
    try {
      __table.destroy()
    } catch (e) {}
    __table = null
  }
  const allKeys = _uniqueKeys(rows)
  const state = __columnState || {}
  const order = state.order || allKeys
  const hidden = new Set(state.hidden || [])
  const cols = order
    .filter((k) => allKeys.includes(k))
    .map((k) => {
      const sample = rows.slice(0, 50).map((r) => r?.[k])
      const numeric = _looksNumeric(sample)
      return {
        title: k,
        data: k,
        visible: !hidden.has(k),
        className: numeric ? 'dt-right' : '',
        render: (d, t) => {
          if (t === 'sort' || t === 'type') return numeric ? sortVal(Number(d)) : _toStr(d)
          if (d === null || d === undefined || d === '') return '—'
          if (numeric) return fmtScore(Number(d))
          return _toStr(d)
        }
      }
    })
  __table = new DataTable('#vizTable', {
    data: rows,
    columns: cols,
    pageLength: 15,
    order: [],
    scrollX: true,
    autoWidth: false,
    dom: "rt<'dt-bottom'ip>"
  })
}

function _buildChart(rows, type, xKey, yKey) {
  const ctx = document.getElementById('vizChart')
  if (__chart) {
    try {
      __chart.destroy()
    } catch (e) {}
    __chart = null
  }

  const xVals = rows.map((r) => r?.[xKey])
  const yVals = rows.map((r) => r?.[yKey])
  const xIsNum = _looksNumeric(xVals)
  const yIsNum = _looksNumeric(yVals)

  const groups = new Map([['', rows]])
  const groupNames = ['']

  const datasets = []
  if (type === 'scatter') {
    if (!xIsNum || !yIsNum) {
      elHint.textContent = 'Scatter requires numeric X and Y.'
    }
    groupNames.forEach((g, i) => {
      const pts = rows
        .map((r) => ({
          x: _toNum(r?.[xKey]),
          y: _toNum(r?.[yKey]),
          __label: r?.author ?? r?.domain ?? r?.week_start ?? r?.week ?? ''
        }))
        .filter((p) => p.x !== null && p.y !== null)
      datasets.push({
        label: `${yKey} vs ${xKey}`,
        data: pts,
        pointRadius: 3,
        borderWidth: 1,
        borderColor: __palette[i % __palette.length],
        backgroundColor: __palette[i % __palette.length]
      })
    })
  } else {
    const labels = rows.map((r) => _toStr(r?.[xKey] ?? ''))
    groupNames.forEach((g, i) => {
      const seriesRows = rows
      const agg = new Map()
      const cnt = new Map()
      for (let j = 0; j < seriesRows.length; j++) {
        const r = seriesRows[j]
        const lx = _toStr(r?.[xKey] ?? '')
        const vy = _toNum(r?.[yKey])
        if (vy === null) continue
        agg.set(lx, (agg.get(lx) || 0) + vy)
        cnt.set(lx, (cnt.get(lx) || 0) + 1)
      }
      const data = labels.map((lx) => {
        const c = cnt.get(lx) || 0
        if (!c) return null
        return (agg.get(lx) || 0) / c
      })
      datasets.push({
        label: yKey,
        data: data,
        tension: 0.25,
        pointRadius: type === 'line' ? 2 : 0,
        borderWidth: 2,
        borderColor: __palette[i % __palette.length],
        backgroundColor: type === 'bar' ? __accentSoft : 'transparent'
      })
    })
    __chart = new Chart(ctx, {
      type: type,
      data: { labels: labels, datasets: datasets },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { labels: { color: __muted } },
          tooltip: { callbacks: { label: (c) => `${c.dataset.label}: ${c.formattedValue}` } }
        },
        scales: {
          x: { ticks: { color: __muted }, grid: { color: __grid } },
          y: {
            ticks: { color: __muted },
            grid: { color: __grid },
            title: { display: true, text: yKey, color: __muted }
          }
        }
      }
    })
    return
  }

  __chart = new Chart(ctx, {
    type: 'scatter',
    data: { datasets: datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { labels: { color: __muted } },
        tooltip: {
          callbacks: {
            title: (items) => {
              const p = items?.[0]?.raw
              return p?.__label ? _toStr(p.__label) : ''
            },
            label: (c) => `(${c.raw.x}, ${c.raw.y})`
          }
        }
      },
      scales: {
        x: {
          ticks: { color: __muted },
          grid: { color: __grid },
          title: { display: true, text: xKey, color: __muted }
        },
        y: {
          ticks: { color: __muted },
          grid: { color: __grid },
          title: { display: true, text: yKey, color: __muted }
        }
      }
    }
  })
}

function _syncSelectorsForDataset(ds) {
  const rows = _rowsFor(ds.key)
  const keys = _uniqueKeys(rows)
  const opts = keys.map((k) => ({ value: k, label: k }))
  _setOptions(elX, opts, ds.defaults?.x)
  _setOptions(elY, opts, ds.defaults?.y)
  if (ds.defaults?.type) elType.value = ds.defaults.type
  _ensureColumnState(ds.key, keys)
  _renderColumnPicker(keys)
}

function _update() {
  const ds = __active || DATASET_META[0]
  const baseRows = _rowsFor(ds.key)
  const q = elFilter.value
  const rows = _applyFilter(baseRows, q)

  elHint.textContent = rows.length ? `${rows.length.toLocaleString()} rows` : 'No rows match filter.'
  elTitle.textContent = `${ds.label} · ${elType.value}`

  if (__table) {
    try {
      __table.clear()
      __table.rows.add(rows)
      __table.draw()
    } catch (e) {
      _buildTable(rows)
    }
  } else {
    _buildTable(rows)
  }

  _buildChart(rows, elType.value, elX.value, elY.value)
}

function _setDataset(key) {
  __active = _metaFor(key)
  _syncSelectorsForDataset(__active)
  if (elFilter) elFilter.value = ''
  _update()
}

elDataset.addEventListener('change', (e) => _setDataset(e.target.value))
elType.addEventListener('change', _update)
elX.addEventListener('change', _update)
elY.addEventListener('change', _update)
elFilter.addEventListener('input', _update)

_setDataset(elDataset.value)

async function _apiJson(path, opts) {
  const res = await fetch(path, opts || {})
  if (!res.ok) {
    const msg = await res.text().catch(() => '')
    throw new Error(`HTTP ${res.status}: ${msg || res.statusText}`)
  }
  return await res.json()
}

async function _refreshDataInPlace() {
  const data = await _apiJson('/api/data')
  window.__dpdashData = data
  if (typeof window.__dpdashRenderSummary === 'function') {
    try {
      window.__dpdashRenderSummary()
    } catch (e) {}
  }
  const key = elDataset.value
  __active = _metaFor(key)
  _syncSelectorsForDataset(__active)
  _update()
}

function _ensureColumnState(datasetKey, keys) {
  if (!window.__dpdashColState) window.__dpdashColState = {}
  if (!window.__dpdashColState[datasetKey]) {
    window.__dpdashColState[datasetKey] = { order: keys, hidden: [] }
  }
  __columnState = window.__dpdashColState[datasetKey]
}
function _renderColumnPicker(keys) {
  if (!elColPicker) return
  elColPicker.innerHTML = ''
  const state = __columnState || {}
  const hiddenSet = new Set(state.hidden || [])
  const order = state.order || keys
  order
    .filter((k) => keys.includes(k))
    .forEach((k) => {
      const chip = document.createElement('div')
      chip.className = 'colChip' + (hiddenSet.has(k) ? ' hidden' : '')
      chip.textContent = k
      chip.addEventListener('click', () => _toggleColumn(k))
      elColPicker.appendChild(chip)
    })
}
function _toggleColumn(col) {
  const dsKey = __active?.key
  if (!dsKey) return
  const state = window.__dpdashColState[dsKey]
  if (!state) return
  const allCols = _uniqueKeys(_rowsFor(dsKey))
  const hidden = state.hidden || []
  const idx = hidden.indexOf(col)
  if (idx === -1) {
    if (hidden.length >= allCols.length - 1) return
    hidden.push(col)
  } else {
    hidden.splice(idx, 1)
  }
  state.hidden = hidden
  __columnState = state
  _renderColumnPicker(allCols)
  if (__table) {
    const colIdx = __table.column(col).index()
    __table.column(colIdx).visible(!hidden.includes(col))
  }
}
function _resetColumns() {
  const dsKey = __active?.key
  if (!dsKey) return
  window.__dpdashColState[dsKey] = { order: _uniqueKeys(_rowsFor(dsKey)), hidden: [] }
  __columnState = window.__dpdashColState[dsKey]
  _renderColumnPicker(_uniqueKeys(_rowsFor(dsKey)))
  _update()
}
function _toggleAllColumns() {
  const dsKey = __active?.key
  if (!dsKey) return
  const state = window.__dpdashColState[dsKey]
  if (!state) return
  const allCols = _uniqueKeys(_rowsFor(dsKey))
  const currentlyHidden = state.hidden || []
  if (currentlyHidden.length === 0) {
    state.hidden = allCols.slice()
  } else {
    state.hidden = []
  }
  __columnState = state
  _renderColumnPicker(allCols)
  _update()
}

elColsToggleAll?.addEventListener('click', _toggleAllColumns)
elColsReset?.addEventListener('click', _resetColumns)

function _setTrainStatus(s) {
  if (!elTrainStatus) return
  elTrainStatus.textContent = s
}
function _setTrainLog(lines) {
  if (!elTrainLog) return
  elTrainLog.textContent = (lines || []).join('\n')
  try {
    elTrainLog.scrollTop = elTrainLog.scrollHeight
  } catch (e) {}
}

let __trainJobId = null
let __trainPoll = null
let __lastLog = []

async function _pollJob() {
  if (!__trainJobId) return
  const j = await _apiJson(`/api/jobs/${__trainJobId}`)
  const code = j.exit_code === null || j.exit_code === undefined ? '—' : String(j.exit_code)
  _setTrainStatus(`Job ${j.id} · ${j.status} · exit ${code}`)
  const logs = j.logs || []
  __lastLog = logs
  _setTrainLog(logs)

  if (j.status === 'success' || j.status === 'error') {
    if (__trainPoll) {
      clearInterval(__trainPoll)
      __trainPoll = null
    }
    if (j.status === 'success' && j.publish) {
      try {
        await _refreshDataInPlace()
      } catch (e) {}
    }
  }
}

async function _startTrain() {
  const payload = {
    fetch_web: Boolean(elTrainFetchWeb && elTrainFetchWeb.checked),
    publish: Boolean(!elTrainPublish || elTrainPublish.checked),
    seed_labels: elTrainSeedLabels ? elTrainSeedLabels.value || null : null
  }
  _setTrainStatus('Starting job...')
  const r = await _apiJson('/api/train', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  })
  __trainJobId = r.job_id
  _setTrainStatus(`Job ${__trainJobId} · running`)
  _setTrainLog(['(waiting for logs...)'])

  if (__trainPoll) clearInterval(__trainPoll)
  __trainPoll = setInterval(() => {
    _pollJob().catch((e) => _setTrainStatus('Poll error: ' + String(e)))
  }, 900)
  await _pollJob()
}

async function _initTrainUi() {
  if (!elTrainRun) return
  try {
    await _apiJson('/api/config')
    _setTrainStatus('Server: connected')
  } catch (e) {
    _setTrainStatus('Server: not reachable (start dev_server.py)')
  }

  elTrainRun.addEventListener('click', () => {
    _startTrain().catch((e) => {
      _setTrainStatus('Start error: ' + String(e))
      _setTrainLog(__lastLog)
    })
  })
}

_initTrainUi()
