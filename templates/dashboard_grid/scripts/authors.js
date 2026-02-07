// AUTHORS
const authors = DATA.authors
function renderBoldScore(d, type) {
  return type === 'sort' || type === 'type' ? sortVal(d) : d == null ? '—' : '<b>' + fmtScore(d) + '</b>'
}
function renderPct(d, type) {
  return type === 'sort' || type === 'type' ? sortVal(d) : fmtPct(d)
}
function renderNum(d, type) {
  return type === 'sort' || type === 'type' ? sortVal(d) : fmtNum(d)
}
function renderScore(d, type) {
  return type === 'sort' || type === 'type' ? sortVal(d) : d == null ? '—' : fmtScore(d)
}

const authorsCols = [
  { title: 'Author', data: 'author' },
  { title: 'Factual score', data: 'factual_correctness_score', render: renderBoldScore },
  {
    title: 'Confidence',
    data: null,
    render: (d, t, row) => badgeConfidence(row.factual_confidence_label, row.factual_confidence)
  },
  { title: 'Calibrated links', data: 'calibrated_links_est', className: 'dt-right', render: renderNum },
  { title: 'Messages', data: 'messages', className: 'dt-right', render: renderNum },
  { title: 'Alignment', data: 'alignment_bucket', render: (d) => d ?? '—' },
  { title: 'Outgroup neg.', data: 'outgroup_neg_rate', className: 'dt-right', render: renderPct },
  { title: 'Reactions', data: 'reactions_received', className: 'dt-right', render: renderNum },
  {
    title: 'Politics salience',
    data: 'salience_rate',
    className: 'dt-right',
    render: renderPct,
    visible: false
  },
  {
    title: 'Low-factual share',
    data: 'low_factual_rate',
    className: 'dt-right',
    render: renderPct,
    visible: false
  },
  {
    title: 'Mean factual',
    data: 'mean_factual_score',
    className: 'dt-right',
    render: renderScore,
    visible: false
  },
  { title: 'Mean bias', data: 'mean_bias_score', className: 'dt-right', render: renderScore, visible: false },
  {
    title: 'Affect pol. gap',
    data: 'affective_polarization_gap',
    className: 'dt-right',
    render: renderScore,
    visible: false
  },
  { title: 'Toxicity', data: 'toxicity_rate', className: 'dt-right', render: renderPct, visible: false }
]

let minCal = 0
let authorsTable = null
$.fn.dataTable.ext.search.push(function (settings, data, dataIndex) {
  if (settings.nTable.id !== 'authorsTable') return true
  const row =
    settings.aoData?.[dataIndex]?._aData || (authorsTable ? authorsTable.row(dataIndex).data() : null)
  if (!row) return true
  const v = row.calibrated_links_est || 0
  return v >= minCal
})

authorsTable = new DataTable('#authorsTable', {
  data: authors,
  columns: authorsCols,
  pageLength: 15,
  order: [[1, 'desc']],
  scrollX: true,
  autoWidth: false,
  dom: "rt<'dt-bottom'ip>"
})

document
  .getElementById('authorsSearch')
  .addEventListener('input', (e) => authorsTable.search(e.target.value).draw())
document
  .getElementById('authorsPageLen')
  .addEventListener('change', (e) => authorsTable.page.len(Number(e.target.value)).draw())
document.getElementById('authorsMinCal').addEventListener('change', (e) => {
  minCal = Number(e.target.value)
  authorsTable.draw()
})

const sortMap = {
  factual: [1, 'desc'],
  messages: [4, 'desc'],
  reactions: [7, 'desc'],
  salience: [8, 'desc'],
  outneg: [6, 'desc']
}
document
  .getElementById('authorsSort')
  .addEventListener('change', (e) => authorsTable.order([sortMap[e.target.value] || sortMap.factual]).draw())

function setView(view) {
  const all = view === 'all'
  for (let i = 8; i < authorsCols.length; i++) authorsTable.column(i).visible(all, false)
  authorsTable.columns.adjust().draw(false)
}
setView('core')
document.querySelectorAll('#authorsViewSeg button').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('#authorsViewSeg button').forEach((b) => b.classList.remove('active'))
    btn.classList.add('active')
    setView(btn.dataset.view)
  })
})
$('#authorsTable tbody').on('click', 'tr', function (e) {
  const row = authorsTable.row(this).data()
  if (!row || !row.author_page) return
  const href = row.author_page
  if (e && (e.metaKey || e.ctrlKey)) window.open(href, '_blank')
  else window.location.href = href
})
