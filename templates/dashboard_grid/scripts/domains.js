// DOMAINS
const domains = DATA.domains
const domainCols = [
  { title: 'Domain', data: 'domain' },
  {
    title: 'Shares',
    data: 'shares',
    className: 'dt-right',
    render: (d, t) => (t === 'sort' || t === 'type' ? sortVal(d) : fmtNum(d))
  },
  { title: 'Factual', data: 'factual_label', render: (d) => d ?? '—' },
  { title: 'Bias', data: 'bias_label', render: (d) => d ?? '—' },
  { title: 'Credibility', data: 'credibility_label', render: (d) => d ?? '—' },
  {
    title: 'Factual score',
    data: 'factual_score',
    className: 'dt-right',
    render: (d, t) => (t === 'sort' || t === 'type' ? sortVal(d) : d == null ? '—' : fmtScore(d))
  },
  {
    title: 'Bias score',
    data: 'bias_score',
    className: 'dt-right',
    render: (d, t) => (t === 'sort' || t === 'type' ? sortVal(d) : d == null ? '—' : fmtScore(d))
  },
  { title: 'Calibrated?', data: 'is_calibrated', render: (d) => (d ? 'Yes' : 'No') }
]
const domainsTable = new DataTable('#domainsTable', {
  data: domains,
  columns: domainCols,
  pageLength: 15,
  order: [[1, 'desc']],
  scrollX: true,
  autoWidth: false,
  dom: "rt<'dt-bottom'ip>"
})
document
  .getElementById('domainsSearch')
  .addEventListener('input', (e) => domainsTable.search(e.target.value).draw())
document
  .getElementById('domainsPageLen')
  .addEventListener('change', (e) => domainsTable.page.len(Number(e.target.value)).draw())
