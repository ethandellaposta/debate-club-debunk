const DATA = __DATA__;
function fmtPct(x){ if(x===null||x===undefined||Number.isNaN(x)) return "—"; return (Number(x)*100).toFixed(1)+"%"; }
function fmtNum(x){ if(x===null||x===undefined||Number.isNaN(x)) return "—"; return Number(x).toLocaleString(); }
function fmtScore(x){ if(x===null||x===undefined||Number.isNaN(x)) return "—"; return Number(x).toFixed(1); }
function sortVal(d){ return (d===null||d===undefined||Number.isNaN(d)) ? -1 : Number(d); }
function badgeConfidence(label, pct){
  label = label || "None";
  let cls="warn";
  if(label==="High") cls="good";
  if(label==="Low"||label==="None") cls="bad";
  const p = (pct===null||pct===undefined) ? "" : (" · "+pct+"%");
  return '<span class="badge"><span class="dot '+cls+'"></span>'+label+p+'</span>';
}

document.getElementById("range").textContent = DATA.summary.date_start + " → " + DATA.summary.date_end;
const cards = [
  {k:"Authors", v: fmtNum(DATA.summary.authors)},
  {k:"Messages (total)", v: fmtNum(DATA.summary.messages)},
  {k:"Unique domains shared", v: fmtNum(DATA.summary.unique_domains)},
  {k:"Calibrated domains", v: fmtNum(DATA.summary.calibrated_domains)},
];
document.getElementById("summaryCards").innerHTML = cards.map(c=>'<div class="card"><div class="k">'+c.k+'</div><div class="v">'+c.v+'</div></div>').join("");

// tabs
document.querySelectorAll(".tab").forEach(t=>{
  t.addEventListener("click", ()=>{
    document.querySelectorAll(".tab").forEach(x=>x.classList.remove("active"));
    t.classList.add("active");
    const name = t.dataset.tab;
    ["authors","sources","trends","polarization","about"].forEach(n=>{
      document.getElementById("tab-"+n).style.display = (n===name) ? "block" : "none";
    });
  });
});
