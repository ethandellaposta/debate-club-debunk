from __future__ import annotations
import re
from collections import Counter

import numpy as np
import pandas as pd
from pathlib import Path

from .text_utils import extract_urls, domain_from_url, DEFAULT_PLATFORM_DOMAINS, is_platform_domain
from .template_builder import load_dashboard_template, minify_html
from .mbfc import load_mbfc
from .network import graph_metrics
from .sentiment import simple_compound
from .scoring import compute_factual_correctness_proxy

import hashlib
import html as html_lib
import json
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

POLITICS_TERMS_PATH = Path(__file__).parent / "data" / "politics_terms.txt"
LEFT_TARGETS_PATH = Path(__file__).parent / "data" / "left_targets.txt"
RIGHT_TARGETS_PATH = Path(__file__).parent / "data" / "right_targets.txt"

def _load_terms(path: Path) -> list[str]:
    if path.exists():
        return [line.strip().lower() for line in path.read_text().splitlines() if line.strip()]
    return []

POLITICS_TERMS = _load_terms(POLITICS_TERMS_PATH) or [
    "election","vote","voting","ballot","democrat","democrats","republican","republicans",
    "liberal","liberals","conservative","conservatives","maga","trump","biden","kamala","harris",
    "senate","congress","supreme court","scotus","immigration","abortion","gun","guns","lgbt","trans",
    "ukraine","israel","gaza","palestine","politics"
]
LEFT_TARGETS = ["democrat","democrats","liberal","liberals","leftist","leftists","progressive","progressives","woke","sjw","antifa","socialist","socialists","communist","communists"]
RIGHT_TARGETS = ["republican","republicans","conservative","conservatives","right-wing","rightwing","maga","trump","trumpers","gop","qanon"]

def _compile_terms_regex(terms: list[str]) -> re.Pattern | None:
    parts: list[str] = []
    for t in terms:
        if not isinstance(t, str):
            continue
        tt = t.strip().lower()
        if tt:
            parts.append(re.escape(tt))
    if not parts:
        return None
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", flags=re.IGNORECASE)

POLITICALISH_RE = _compile_terms_regex(POLITICS_TERMS + LEFT_TARGETS + RIGHT_TARGETS)

def politicalish_messages(messages: pd.DataFrame) -> pd.DataFrame:
    cols = ["author", "author_key", "content", "word_count"]
    if messages is None or messages.empty:
        return pd.DataFrame(columns=cols)
    use_cols = ["author_name", "content"]
    if "word_count" in messages.columns:
        use_cols.append("word_count")
    df = messages[use_cols].copy()
    df["author"] = df["author_name"].astype(str).str.strip()
    df["author_key"] = df["author"].str.lower()
    df["content"] = df["content"].fillna("").astype(str)
    if "word_count" not in df.columns:
        df["word_count"] = np.nan
    if POLITICALISH_RE is None:
        return pd.DataFrame(columns=cols)
    mask = df["content"].str.lower().str.contains(POLITICALISH_RE, regex=True)
    df = df[mask].copy()
    df = df[df["content"].str.len() > 0].copy()
    df["word_count"] = pd.to_numeric(df["word_count"], errors="coerce").fillna(0).astype(int)
    return df[cols]

def politicalish_corpus_by_author(pol_msgs: pd.DataFrame, max_msgs_per_author: int = 2000, max_chars_per_author: int = 200000) -> pd.DataFrame:
    cols = ["author", "author_key", "political_messages", "political_words", "political_text"]
    if pol_msgs is None or pol_msgs.empty:
        return pd.DataFrame(columns=cols)
    df = pol_msgs.copy()
    df["content"] = df["content"].fillna("").astype(str)
    df = df[df["content"].str.len() > 0].copy()
    if max_msgs_per_author and int(max_msgs_per_author) > 0:
        df = df.groupby("author_key", sort=False).head(int(max_msgs_per_author)).copy()

    def join_cap(s: pd.Series) -> str:
        t = "\n".join(s.tolist()).strip()
        if len(t) > int(max_chars_per_author):
            t = t[: int(max_chars_per_author)]
        return t

    agg = df.groupby("author_key").agg(
        author=("author", "first"),
        political_messages=("content", "size"),
        political_words=("word_count", "sum"),
        political_text=("content", join_cap),
    ).reset_index()
    agg["political_messages"] = pd.to_numeric(agg["political_messages"], errors="coerce").fillna(0).astype(int)
    agg["political_words"] = pd.to_numeric(agg["political_words"], errors="coerce").fillna(0).astype(int)
    return agg[cols]

def _text_weight_from_words(political_words: pd.Series, base: float = 0.6, span: float = 0.3, norm_words: float = 2000.0) -> pd.Series:
    w = pd.to_numeric(political_words, errors="coerce").fillna(0).astype(float)
    frac = (np.log1p(w) / np.log1p(float(norm_words))).clip(0, 1)
    return (float(base) + float(span) * frac).clip(0, 1)

def _fit_tfidf_ridge(texts: pd.Series, y: np.ndarray, max_features: int = 20000, min_df: int = 2) -> tuple[object | None, object | None]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import Ridge
    except Exception:
        return None, None

    if texts is None or len(texts) < 2:
        return None, None
    vect = TfidfVectorizer(stop_words="english", max_features=int(max_features), ngram_range=(1, 2), min_df=int(min_df))
    X = vect.fit_transform(texts.fillna("").astype(str))
    if X.shape[0] < 2 or X.shape[1] < 2:
        return None, None
    model = Ridge(alpha=1.0)
    try:
        model.fit(X, y)
    except Exception:
        return None, None
    return vect, model

def infer_alignment_from_text(pol_msgs: pd.DataFrame, label_map: pd.DataFrame, max_train_msgs_per_author: int = 800) -> pd.DataFrame:
    cols = ["author_key", "alignment_score_text", "alignment_text_messages"]
    if pol_msgs is None or pol_msgs.empty:
        return pd.DataFrame(columns=cols)
    if label_map is None or label_map.empty:
        return pd.DataFrame(columns=cols)
    if "author_key" not in label_map.columns or "seed_ideology" not in label_map.columns:
        return pd.DataFrame(columns=cols)

    train = pol_msgs.merge(label_map[["author_key", "seed_ideology"]], on="author_key", how="inner")
    if train.empty:
        return pd.DataFrame(columns=cols)
    train["seed_ideology"] = pd.to_numeric(train["seed_ideology"], errors="coerce")
    train = train.dropna(subset=["seed_ideology"]).copy()
    if train.empty:
        return pd.DataFrame(columns=cols)
    train["word_count"] = pd.to_numeric(train.get("word_count", 0), errors="coerce").fillna(0).astype(int)
    train = train[train["word_count"] >= 3].copy()
    if train.empty:
        return pd.DataFrame(columns=cols)

    if max_train_msgs_per_author and int(max_train_msgs_per_author) > 0:
        try:
            train = train.groupby("author_key", group_keys=False).apply(
                lambda x: x.sample(n=min(len(x), int(max_train_msgs_per_author)), random_state=0)
            )
        except Exception:
            train = train.groupby("author_key", sort=False).head(int(max_train_msgs_per_author)).copy()

    vect, model = _fit_tfidf_ridge(train["content"], train["seed_ideology"].astype(float).to_numpy(), max_features=25000, min_df=2)
    if vect is None or model is None:
        return pd.DataFrame(columns=cols)

    try:
        X_all = vect.transform(pol_msgs["content"].fillna("").astype(str))
        pred = model.predict(X_all)
    except Exception:
        return pd.DataFrame(columns=cols)

    tmp = pol_msgs[["author_key"]].copy()
    tmp["pred"] = pd.to_numeric(pred, errors="coerce")
    out = tmp.groupby("author_key")["pred"].mean().rename("alignment_score_text").reset_index()
    cnt = tmp.groupby("author_key").size().rename("alignment_text_messages").reset_index()
    out = out.merge(cnt, on="author_key", how="left")
    out["alignment_score_text"] = pd.to_numeric(out["alignment_score_text"], errors="coerce").clip(-1, 1)
    out["alignment_text_messages"] = pd.to_numeric(out["alignment_text_messages"], errors="coerce").fillna(0).astype(int)
    return out[cols]

def infer_factual_score_from_text(pol_corpus: pd.DataFrame, targets: pd.DataFrame) -> pd.DataFrame:
    cols = ["author_key", "factual_correctness_score_text"]
    if pol_corpus is None or pol_corpus.empty:
        return pd.DataFrame(columns=cols)
    if targets is None or targets.empty:
        return pd.DataFrame(columns=cols)
    if "author_key" not in pol_corpus.columns or "political_text" not in pol_corpus.columns:
        return pd.DataFrame(columns=cols)
    if "author_key" not in targets.columns or "factual_correctness_score_links" not in targets.columns:
        return pd.DataFrame(columns=cols)

    df = targets.merge(pol_corpus[["author_key", "political_text", "political_words"]], on="author_key", how="left")
    df["factual_correctness_score_links"] = pd.to_numeric(df["factual_correctness_score_links"], errors="coerce")
    df["calibrated_links_est"] = pd.to_numeric(df.get("calibrated_links_est", np.nan), errors="coerce")
    df["political_words"] = pd.to_numeric(df.get("political_words", 0), errors="coerce").fillna(0).astype(int)
    df["political_text"] = df["political_text"].fillna("").astype(str)

    train = df.dropna(subset=["factual_correctness_score_links"]).copy()
    train = train[train["political_text"].str.len() >= 100].copy()
    train = train[train.get("calibrated_links_est", 0).fillna(0) >= 5].copy()
    if len(train) < 6:
        return pd.DataFrame(columns=cols)

    vect, model = _fit_tfidf_ridge(train["political_text"], train["factual_correctness_score_links"].astype(float).to_numpy(), max_features=30000, min_df=2)
    if vect is None or model is None:
        return pd.DataFrame(columns=cols)

    all_txt = pol_corpus[["author_key", "political_text"]].copy()
    all_txt["political_text"] = all_txt["political_text"].fillna("").astype(str)
    all_txt = all_txt[all_txt["political_text"].str.len() >= 50].copy()
    if all_txt.empty:
        return pd.DataFrame(columns=cols)
    try:
        X = vect.transform(all_txt["political_text"])
        pred = model.predict(X)
    except Exception:
        return pd.DataFrame(columns=cols)

    out = all_txt[["author_key"]].copy()
    out["factual_correctness_score_text"] = pd.to_numeric(pred, errors="coerce").clip(0, 100)
    return out[cols]

def week_start(ts: pd.Timestamp) -> pd.Timestamp:
    return (ts - pd.Timedelta(days=ts.weekday())).normalize()

def _url_cache_key(url: str) -> str:
    return hashlib.sha1(url.encode("utf-8")).hexdigest()

def _cache_path(cache_dir: Path, url: str) -> Path:
    return cache_dir / f"{_url_cache_key(url)}.json"

def _read_cache_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

def _write_cache_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)

def _decode_bytes(data: bytes, content_type: str | None) -> str:
    enc = "utf-8"
    if isinstance(content_type, str) and content_type:
        m = re.search(r"charset=([A-Za-z0-9_\-]+)", content_type, flags=re.IGNORECASE)
        if m:
            enc = m.group(1)
    try:
        return data.decode(enc, errors="ignore")
    except Exception:
        return data.decode("utf-8", errors="ignore")

def _html_to_text(raw: str, max_chars: int = 20000) -> str:
    if not isinstance(raw, str) or not raw:
        return ""
    raw = re.sub(r"<script\b[^>]*>.*?</script>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    raw = re.sub(r"<style\b[^>]*>.*?</style>", " ", raw, flags=re.IGNORECASE | re.DOTALL)
    raw = re.sub(r"<!--.*?-->", " ", raw, flags=re.DOTALL)
    raw = re.sub(r"<[^>]+>", " ", raw)
    txt = html_lib.unescape(raw)
    txt = re.sub(r"\s+", " ", txt).strip()
    if len(txt) > max_chars:
        txt = txt[:max_chars]
    return txt

def get_url_text(url: str, cache_dir: Path, fetch_web: bool, timeout_s: int = 12, max_bytes: int = 2_000_000, max_chars: int = 20000) -> tuple[str | None, bool]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    p = _cache_path(cache_dir, url)
    if p.exists():
        cached = _read_cache_json(p)
        if isinstance(cached, dict):
            t = cached.get("text")
            if isinstance(t, str) and t:
                return t, True
            if not fetch_web:
                return None, True
        elif not fetch_web:
            return None, True

    if not fetch_web:
        return None, False

    fetched_at = time.time()
    status = None
    content_type = None
    final_url = None
    err = None
    text = ""
    try:
        req = Request(url, headers={"User-Agent": "dpdash/1.0"})
        with urlopen(req, timeout=timeout_s) as resp:
            status = int(getattr(resp, "status", None) or 0) or None
            final_url = resp.geturl()
            content_type = resp.headers.get("Content-Type")
            data = resp.read(max_bytes)
        if content_type is None or "text" in content_type.lower() or "html" in content_type.lower():
            raw = _decode_bytes(data, content_type)
            text = _html_to_text(raw, max_chars=max_chars)
    except HTTPError as e:
        status = int(getattr(e, "code", None) or 0) or None
        err = str(e)
    except URLError as e:
        err = str(e)
    except Exception as e:
        err = str(e)

    payload = {
        "url": url,
        "final_url": final_url,
        "fetched_at": fetched_at,
        "status": status,
        "content_type": content_type,
        "text": text,
        "error": err,
    }
    try:
        _write_cache_json(p, payload)
    except Exception:
        pass

    return (text if text else None), False

def build_domain_web_texts(link_df: pd.DataFrame, cache_dir: Path, fetch_web: bool, max_urls_per_domain: int = 3, max_total_urls: int = 1500, min_page_chars: int = 200, min_domain_chars: int = 400, max_domain_chars: int = 40000) -> pd.DataFrame:
    cols = ["domain", "domain_text", "web_pages_used", "web_text_chars"]
    if link_df.empty or "domain" not in link_df.columns or "url" not in link_df.columns:
        return pd.DataFrame(columns=cols)
    df = link_df.copy()
    if "is_platform" in df.columns:
        df = df[~df["is_platform"].fillna(False).astype(bool)].copy()
    if df.empty:
        return pd.DataFrame(columns=cols)

    url_counts = df.groupby(["domain", "url"]).size().rename("shares").reset_index()
    url_counts = url_counts.sort_values(["domain", "shares"], ascending=[True, False])
    top = url_counts.groupby("domain").head(max_urls_per_domain).reset_index(drop=True)
    if len(top) > max_total_urls:
        top = top.sort_values("shares", ascending=False).head(max_total_urls)

    rows: list[dict] = []
    for domain, g in top.groupby("domain"):
        texts: list[str] = []
        used = 0
        for u in g["url"].tolist():
            t, _ = get_url_text(u, cache_dir=cache_dir, fetch_web=fetch_web)
            if isinstance(t, str) and len(t) >= min_page_chars:
                texts.append(t)
                used += 1
        joined = "\n".join(texts).strip()
        if len(joined) > max_domain_chars:
            joined = joined[:max_domain_chars]
        if len(joined) < min_domain_chars:
            continue
        rows.append({
            "domain": domain,
            "domain_text": joined,
            "web_pages_used": int(used),
            "web_text_chars": int(len(joined)),
        })
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)

def _bias_label_from_score(score: float | int | None) -> str | None:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    s = float(score)
    if s <= -0.75:
        return "left"
    if s <= -0.25:
        return "left-center"
    if s < 0.25:
        return "neutral"
    if s < 0.75:
        return "right-center"
    return "right"

def _factual_label_from_score(score: float | int | None) -> str | None:
    if score is None or (isinstance(score, float) and np.isnan(score)):
        return None
    s = float(score)
    if s <= 0.25:
        return "low"
    if s < 0.75:
        return "mixed"
    return "high"

def _weighted_mean(values: pd.Series, weights: pd.Series | None) -> float | None:
    v = pd.to_numeric(values, errors="coerce")
    if weights is None:
        m = v.dropna()
        return float(m.mean()) if not m.empty else None
    w = pd.to_numeric(weights, errors="coerce")
    mask = v.notna() & w.notna() & (w > 0)
    if mask.sum() == 0:
        return None
    vv = v.loc[mask].astype(float).to_numpy()
    ww = w.loc[mask].astype(float).to_numpy()
    try:
        return float(np.average(vv, weights=ww))
    except Exception:
        return float(v.loc[mask].mean())

def infer_domain_calibration_from_web(dom_cal: pd.DataFrame, domain_texts: pd.DataFrame, min_similarity: float = 0.20, top_k: int = 5) -> pd.DataFrame:
    if dom_cal.empty:
        return dom_cal
    if domain_texts is None or domain_texts.empty:
        out = dom_cal.copy()
        out["is_mbfc_calibrated"] = out.get("is_calibrated", False)
        out["calibration_method"] = pd.Series([None] * len(out), index=out.index, dtype="object")
        out.loc[out["is_mbfc_calibrated"].fillna(False).astype(bool), "calibration_method"] = "mbfc"
        out["inference_confidence"] = np.nan
        out["inferred_from_domain"] = pd.Series([None] * len(out), index=out.index, dtype="object")

        bias_base = _weighted_mean(out.get("bias_score"), out.get("shares"))
        fact_base = _weighted_mean(out.get("factual_score"), out.get("shares"))
        if bias_base is None or (isinstance(bias_base, float) and np.isnan(bias_base)):
            bias_base = 0.0
        if fact_base is None or (isinstance(fact_base, float) and np.isnan(fact_base)):
            fact_base = 0.5

        bias = pd.to_numeric(out.get("bias_score"), errors="coerce")
        fact = pd.to_numeric(out.get("factual_score"), errors="coerce")
        missing = bias.isna() | fact.isna()
        if missing.any():
            out.loc[missing, "bias_score"] = bias.where(~missing, float(bias_base))
            out.loc[missing, "factual_score"] = fact.where(~missing, float(fact_base))
            out.loc[missing, "bias_label"] = [(_bias_label_from_score(x) or "") for x in out.loc[missing, "bias_score"].astype(float).tolist()]
            out.loc[missing, "factual_label"] = [(_factual_label_from_score(x) or "") for x in out.loc[missing, "factual_score"].astype(float).tolist()]
            out.loc[missing, "credibility_label"] = out.loc[missing, "factual_label"]
            out.loc[missing & out["calibration_method"].isna(), "calibration_method"] = "imputed"
            out.loc[missing & out["inference_confidence"].isna(), "inference_confidence"] = 0.0

        out["is_calibrated"] = pd.to_numeric(out.get("bias_score"), errors="coerce").notna() & pd.to_numeric(out.get("factual_score"), errors="coerce").notna()
        return out

    out = dom_cal.merge(domain_texts, on="domain", how="left")
    out["is_mbfc_calibrated"] = out.get("is_calibrated", False).fillna(False).astype(bool)
    out["calibration_method"] = pd.Series([None] * len(out), index=out.index, dtype="object")
    out.loc[out["is_mbfc_calibrated"].fillna(False).astype(bool), "calibration_method"] = "mbfc"
    out["inference_confidence"] = np.nan
    out["inferred_from_domain"] = pd.Series([None] * len(out), index=out.index, dtype="object")

    text = out.get("domain_text")
    if text is None:
        return out
    text = text.fillna("").astype(str)
    mask_text = text.str.len() >= 400
    if mask_text.sum() == 0:
        out = out.drop(columns=["domain_text"], errors="ignore")
        return out

    dt = out.loc[mask_text, ["domain", "domain_text", "is_mbfc_calibrated", "bias_score", "factual_score"]].copy()
    dt["orig_idx"] = dt.index
    dt = dt.reset_index(drop=True)

    labeled = dt["is_mbfc_calibrated"].fillna(False).astype(bool)
    unlabeled = ~labeled
    if labeled.sum() < 5 or unlabeled.sum() == 0:
        out = out.drop(columns=["domain_text"], errors="ignore")
        return out

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except Exception:
        out = out.drop(columns=["domain_text"], errors="ignore")
        return out

    vect = TfidfVectorizer(stop_words="english", max_features=20000, ngram_range=(1, 2), min_df=1)
    X = vect.fit_transform(dt["domain_text"].astype(str))

    label_idx = np.where(labeled.to_numpy())[0]
    unlabel_idx = np.where(unlabeled.to_numpy())[0]
    sim = cosine_similarity(X[unlabel_idx], X[label_idx])
    if sim.size == 0:
        out = out.drop(columns=["domain_text"], errors="ignore")
        return out

    k = int(max(1, min(top_k, sim.shape[1])))
    topk = np.argsort(-sim, axis=1)[:, :k]
    topk_sims = np.take_along_axis(sim, topk, axis=1)
    best_sim = topk_sims[:, 0]

    weights = topk_sims / (topk_sims.sum(axis=1, keepdims=True) + 1e-12)
    label_bias = dt.loc[label_idx, "bias_score"].astype(float).to_numpy()
    label_fact = dt.loc[label_idx, "factual_score"].astype(float).to_numpy()
    pred_bias = (weights * label_bias[topk]).sum(axis=1)
    pred_fact = (weights * label_fact[topk]).sum(axis=1)
    label_domains = dt.loc[label_idx, "domain"].astype(str).to_numpy()
    inferred_from = label_domains[topk[:, 0]]

    keep = best_sim >= float(min_similarity)
    if keep.any():
        target_rows = dt.loc[unlabel_idx, "orig_idx"].to_numpy()[keep]
        out.loc[target_rows, "bias_score"] = pred_bias[keep]
        out.loc[target_rows, "factual_score"] = pred_fact[keep]
        out.loc[target_rows, "bias_label"] = [(_bias_label_from_score(x) or "") for x in pred_bias[keep]]
        out.loc[target_rows, "factual_label"] = [(_factual_label_from_score(x) or "") for x in pred_fact[keep]]
        out.loc[target_rows, "credibility_label"] = out.loc[target_rows, "factual_label"]
        out.loc[target_rows, "is_calibrated"] = True
        out.loc[target_rows, "calibration_method"] = "inferred"
        out.loc[target_rows, "inference_confidence"] = best_sim[keep].astype(float)
        out.loc[target_rows, "inferred_from_domain"] = inferred_from[keep]

    out = out.drop(columns=["domain_text"], errors="ignore")

    # Impute remaining unscored domains so that every encountered domain has a score.
    bias_base = _weighted_mean(
        out.loc[out.get("calibration_method").isin(["mbfc", "inferred"]) if "calibration_method" in out.columns else out.get("is_mbfc_calibrated", False), "bias_score"],
        out.loc[out.get("calibration_method").isin(["mbfc", "inferred"]) if "calibration_method" in out.columns else out.get("is_mbfc_calibrated", False), "shares"] if "shares" in out.columns else None,
    )
    fact_base = _weighted_mean(
        out.loc[out.get("calibration_method").isin(["mbfc", "inferred"]) if "calibration_method" in out.columns else out.get("is_mbfc_calibrated", False), "factual_score"],
        out.loc[out.get("calibration_method").isin(["mbfc", "inferred"]) if "calibration_method" in out.columns else out.get("is_mbfc_calibrated", False), "shares"] if "shares" in out.columns else None,
    )
    if bias_base is None or (isinstance(bias_base, float) and np.isnan(bias_base)):
        bias_base = 0.0
    if fact_base is None or (isinstance(fact_base, float) and np.isnan(fact_base)):
        fact_base = 0.5

    bias = pd.to_numeric(out.get("bias_score"), errors="coerce")
    fact = pd.to_numeric(out.get("factual_score"), errors="coerce")
    missing = bias.isna() | fact.isna()
    if missing.any():
        out.loc[missing, "bias_score"] = bias.where(~missing, float(bias_base))
        out.loc[missing, "factual_score"] = fact.where(~missing, float(fact_base))
        out.loc[missing, "bias_label"] = [(_bias_label_from_score(x) or "") for x in out.loc[missing, "bias_score"].astype(float).tolist()]
        out.loc[missing, "factual_label"] = [(_factual_label_from_score(x) or "") for x in out.loc[missing, "factual_score"].astype(float).tolist()]
        out.loc[missing, "credibility_label"] = out.loc[missing, "factual_label"]
        out.loc[missing & out["calibration_method"].isna(), "calibration_method"] = "imputed"
        out.loc[missing & out["inference_confidence"].isna(), "inference_confidence"] = 0.0

    out["is_calibrated"] = pd.to_numeric(out.get("bias_score"), errors="coerce").notna() & pd.to_numeric(out.get("factual_score"), errors="coerce").notna()
    return out

def build_link_table(messages: pd.DataFrame, embeds: pd.DataFrame, platform_domains: set[str]) -> pd.DataFrame:
    rows = []
    for _, r in messages[["message_id","author_name","timestamp_iso","content"]].iterrows():
        urls = extract_urls(r.get("content"))
        for u in urls:
            d = domain_from_url(u)
            if not d: continue
            rows.append({"message_id": r["message_id"], "author": r["author_name"], "timestamp": r["timestamp_iso"],
                         "url": u, "domain": d, "is_platform": is_platform_domain(d, platform_domains), "source":"message"})
    for _, r in embeds[["message_id","author_name","timestamp_iso","url"]].iterrows():
        u = r.get("url")
        if not isinstance(u, str) or not u: continue
        d = domain_from_url(u)
        if not d: continue
        rows.append({"message_id": r["message_id"], "author": r["author_name"], "timestamp": r["timestamp_iso"],
                     "url": u, "domain": d, "is_platform": is_platform_domain(d, platform_domains), "source":"embed"})
    df = pd.DataFrame(rows)
    if df.empty: return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()
    df["week_start"] = df["timestamp"].apply(week_start)
    return df

def domain_calibration(link_df: pd.DataFrame, mbfc: pd.DataFrame) -> pd.DataFrame:
    if link_df.empty:
        return pd.DataFrame(columns=["domain","shares","bias_label","factual_label","credibility_label","bias_score","factual_score","is_calibrated"])
    shares = link_df.groupby("domain").size().rename("shares").reset_index()
    out = shares.merge(mbfc, on="domain", how="left")
    out["is_calibrated"] = out["is_calibrated"].fillna(False)
    return out.sort_values("shares", ascending=False)

def author_source_calibration(link_df: pd.DataFrame, dom_cal: pd.DataFrame) -> pd.DataFrame:
    if link_df.empty:
        return pd.DataFrame(columns=["author","link_shares","unique_domains","calibrated_share_rate","mean_bias_score","mean_factual_score","low_factual_rate","mixed_factual_rate","high_factual_rate","domain_entropy"])
    use_cols = ["domain", "bias_score", "factual_score", "factual_label", "is_calibrated"]
    if "calibration_method" in dom_cal.columns:
        use_cols.append("calibration_method")
    tmp = link_df.merge(dom_cal[use_cols], on="domain", how="left")
    tmp["is_calibrated"] = tmp.get("is_calibrated", False).fillna(False).astype(bool)
    if "calibration_method" not in tmp.columns:
        tmp["calibration_method"] = pd.Series([None] * len(tmp), index=tmp.index, dtype="object")
    tmp["is_quality_calibrated"] = tmp["calibration_method"].isin(["mbfc", "inferred"]) & tmp["is_calibrated"]
    g = tmp.groupby("author")
    link_shares = g.size().rename("link_shares")
    uniq = g["domain"].nunique().rename("unique_domains")
    cal_rate = g["is_quality_calibrated"].mean().rename("calibrated_share_rate")

    def mean_cal(x, col):
        m = x.loc[x["is_quality_calibrated"]==True, col]
        return float(m.mean()) if len(m) else np.nan

    def rate_quality_label(x, label: str) -> float:
        q = x.loc[x["is_quality_calibrated"]==True, "factual_label"].astype(str)
        if len(q) == 0:
            return np.nan
        if label == "mixed":
            return float(q.isin(["mixed", "medium"]).mean())
        return float((q == label).mean())

    means = g.apply(lambda x: pd.Series({
        "mean_bias_score": mean_cal(x, "bias_score"),
        "mean_factual_score": mean_cal(x, "factual_score"),
        "low_factual_rate": rate_quality_label(x, "low"),
        "mixed_factual_rate": rate_quality_label(x, "mixed"),
        "high_factual_rate": rate_quality_label(x, "high"),
        "domain_entropy": float(-(x["domain"].value_counts(normalize=True) * np.log2(x["domain"].value_counts(normalize=True)+1e-12)).sum()),
    }))
    out = pd.concat([link_shares, uniq, cal_rate, means], axis=1).reset_index().rename(columns={"index":"author"})
    return out

def compute_salience(messages: pd.DataFrame) -> pd.DataFrame:
    df = messages[["author_name","content","word_count"]].copy()
    df["content"] = df["content"].fillna("").astype(str).str.lower()
    df["is_political"] = False
    for t in POLITICS_TERMS:
        df["is_political"] = df["is_political"] | df["content"].str.contains(r"\b"+re.escape(t)+r"\b", regex=True)
    g = df.groupby("author_name")
    return pd.DataFrame({
        "author": g.size().index,
        "messages": g.size().values.astype(int),
        "words": g["word_count"].sum().fillna(0).values.astype(int),
        "avg_words": (g["word_count"].mean().fillna(0).values.astype(float)).round(2),
        "salience_rate": g["is_political"].mean().fillna(0).values.astype(float),
    })

def compute_toxicity_proxy(messages: pd.DataFrame) -> pd.DataFrame:
    prof = {"fuck","fucking","shit","bitch","asshole","dumbass","retard","cunt","slut","whore","faggot"}
    df = messages[["author_name","content"]].copy()
    df["content"] = df["content"].fillna("").astype(str).str.lower()
    df["is_toxic"] = df["content"].apply(lambda s: any(re.search(r"\b"+re.escape(w)+r"\b", s) for w in prof))
    return df.groupby("author_name")["is_toxic"].mean().rename("toxicity_rate").reset_index().rename(columns={"author_name":"author"})

def compute_reactions(messages: pd.DataFrame) -> pd.DataFrame:
    df = messages[["author_name","reactions_total"]].copy()
    df["reactions_total"] = pd.to_numeric(df["reactions_total"], errors="coerce").fillna(0)
    df["has_reaction"] = df["reactions_total"].gt(0)
    df["has_5plus"] = df["reactions_total"].ge(5)
    g = df.groupby("author_name")
    return pd.DataFrame({
        "author": g.size().index,
        "reactions_received": g["reactions_total"].sum().values.astype(int),
        "avg_reactions_per_message": (g["reactions_total"].mean().values.astype(float)).round(3),
        "p_messages_with_reaction": (g["has_reaction"].mean().values.astype(float)).round(4),
        "p_messages_5plus": (g["has_5plus"].mean().values.astype(float)).round(4),
    })

def compute_affective_polarization(messages: pd.DataFrame, author_align: pd.DataFrame) -> pd.DataFrame:
    df = messages[["author_name","content","timestamp_iso"]].copy()
    df["content_raw"] = df["content"].fillna("").astype(str)
    text = df["content_raw"].str.lower()

    def has_any(s, terms):
        return any(re.search(r"\b"+re.escape(t)+r"\b", s) for t in terms)

    df["targets_left"] = text.apply(lambda s: has_any(s, LEFT_TARGETS))
    df["targets_right"] = text.apply(lambda s: has_any(s, RIGHT_TARGETS))
    df["is_targeted"] = df["targets_left"] | df["targets_right"]
    df = df[df["is_targeted"]].copy()
    if df.empty:
        out = author_align[["author","alignment_bucket","alignment_score"]].copy()
        out["affective_polarization_gap"] = np.nan
        out["outgroup_neg_rate"] = np.nan
        out["mean_sent_outgroup"] = np.nan
        out["mean_sent_ingroup"] = np.nan
        return out

    df["sent"] = df["content_raw"].apply(simple_compound)
    df["is_neg"] = df["sent"] < -0.08  # small threshold for lexicon score

    df = df.merge(author_align[["author","alignment_bucket","alignment_score"]], left_on="author_name", right_on="author", how="left")
    df["alignment_bucket"] = df["alignment_bucket"].fillna("mixed/unknown")

    df["is_outgroup"] = False
    df["is_ingroup"] = False
    left_auth = df["alignment_bucket"].eq("left-leaning")
    right_auth = df["alignment_bucket"].eq("right-leaning")
    df.loc[left_auth & df["targets_right"], "is_outgroup"] = True
    df.loc[left_auth & df["targets_left"], "is_ingroup"] = True
    df.loc[right_auth & df["targets_left"], "is_outgroup"] = True
    df.loc[right_auth & df["targets_right"], "is_ingroup"] = True

    g = df.groupby("author_name")
    out = g.apply(lambda x: pd.Series({
        "mean_sent_outgroup": float(x.loc[x["is_outgroup"], "sent"].mean()) if x["is_outgroup"].any() else np.nan,
        "mean_sent_ingroup": float(x.loc[x["is_ingroup"], "sent"].mean()) if x["is_ingroup"].any() else np.nan,
        "outgroup_neg_rate": float(x.loc[x["is_outgroup"], "is_neg"].mean()) if x["is_outgroup"].any() else np.nan,
    })).reset_index().rename(columns={"author_name":"author"})

    out = out.merge(author_align[["author","alignment_bucket","alignment_score"]], on="author", how="left")
    out["affective_polarization_gap"] = out["mean_sent_ingroup"] - out["mean_sent_outgroup"]
    return out

def weekly_news_trends(link_df: pd.DataFrame, dom_cal: pd.DataFrame) -> pd.DataFrame:
    if link_df.empty:
        return pd.DataFrame(columns=["week_start","mean_bias_score","mean_factual_score","low_factual_rate","shares"])
    use_cols = ["domain", "bias_score", "factual_score", "factual_label", "is_calibrated"]
    if "calibration_method" in dom_cal.columns:
        use_cols.append("calibration_method")
    tmp = link_df.merge(dom_cal[use_cols], on="domain", how="left")
    tmp = tmp[~tmp["is_platform"]].copy()
    tmp["is_calibrated"] = tmp.get("is_calibrated", False).fillna(False).astype(bool)
    if "calibration_method" not in tmp.columns:
        tmp["calibration_method"] = pd.Series([None] * len(tmp), index=tmp.index, dtype="object")
    tmp["is_quality_calibrated"] = tmp["calibration_method"].isin(["mbfc", "inferred"]) & tmp["is_calibrated"]
    g = tmp.groupby("week_start")
    out = g.apply(lambda x: pd.Series({
        "shares": int(len(x)),
        "mean_bias_score": float(x.loc[x["is_quality_calibrated"]==True, "bias_score"].mean()) if x["is_quality_calibrated"].any() else np.nan,
        "mean_factual_score": float(x.loc[x["is_quality_calibrated"]==True, "factual_score"].mean()) if x["is_quality_calibrated"].any() else np.nan,
        "low_factual_rate": float((x.loc[x["is_quality_calibrated"]==True, "factual_label"]=="low").mean()) if x["is_quality_calibrated"].any() else np.nan,
    })).reset_index()
    out["week_start"] = pd.to_datetime(out["week_start"]).dt.strftime("%Y-%m-%d")
    return out.sort_values("week_start")

def weekly_affective_trends(messages: pd.DataFrame) -> pd.DataFrame:
    df = messages[["timestamp_iso","content"]].copy()
    df["timestamp_iso"] = pd.to_datetime(df["timestamp_iso"], errors="coerce")
    df = df.dropna(subset=["timestamp_iso"])
    df["week"] = df["timestamp_iso"].apply(lambda ts: week_start(ts).strftime("%Y-%m-%d"))
    text = df["content"].fillna("").astype(str).str.lower()

    def has_any(s, terms):
        return any(re.search(r"\b"+re.escape(t)+r"\b", s) for t in terms)

    df["targets_left"] = text.apply(lambda s: has_any(s, LEFT_TARGETS))
    df["targets_right"] = text.apply(lambda s: has_any(s, RIGHT_TARGETS))
    df["is_targeted"] = df["targets_left"] | df["targets_right"]
    df = df[df["is_targeted"]].copy()
    if df.empty:
        return pd.DataFrame(columns=["week","targeted_msgs","neg_rate_left_target","neg_rate_right_target"])

    df["sent"] = df["content"].fillna("").astype(str).apply(simple_compound)
    df["is_neg"] = df["sent"] < -0.08

    g = df.groupby("week")
    out = g.apply(lambda x: pd.Series({
        "targeted_msgs": int(len(x)),
        "neg_rate_left_target": float(x.loc[x["targets_left"], "is_neg"].mean()) if x["targets_left"].any() else np.nan,
        "neg_rate_right_target": float(x.loc[x["targets_right"], "is_neg"].mean()) if x["targets_right"].any() else np.nan,
    })).reset_index()
    return out.sort_values("week")

def build_dashboard(output_dir: Path, template_path: Path, out_html: Path, messages_path: Path | None = None) -> None:
    authors = pd.read_csv(output_dir / "author_profiles_scored.csv")
    domains = pd.read_csv(output_dir / "domain_calibration.csv")
    weekly_news = pd.read_csv(output_dir / "weekly_news_source_trends.csv")
    weekly_aff = pd.read_csv(output_dir / "weekly_affective_polarization.csv")

    authors = authors.copy()

    def _author_slug(name: str) -> str:
        s = str(name or "").strip().lower()
        s = re.sub(r"\s+", "-", s)
        s = re.sub(r"[^a-z0-9\-]", "", s)
        s = re.sub(r"-+", "-", s).strip("-")
        return s or "author"

    slugs: dict[str, int] = {}
    slug_list: list[str] = []
    for a in authors.get("author", pd.Series(dtype=str)).astype(str).tolist():
        base = _author_slug(a)
        n = slugs.get(base, 0)
        slugs[base] = n + 1
        slug_list.append(base if n == 0 else f"{base}-{n+1}")
    authors["author_page"] = [f"authors/{s}.html" for s in slug_list]

    if template_path.is_dir():
        try:
            head = (template_path / "head.html").read_text(encoding="utf-8")
            styles = (template_path / "styles.css").read_text(encoding="utf-8")
            authors_dir = out_html.parent / "authors"
            authors_dir.mkdir(parents=True, exist_ok=True)

            def _fmt(v) -> str:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    return "—"
                if isinstance(v, (int, np.integer)):
                    return f"{int(v):,}"
                if isinstance(v, (float, np.floating)):
                    return f"{float(v):.3g}"
                return str(v)

            for _, r in authors.replace({np.nan: None}).iterrows():
                name = str(r.get("author") or "")
                esc_name = html_lib.escape(name)
                page_rel = str(r.get("author_page") or "")
                page_path = authors_dir / Path(page_rel).name

                raw_payload = {}
                for k, v in dict(r).items():
                    if isinstance(v, (np.generic,)):
                        v = v.item()
                    raw_payload[str(k)] = v
                raw_json = html_lib.escape(json.dumps(raw_payload, ensure_ascii=False, indent=2, default=str))

                kv = [
                    ("author", name),
                    ("messages", r.get("messages")),
                    ("reactions_received", r.get("reactions_received")),
                    ("factual_correctness_score", r.get("factual_correctness_score")),
                    ("factual_confidence", r.get("factual_confidence")),
                    ("alignment_bucket", r.get("alignment_bucket")),
                    ("alignment_score", r.get("alignment_score")),
                    ("outgroup_neg_rate", r.get("outgroup_neg_rate")),
                    ("top_domains", r.get("top_domains")),
                    ("top_terms", r.get("top_terms")),
                ]
                kv_html = "".join(
                    f"<div class=\"k\">{html_lib.escape(str(k))}</div><div class=\"v\">{html_lib.escape(_fmt(v))}</div>"
                    for k, v in kv
                )

                author_html = (
                    "<!DOCTYPE html><html lang=\"en\"><head>\n"
                    f"{head}\n"
                    "<style>\n"
                    f"{styles}\n"
                    "</style>\n"
                    "</head><body>\n"
                    "<div class=\"page\">\n"
                    "<div class=\"header\">\n"
                    "  <div>\n"
                    f"    <h1>{esc_name}</h1>\n"
                    "    <div class=\"sub\"><a href=\"../dashboard_grid.html\">← Back to dashboard</a></div>\n"
                    "  </div>\n"
                    "</div>\n"
                    "<section class=\"panel\">\n"
                    "  <div class=\"panelBody\">\n"
                    "    <div class=\"kv\">\n"
                    f"{kv_html}\n"
                    "    </div>\n"
                    "  </div>\n"
                    "</section>\n"
                    "<section class=\"panel\">\n"
                    "  <div class=\"panelBody\">\n"
                    "    <div class=\"k strong\">Raw profile</div>\n"
                    "    <div class=\"divider\"></div>\n"
                    f"    <pre class=\"codeBlock\"><code>{raw_json}</code></pre>\n"
                    "  </div>\n"
                    "</section>\n"
                    "</div>\n"
                    "</body></html>"
                )
                page_path.write_text(minify_html(author_html), encoding="utf-8")
        except Exception:
            pass

    date_start = "—"; date_end = "—"
    if messages_path and messages_path.exists():
        m = pd.read_csv(messages_path, usecols=["timestamp_iso"])
        ts = pd.to_datetime(m["timestamp_iso"], errors="coerce").dropna()
        if not ts.empty:
            date_start = ts.min().strftime("%Y-%m-%d"); date_end = ts.max().strftime("%Y-%m-%d")

    domains["shares"] = pd.to_numeric(domains.get("shares", 0), errors="coerce").fillna(0).astype(int)

    summary = {
        "authors": int(authors["author"].nunique()),
        "messages": int(pd.to_numeric(authors.get("messages", 0), errors="coerce").fillna(0).sum()),
        "date_start": date_start,
        "date_end": date_end,
        "unique_domains": int(domains["domain"].nunique()),
        "calibrated_domains": int(domains["calibration_method"].isin(["mbfc", "inferred"]).sum()) if "calibration_method" in domains.columns else int(domains["is_calibrated"].fillna(False).astype(bool).sum()),
    }

    domains_top = domains.sort_values("shares", ascending=False).head(400)

    data = {
        "summary": summary,
        "authors": authors.replace({np.nan: None}).to_dict(orient="records"),
        "domains": domains_top.replace({np.nan: None}).to_dict(orient="records"),
        "weekly_news": weekly_news.replace({np.nan: None}).to_dict(orient="records"),
        "weekly_aff": weekly_aff.replace({np.nan: None}).to_dict(orient="records"),
    }

    html = load_dashboard_template(template_path).replace("__DATA__", __import__("json").dumps(data))
    out_html.write_text(minify_html(html), encoding="utf-8")

def run(messages: pd.DataFrame, embeds: pd.DataFrame, mbfc_path: Path, output_dir: Path, seed_labels_path: Path | None = None, fetch_web: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from .topics import top_terms_per_author, link_topics
    except Exception:
        top_terms_per_author = None
        link_topics = None

    platform_domains = set(DEFAULT_PLATFORM_DOMAINS)
    link_df = build_link_table(messages, embeds, platform_domains)
    mbfc = load_mbfc(mbfc_path)
    dom_cal = domain_calibration(link_df, mbfc)

    cache_dir = output_dir / "web_cache"
    domain_texts = build_domain_web_texts(link_df, cache_dir=cache_dir, fetch_web=fetch_web)
    dom_cal = infer_domain_calibration_from_web(dom_cal, domain_texts)

    auth_src = author_source_calibration(link_df, dom_cal)
    sal = compute_salience(messages)
    pol_msgs = politicalish_messages(messages)
    pol_corpus = politicalish_corpus_by_author(pol_msgs)
    tox = compute_toxicity_proxy(messages)
    react = compute_reactions(messages)
    net = graph_metrics(messages)
    tt = top_terms_per_author(messages) if top_terms_per_author else pd.DataFrame(columns=["author", "top_terms"])

    if not link_df.empty:
        topdom = link_df.groupby("author")["domain"].apply(lambda s: ", ".join([d for d,_ in Counter(s).most_common(5)])).rename("top_domains").reset_index()
        msg_text = messages[["message_id","content"]].copy()
        msg_text["content"] = msg_text["content"].fillna("").astype(str)
        emb_text = embeds[["message_id","title","description"]].copy()
        for c in ["title","description"]:
            if c in emb_text.columns:
                emb_text[c] = emb_text[c].fillna("").astype(str)
        lt = link_df[["message_id","author"]].drop_duplicates().merge(msg_text, on="message_id", how="left").merge(emb_text, on="message_id", how="left")
        lt["text"] = lt["content"].fillna("") + "\n" + lt.get("title","").fillna("") + "\n" + lt.get("description","").fillna("")
        lt = lt[["message_id","author","text"]]
        if link_topics:
            lt, topics = link_topics(lt, n_topics=8, top_terms=10)
            tcnt = lt.groupby(["author","topic_id"]).size().reset_index(name="n").sort_values(["author","n"], ascending=[True,False])
            top_topic = tcnt.groupby("author").head(1)[["author","topic_id"]].rename(columns={"topic_id":"top_link_topic"})
            top_topics = tcnt.groupby("author").head(3).groupby("author").apply(lambda x: ", ".join([str(int(t)) for t in x["topic_id"].tolist()])).rename("top_link_topics").reset_index()
            topic_terms_map = dict(zip(topics["topic_id"], topics["top_terms"]))
            top_topic_terms = top_topic.copy()
            top_topic_terms["top_link_topic_terms"] = top_topic_terms["top_link_topic"].map(topic_terms_map)
            link_topic_block = top_topic.merge(top_topics, on="author", how="left").merge(top_topic_terms[["author","top_link_topic_terms"]], on="author", how="left")
        else:
            link_topic_block = pd.DataFrame(columns=["author", "top_link_topic", "top_link_topics", "top_link_topic_terms"])
    else:
        topdom = pd.DataFrame(columns=["author","top_domains"])
        link_topic_block = pd.DataFrame(columns=["author","top_link_topic","top_link_topics","top_link_topic_terms"])

    seeds_map = pd.DataFrame(columns=["author_key", "seed_ideology"])
    if seed_labels_path is not None and seed_labels_path.exists():
        try:
            seeds = pd.read_csv(seed_labels_path)
            if "author" in seeds.columns and "alignment_score" in seeds.columns:
                seeds = seeds[["author", "alignment_score"]].copy()
                seeds["author"] = seeds["author"].astype(str).str.strip()
                seeds["author_key"] = seeds["author"].str.lower()
                seeds["seed_ideology"] = pd.to_numeric(seeds["alignment_score"], errors="coerce")
                seeds = seeds[["author_key", "seed_ideology"]].dropna(subset=["seed_ideology"]).copy()
                seeds = seeds.groupby("author_key", as_index=False)["seed_ideology"].mean()
                seeds_map = seeds
        except Exception:
            pass

    align = sal[["author"]].copy()
    align["author"] = align["author"].astype(str).str.strip()
    align["author_key"] = align["author"].str.lower()
    align = align.merge(auth_src[["author", "mean_bias_score"]], on="author", how="left")
    align["alignment_score_model"] = align["mean_bias_score"]
    align["seed_ideology"] = np.nan
    if not seeds_map.empty:
        align = align.merge(seeds_map, on="author_key", how="left", suffixes=("", "_seed"))
        if "seed_ideology_seed" in align.columns:
            align["seed_ideology"] = align["seed_ideology_seed"].combine_first(align["seed_ideology"])
            align = align.drop(columns=["seed_ideology_seed"])

    align_text = infer_alignment_from_text(pol_msgs, seeds_map)
    if not align_text.empty:
        align = align.merge(align_text, on="author_key", how="left")
    else:
        align["alignment_score_text"] = np.nan
        align["alignment_text_messages"] = 0

    if not pol_corpus.empty:
        align = align.merge(pol_corpus[["author_key", "political_messages", "political_words"]], on="author_key", how="left")
    else:
        align["political_messages"] = 0
        align["political_words"] = 0

    align["political_messages"] = pd.to_numeric(align.get("political_messages", 0), errors="coerce").fillna(0).astype(int)
    align["political_words"] = pd.to_numeric(align.get("political_words", 0), errors="coerce").fillna(0).astype(int)

    align["alignment_text_weight"] = _text_weight_from_words(align["political_words"], base=0.75, span=0.20, norm_words=1500.0)
    links = pd.to_numeric(align.get("alignment_score_model"), errors="coerce")
    text = pd.to_numeric(align.get("alignment_score_text"), errors="coerce")
    w = pd.to_numeric(align.get("alignment_text_weight"), errors="coerce").fillna(0.0).clip(0, 1)
    blended = (w * text) + ((1.0 - w) * links)
    align["alignment_score"] = links
    has_text = text.notna()
    align.loc[has_text, "alignment_score"] = blended.loc[has_text]
    align["alignment_score"] = align["alignment_score"].combine_first(text)
    align["alignment_score"] = pd.to_numeric(align["alignment_score"], errors="coerce").clip(-1, 1)
    align["alignment_bucket"] = "mixed/unknown"
    align.loc[align["alignment_score"] <= -0.15, "alignment_bucket"] = "left-leaning"
    align.loc[align["alignment_score"] >= 0.15, "alignment_bucket"] = "right-leaning"

    aff = compute_affective_polarization(messages, align)

    out = sal.merge(net, on="author", how="left")              .merge(tox, on="author", how="left")              .merge(react, on="author", how="left")              .merge(auth_src, on="author", how="left")              .merge(tt, on="author", how="left")              .merge(topdom, on="author", how="left")              .merge(link_topic_block, on="author", how="left")

    out = out.merge(align[["author", "author_key", "alignment_bucket", "alignment_score", "alignment_score_text", "alignment_text_messages", "alignment_text_weight", "seed_ideology", "alignment_score_model", "political_messages", "political_words"]], on="author", how="left")
    out = out.merge(aff[["author", "affective_polarization_gap", "outgroup_neg_rate", "mean_sent_outgroup", "mean_sent_ingroup"]], on="author", how="left")

    out["link_rate"] = (out["link_shares"] / out["messages"]).replace([np.inf,-np.inf], np.nan)

    dom_cal.to_csv(output_dir / "domain_calibration.csv", index=False)
    auth_src.to_csv(output_dir / "author_source_calibration.csv", index=False)

    weekly_news = weekly_news_trends(link_df, dom_cal)
    weekly_news.to_csv(output_dir / "weekly_news_source_trends.csv", index=False)
    weekly_aff = weekly_affective_trends(messages)
    weekly_aff.to_csv(output_dir / "weekly_affective_polarization.csv", index=False)

    out.to_csv(output_dir / "author_profiles_nextlevel_bias_polarization.csv", index=False)
    scored = compute_factual_correctness_proxy(out)

    scored["factual_correctness_score_links"] = scored.get("factual_correctness_score")
    scored["factual_confidence_links"] = scored.get("factual_confidence")
    scored["factual_confidence_label_links"] = scored.get("factual_confidence_label")

    if "author_key" not in scored.columns:
        scored["author_key"] = scored["author"].astype(str).str.lower()
    scored["political_words"] = pd.to_numeric(scored.get("political_words", 0), errors="coerce").fillna(0).astype(int)
    scored["political_messages"] = pd.to_numeric(scored.get("political_messages", 0), errors="coerce").fillna(0).astype(int)

    targets = scored[["author_key", "factual_correctness_score_links", "calibrated_links_est"]].copy()
    targets = targets.rename(columns={"factual_correctness_score_links": "factual_correctness_score_links"})
    fact_text = infer_factual_score_from_text(pol_corpus, targets)
    if not fact_text.empty:
        scored = scored.merge(fact_text, on="author_key", how="left")
    else:
        scored["factual_correctness_score_text"] = np.nan

    scored["factual_text_weight"] = _text_weight_from_words(scored["political_words"], base=0.75, span=0.20, norm_words=1500.0)
    s_links = pd.to_numeric(scored.get("factual_correctness_score_links"), errors="coerce")
    s_text = pd.to_numeric(scored.get("factual_correctness_score_text"), errors="coerce")
    w = pd.to_numeric(scored.get("factual_text_weight"), errors="coerce").fillna(0.0).clip(0, 1)
    w_eff = w.where(s_text.notna(), 0.0)
    blended = (w_eff * s_text) + ((1.0 - w_eff) * s_links)
    scored["factual_correctness_score"] = s_links
    has_text = s_text.notna()
    scored.loc[has_text, "factual_correctness_score"] = blended.loc[has_text]
    scored["factual_correctness_score"] = scored["factual_correctness_score"].combine_first(s_text)
    scored["factual_correctness_score"] = pd.to_numeric(scored["factual_correctness_score"], errors="coerce").clip(0, 100)

    scored["factual_text_confidence"] = ((np.log1p(scored["political_words"].astype(float)) / np.log1p(5000.0)).clip(0, 1) * 100.0).round(0).astype(int)
    conf_links = pd.to_numeric(scored.get("factual_confidence_links", 0), errors="coerce").fillna(0.0).clip(0, 100)
    conf_text = pd.to_numeric(scored.get("factual_text_confidence", 0), errors="coerce").fillna(0.0).clip(0, 100)
    scored["factual_confidence"] = (((1.0 - w_eff) * conf_links) + (w_eff * conf_text)).round(0).astype(int)

    def _conf_label(v: float | int) -> str:
        try:
            x = float(v)
        except Exception:
            return "None"
        if x <= 0:
            return "None"
        if x < 61:
            return "Low"
        if x < 87:
            return "Medium"
        return "High"

    scored["factual_confidence_label"] = scored["factual_confidence"].map(_conf_label)

    scored.to_csv(output_dir / "author_profiles_scored.csv", index=False)
