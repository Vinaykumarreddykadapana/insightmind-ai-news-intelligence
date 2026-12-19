"""Schema validation, deterministic deduplication and NLP preprocessing."""
from __future__ import annotations
import hashlib
import html
import re
from urllib.parse import urlsplit
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

REQUIRED = {"title", "pubdate", "guid", "link", "description"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) | {"bbc", "news", "said", "says"}

def normalize(text: str) -> str:
    text = html.unescape(str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"(?:https?://|www\.)\S+|\S+@\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def tokenize(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z][a-z0-9]+", text.lower())
            if len(word) > 2 and word not in STOP_WORDS]

def document_id(guid: str, link: str, text: str) -> str:
    key = guid.strip() or link.strip() or text.casefold()
    return hashlib.sha256(key.encode("utf-8")).hexdigest()

def preprocess(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    df = raw.copy().reset_index(drop=True)
    df.columns = df.columns.str.strip().str.lower()
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"BBC RSS columns missing: {sorted(missing)}; got {list(df.columns)}")
    df = df[list(sorted(REQUIRED))].fillna("").astype(str)
    df = df.rename(columns={"pubdate": "publication_date_raw"})
    for c in ["title", "description", "guid", "link"]:
        df[c] = df[c].str.strip()
    df["semantic_text"] = (df.title + ". " + df.description).map(normalize)
    df["cleaned_text"] = df.semantic_text.map(lambda x: " ".join(tokenize(x)))
    df["word_count"] = df.semantic_text.str.split().str.len()
    df["cleaned_word_count"] = df.cleaned_text.str.split().str.len()
    df["published_at"] = pd.to_datetime(df.publication_date_raw, format="mixed", errors="coerce", utc=True)
    df["publication_month"] = df.published_at.dt.strftime("%Y-%m")
    df["document_id"] = [document_id(g,l,t) for g,l,t in zip(df.guid,df.link,df.semantic_text)]
    invalid = (df.title == "") | (df.cleaned_word_count < 2)
    usable = df.loc[~invalid].sort_values(["published_at", "document_id", "semantic_text"], na_position="last").copy()
    # Preserve the selected survivor and report duplicate reasons. First wins deterministically.
    seen_id, seen_text, duplicate_rows, kept = {}, {}, [], []
    for i, row in usable.iterrows():
        key = row.semantic_text.casefold()
        match = seen_id.get(row.document_id) or seen_text.get(key)
        if match is not None:
            duplicate_rows.append({"document_id":row.document_id, "matched_document_id":match,
                                   "title": row.title, "reason":"identifier" if row.document_id in seen_id else "exact_text"})
        else:
            seen_id[row.document_id] = row.document_id
            seen_text[key] = row.document_id
            kept.append(i)
    clean = usable.loc[kept].sort_values("document_id").reset_index(drop=True)
    clean["source"] = "BBC News RSS"
    duplicates = pd.DataFrame(duplicate_rows, columns=["document_id","matched_document_id","title","reason"])
    quality = {"input_rows":int(len(raw)), "invalid_text_rows":int(invalid.sum()), "exact_duplicates":len(duplicates),
               "cleaned_rows":len(clean), "invalid_dates":int(clean.published_at.isna().sum())}
    return clean, duplicates, quality

def experiment_sample(clean: pd.DataFrame, max_documents: int, seed: int) -> pd.DataFrame:
    if max_documents < 20:
        raise ValueError("max_documents must be >=20")
    if len(clean) < 20:
        raise ValueError("At least 20 distinct eligible documents are required.")
    df = clean.sample(n=min(max_documents, len(clean)), random_state=seed).sort_values("document_id").reset_index(drop=True)
    df["row_id"] = range(len(df))
    return df
