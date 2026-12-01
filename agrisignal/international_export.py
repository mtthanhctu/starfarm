"""English-only research workbook for STAR-FARM stakeholders."""
from __future__ import annotations

import io
import json

import pandas as pd


STAGES = {-1: "Negated / discontinued", 0: "Mention only", 1: "Planned / recommended",
          2: "Pilot", 3: "Implemented", 4: "Scaled"}
EMERGENCE = {"cao": "High", "trung bình": "Medium", "thấp": "Low",
             "chưa xác định": "Undetermined (no variation to rank)"}
SOURCES = {"lex": "Lexicon", "open": "Open pattern", "sem": "Semantic candidate"}
MODALITY = {"thực hữu": "Observed", "kế hoạch": "Plan", "khuyến nghị": "Recommendation",
            "giả định": "Hypothetical", "phủ định": "Negated",
            "đối tượng là kế hoạch/sự kiện": "Policy/event object", "-": "None"}
CLASSES = {
    "đổi mới đã ổn định (established)": "Established innovation",
    "không áp dụng / thất bại": "Not adopted / discontinued",
    "rào cản đáng chú ý (từ chối dù đang nổi)": "Notable barrier",
    "thảo luận / nhiễu": "Discussion / unverified",
    "kế hoạch thường lệ": "Routine plan",
    "thử nghiệm lẻ tẻ": "Isolated pilot",
    "ĐỔI MỚI MỚI ĐƯỢC ÁP DỤNG (emerging adopted)": "Emerging adopted innovation",
    "ĐỔI MỚI ĐANG NỔI (emerging innovation)": "Emerging innovation",
    "ĐANG LAN TOẢ NHANH (rapidly diffusing)": "Rapidly diffusing",
    "thực hành phổ biến (mainstream)": "Mainstream practice",
    "tín hiệu yếu (weak signal)": "Weak signal",
    "tín hiệu yếu — ý định đang tăng": "Weak signal: rising intention",
    # Starfarm 1.9.1: emergence cannot be ranked (no dates / no variation)
    "phủ định/từ bỏ — chưa xác định độ nổi": "Negated; emergence undetermined",
    "chỉ nhắc tới — chưa xác định độ nổi": "Mention only; emergence undetermined",
    "kế hoạch/khuyến nghị — chưa xác định độ nổi": "Planned / recommended; emergence undetermined",
    "thí điểm — chưa xác định độ nổi": "Pilot; emergence undetermined",
    "đã triển khai — chưa xác định độ nổi": "Implemented; emergence undetermined",
    "đã nhân rộng — chưa xác định độ nổi": "Scaled; emergence undetermined",
}
COLUMNS = {
    "hang": "rank", "doc": "doc_id", "sent_i": "sentence_id",
    "adoption": "adoption_level", "adoption_name": "adoption_stage",
    "practice_src": "practice_source", "signal_class": "signal_class",
    "evidence": "evidence_tier", "evidence_span": "evidence_span",
    "implemented_cue": "adoption_cue", "emergence_pct": "emergence_percentile",
    "emergence_class": "emergence_class", "pct_novelty": "novelty_percentile",
    "pct_growth": "growth_percentile", "pct_corrob": "corroboration_percentile",
    "pct_recency": "recency_percentile", "who_where": "has_actor_or_place",
    "has_problem": "has_problem", "n_ban_sao": "duplicate_copies",
    "actor_span": "actor_span", "place_span": "place_span",
    "problem_span": "problem_span", "result_span": "result_span",
    "so_cau_chuyen": "independent_stories", "so_nguon": "sources",
    "gan_day": "recent_stories", "truoc_do": "historical_stories",
    "lan_dau_thay": "first_seen", "canh_bao": "caution",
    "so_lan_dang": "document_mentions",
}


def english_table(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    d = df.drop(columns=["period", "_uid", "ket_luan", "template_explanation",
                         "decision_explanation", "rank_method", "score_band"], errors="ignore").copy()
    if "adoption" in d:
        d["adoption_name"] = d["adoption"].map(STAGES)
    if "emergence_class" in d:
        d["emergence_class"] = d["emergence_class"].map(EMERGENCE).fillna(d["emergence_class"])
    if "practice_src" in d:
        d["practice_src"] = d["practice_src"].map(SOURCES).fillna(d["practice_src"])
    if "modality" in d:
        d["modality"] = d["modality"].map(MODALITY).fillna(d["modality"])
    if "signal_class" in d:
        d["signal_class"] = d["signal_class"].map(CLASSES).fillna(d["signal_class"])
    if "stratum" in d:
        d["stratum"] = d["stratum"].map(CLASSES).fillna(d["stratum"])
    d = d.rename(columns=COLUMNS)
    for col in ("evidence_span", "caution"):
        if col in d:
            d[col] = d[col].fillna("").astype(str).str.replace(" + đối chứng", " + control",
                regex=False).str.replace(" + mốc so sánh", " + comparison baseline", regex=False).str.replace(
                "chỉ định tính", "qualitative only", regex=False).str.replace(
                "chỉ 1 câu chuyện — độ nổi chưa đáng tin", "One story only; emergence is unreliable", regex=False)
    # Prevent untrusted corpus text from becoming a formula when the workbook is opened.
    for col in d.select_dtypes(include=["object", "string"]).columns:
        d[col] = d[col].map(lambda v: "'" + v if isinstance(v, str) and
                             v.lstrip().startswith(("=", "+", "-", "@")) else v)
    return d


def workbook(result, settings_summary: dict) -> bytes:
    verify, discover, emergence, sample, info = result
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        for name, table in (("VERIFY", verify), ("DISCOVER", discover),
                            ("Practice Emergence", emergence),
                            ("All Candidates", info.get("_feats", pd.DataFrame())),
                            ("Annotation Sample", sample)):
            english_table(table).to_excel(writer, sheet_name=name, index=False)
        feats = info.get("_feats", pd.DataFrame())
        if feats is not None and not feats.empty:
            matrix = pd.crosstab(feats["adoption"].map(STAGES),
                                 feats["emergence_class"].map(EMERGENCE))
            matrix.to_excel(writer, sheet_name="Adoption x Emergence")
        else:
            pd.DataFrame().to_excel(writer, sheet_name="Adoption x Emergence")
        metadata = {"documents": info.get("so_dong", 0),
                    "independent_stories": info.get("so_cau_chuyen_doc_lap", 0),
                    "candidates": info.get("so_ung_vien", 0),
                    "embedding_backend": info.get("embedder", ""),
                    "evaluation_note": "A score is descriptive, not a calibrated probability.",
                    **settings_summary}
        pd.DataFrame([{"key": k, "value": json.dumps(v, ensure_ascii=False, default=str)}
                      for k, v in metadata.items()]).to_excel(writer, sheet_name="Run Metadata", index=False)
    return buf.getvalue()
