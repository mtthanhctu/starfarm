# -*- coding: utf-8 -*-
"""
=======================================================================
AGRI INNOVATION SIGNAL MINER  (ASM v2.1)
=======================================================================
v2.1 — sửa lỗi so với v2:
  • Thì/thể chỉ quét PHÍA TRƯỚC cụm triển khai; mệnh đề mục đích phía sau
    ("đã áp dụng IPM nhằm...") không còn hạ câu xuống 'kế hoạch'.
  • Phủ định phải đứng sát cụm (≤ 2 từ); tên practice được che khi quét
    ("máy bay không người lái"), bỏ qua "không chỉ / không những".
  • Quét MỌI câu, giữ câu tốt nhất cho mỗi practice (bản cũ dừng ở câu
    đầu tiên có practice); một văn bản có thể cho nhiều practice.
  • Con số chỉ là bằng chứng khi đứng gần từ chỉ kết quả ("12 hộ", "300 ha"
    là quy mô, không phải kết quả); "từ A xuống B" = có mốc so sánh.
  • Đọc số kiểu Việt ("1.200" = 1200); sửa tràn int64 trong MinHash;
    sửa crash khi mọi ứng viên đều bị phủ định.
Hợp nhất:
    innovation_finder v2  → XƯƠNG SỐNG XÁC MINH (rule-based, ít tham số)
    AgriInnovation Studio v5 → TẦNG KHÁM PHÁ & ĐỘ NỔI (semantic + novelty + burst)

    python agri_signal_miner.py --selftest
    python agri_signal_miner.py --input data.xlsx
    python agri_signal_miner.py --input data.xlsx --sensitivity
    python agri_signal_miner.py --input data.xlsx --labels asm_to_label.xlsx

-----------------------------------------------------------------------
TRẢ LỜI CÂU HỎI "LÀM SAO TÌM ĐƯỢC THAM SỐ PHÙ HỢP?"
-----------------------------------------------------------------------
Câu trả lời KHÔNG phải "dò cho khéo". Có bốn cách xử lý một tham số, xếp
theo thứ tự ưu tiên. Chỉ khi cách trên bất khả thi mới xuống cách dưới:

  (1) XOÁ NÓ BẰNG LUẬT.
      "Practice phải đi kèm cụm triển khai" là ĐỊNH NGHĨA (Oslo Manual),
      nên nó là câu lệnh if — không phải w_adoption = 0.16.
      → xoá w_practice, w_adoption, penalty_factor, penalty_*_below.

  (2) XOÁ NÓ BẰNG THỨ HẠNG (rank), thay vì bằng thang điểm.
      Không ai biết novelty 0.62 nghĩa là gì. Nhưng "novelty của practice
      này cao hơn 87% practice khác trong CHÍNH corpus của bạn" thì có
      nghĩa, và không phụ thuộc embedder, ngôn ngữ hay độ dài văn bản.
      → xoá coverage_min_st/tfidf, sem_min_sim_st/tfidf, abs_strong/
        emerging/weak. Mọi ngưỡng tuyệt đối thành PHÂN VỊ CỦA CORPUS.

  (3) XOÁ NÓ BẰNG CÁCH KHÔNG CỘNG.
      Gộp adoption + evidence + novelty vào một final_score buộc bạn phải
      đặt trọng số. Không gộp thì không cần trọng số. ASM xuất BA TRỤC độc
      lập (Adoption ladder · Evidence tier · Emergence percentile) và HAI
      bảng xếp hạng (VERIFY / DISCOVER) thay vì một con số.
      → xoá w_problem, w_impact, w_evidence, w_actor, w_diffusion, w_geo,
        w_novelty, coherence_amplitude, coverage_amplitude.

  (4) CÒN LẠI THÌ ĐO, ĐỪNG ĐOÁN. Hai công cụ, chạy được ngay:
        --sensitivity : rút 200 bộ trọng số NGẪU NHIÊN, xem top-50 đổi bao
                        nhiêu. Jaccard@50 ≥ 0.8 ⇒ kết luận của bạn KHÔNG
                        phụ thuộc trọng số, và bạn có SỐ để viết vào bài
                        báo khi reviewer hỏi "why 0.18?".
                        Jaccard thấp ⇒ tham số đó THẬT SỰ quan trọng ⇒ dồn
                        nhãn vào đúng chỗ đó thay vì gán nhãn tràn lan.
        --labels      : học trọng số bằng Logistic Regression, in AUC
                        cross-validation, VÀ so với baseline không-trọng-số.
                        Nếu học không thắng baseline → giữ baseline.

  Kết quả: v5 có 31 tham số, ASM có 7 — mỗi cái là một câu hỏi bạn trả lời
  được, không cái nào là một thang điểm cần dò.

-----------------------------------------------------------------------
KIẾN TRÚC
-----------------------------------------------------------------------
    1. Candidate discovery   lexicon + open pattern + SEMANTIC (v5)
    2. Story deduplication   MinHash băm ỔN ĐỊNH (sửa lỗi hash() của v2)
    3. Adoption grounding    THANG BẬC, không phải cổng nhị phân:
                             -1 phủ định · 0 chỉ nhắc · 1 kế hoạch
                              2 thí điểm · 3 đã triển khai · 4 nhân rộng
    4. Evidence profile      tier 0–3 + magnitude  (KHÔNG dùng để loại)
    5. Emergence analysis    novelty ⊕ growth ⊕ corroboration ⊕ recency
                             — tất cả tính trên CÂU CHUYỆN ĐỘC LẬP
    6. Signal classification ma trận Adoption × Emergence
    7. Human validation      lấy mẫu phân tầng theo Ô, Wilson CI
    8. Learned ranking       chỉ khi có nhãn, và phải thắng baseline

CÀI ĐẶT:  pip install pandas numpy scikit-learn openpyxl
          (tuỳ chọn) pip install sentence-transformers   → semantic mạnh hơn
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

__version__ = "3.5-star-farm"
__all__ = ["EMBEDDING_MODELS", "DEFAULT_ST_MODEL", "Settings", "mine", "validate", "sensitivity", "export", "LEXICON",
           "add_template_scores", "SIGNAL_LEVELS", "SIGNAL_LEVEL_RULE", "signal_level",
           "template_explanation", "Embedder",
           "precision_table", "pick_col", "TEXT_COLS", "DATE_COLS", "SRC_COLS"]


# =====================================================================
# 1. THAM SỐ — 7 CÁI, MỖI CÁI LÀ MỘT CÂU HỎI BẠN TRẢ LỜI ĐƯỢC
# =====================================================================

@dataclass
class Settings:
    top_n: int = 200
    #   "Tôi đọc nổi bao nhiêu tín hiệu?"           — ngân sách đọc, không phải ngưỡng

    label_sample: int = 80
    #   "Tôi gán nhãn nổi bao nhiêu dòng?"          — ngân sách kiểm định

    recent_months: int = 6
    #   "'Gần đây' với lĩnh vực của tôi là mấy tháng?"
    #   ĐÂY LÀ LỰA CHỌN NGHIÊN CỨU, không phải tham số dò. Nông nghiệp theo
    #   mùa vụ → 6 tháng ≈ 1 vụ. Hãy khai báo nó trong methodology, và chạy
    #   --sensitivity để cho thấy kết luận không đổi khi dùng 4 hay 9 tháng.

    semantic_budget: float = 0.02
    #   "Trong các cụm từ LẠ, tôi cho bao nhiêu % lọt vào để kiểm tra?"
    #   Thay cho câu hỏi KHÔNG trả lời được của v5: "sem_min_sim nên là 0.35
    #   hay 0.16?". Ngưỡng similarity phụ thuộc embedder; NGÂN SÁCH thì không.

    min_adoption: int = 2
    #   "Bậc triển khai thấp nhất được coi là đổi mới?"
    #   2 = tính cả thí điểm (khuyến nghị) · 3 = chỉ 'đã triển khai' trở lên
    #   Bậc thấp hơn KHÔNG bị xoá, chỉ nằm ở bảng khác.

    allow_next_sentence: bool = True
    #   "Chấp nhận cụm triển khai ở câu kế tiếp (khi có đại từ hồi chỉ)?"

    open_vocab: bool = False
    #   Starfarm 1.9.3: English open-vocabulary practices. When a sentence names no lexicon
    #   practice, the noun phrase governed by an adoption verb becomes the candidate
    #   ("the cooperative invested in DRYERS"; "NEW LOTUS VARIETIES have been put into
    #   production"). Off by default so the 3.5 benchmark (R1) is reproduced exactly.

    seed: int = 42
    #   tái lập

    lexicon_path: str = ""     # từ điển riêng (JSON), rỗng = mặc định
    use_st: bool = True        # thử sentence-transformers, không có thì TF-IDF
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    #   v3.2: Hugging Face model id HOẶC đường dẫn thư mục local (chạy offline).
    #   Xem EMBEDDING_MODELS bên dưới. Mọi ngưỡng là phân vị nên đổi model
    #   không cần chỉnh tham số nào khác.


# =====================================================================
# 2. HẰNG SỐ CỐ ĐỊNH — CÓ LÝ DO NGÔN NGỮ HỌC, KHÔNG PHẢI THANG ĐIỂM
# ---------------------------------------------------------------------
# Không nằm trong Settings vì chỉnh chúng không giúp gì cho bạn: chúng mô
# tả cấu trúc tiếng Việt, không mô tả sở thích của bạn.
# =====================================================================

CUE_AFTER = 70      # "áp dụng ‹practice›" — practice sau cụm, trong 1 mệnh đề
CUE_BEFORE = 45     # "‹practice› được áp dụng" — practice trước, sát hơn
CLAUSE = 80         # cửa sổ quét thì/thể quanh cụm triển khai ≈ 1 mệnh đề
NEAR_RESULT = 120   # con số là "kết quả" nếu cách từ chỉ kết quả < 1,5 mệnh đề
DUP_BANDS, DUP_ROWS = 8, 4      # MinHash 32 hàm băm ≈ bắt trùng từ ~0.6
KNN = 15            # láng giềng cho novelty (novelty là THỨ HẠNG nên k ít ảnh hưởng;
                    # --sensitivity chứng minh điều đó)
MIN_STORIES_EMERGE = 1          # practice 1 câu chuyện vẫn được tính, nhưng bị GẮN CỜ
SEM_MAX_CAND = 20000            # trần số cụm ứng viên đưa vào semantic discovery


# =====================================================================
# 3. TỪ ĐIỂN (hợp nhất v2 + v5) — sửa bằng JSON, không đụng code
# =====================================================================

LEXICON: Dict[str, List[str]] = {
    "practice": [
        "tưới ngập khô xen kẽ", "ngập khô xen kẽ", "AWD", "1 phải 5 giảm",
        "3 giảm 3 tăng", "sạ cụm", "cấy máy", "SRI", "canh tác lúa cải tiến",
        "quản lý dịch hại tổng hợp", "IPM", "biofloc", "tôm lúa", "tôm-lúa",
        "lúa tôm", "aquaponics", "thủy canh", "khí canh", "tưới nhỏ giọt",
        "tưới phun mưa", "tưới tiết kiệm", "cảm biến độ mặn", "cảm biến mặn",
        "truy xuất nguồn gốc", "blockchain", "nhật ký điện tử", "mã QR",
        "máy bay không người lái", "drone phun thuốc", "nhà màng", "nhà lưới",
        "chế phẩm sinh học", "phân bón sinh học", "đệm lót sinh học",
        "compost", "biochar", "than sinh học", "giống chịu mặn",
        "giống chịu hạn", "giống ngắn ngày", "bẫy đèn", "ruộng lúa bờ hoa",
        "công nghệ sinh thái", "VietGAP", "GlobalGAP", "canh tác hữu cơ",
        "tín chỉ carbon", "hệ thống tuần hoàn", "máy cho ăn tự động",
        "bơm năng lượng mặt trời", "luân canh", "xen canh", "màng phủ",
        "tưới tự động", "ao nổi", "nuôi tuần hoàn", "lúa chất lượng cao",
        "bẫy pheromone", "bẫy pheromone thông minh",
        "IoT", "drone", "precision farming", "drip irrigation", "greenhouse",
        "alternate wetting and drying", "integrated pest management",
        "climate-smart agriculture", "conservation agriculture", "agroforestry",
        "intercropping", "crop rotation", "cover cropping", "mulching",
        "solar irrigation", "solar-powered pump", "rice-fish farming",
        "biofertilizer", "biopesticide", "pheromone trap", "mobile advisory",
        "digital advisory service", "soil moisture sensor", "weather station",
        "improved seed", "drought-tolerant seed", "salinity-tolerant seed",
        "salinity sensor",
        "direct seeding", "mechanized transplanting", "integrated farming",
        # v3.1: agronomy commonly names the seed a "variety", not a "seed"
        # ("drought-tolerant rice variety" is IRRI/CGIAR house style) —
        # the "seed" entries above missed this very common phrasing.
        "drought-tolerant variety", "flood-tolerant variety",
        "salt-tolerant variety", "high-yielding variety", "improved variety",
        "drought-tolerant rice variety", "flood-tolerant rice variety",
        "salt-tolerant rice variety",
        "solar-powered irrigation pump", "solar water pump",
        "farmer field school", "conservation tillage", "zero tillage",
        "minimum tillage", "hydroponics", "raised bed farming",
        "organic farming", "organic agriculture", "biogas digester",
    ],
    "actor": [
        "nông dân", "hộ nông dân", "nông hộ", "bà con", "hợp tác xã", "HTX",
        "tổ hợp tác", "doanh nghiệp", "công ty", "trang trại", "chủ vườn",
        "chủ ao", "người nuôi", "người trồng", "anh", "chị", "ông", "bà",
        "cán bộ khuyến nông", "farmer", "farmers", "smallholder",
        "smallholder farmers", "cooperative", "farmer group", "producer group",
        "household", "community", "farm", "extension worker",
    ],
    "problem": [
        "xâm nhập mặn", "nhiễm mặn", "hạn hán", "thiếu nước", "ngập lụt",
        "sạt lở", "sụt lún", "thoái hóa đất", "dịch bệnh", "sâu bệnh",
        "đạo ôn", "rầy nâu", "đốm trắng", "tôm chết", "thiếu lao động",
        "chi phí đầu vào cao", "giá phân bón", "được mùa mất giá",
        "khó tiêu thụ", "tồn dư thuốc", "ô nhiễm", "phát thải",
        "drought", "salinity", "pest outbreak", "flood", "flooding",
        "water scarcity", "water shortage", "soil degradation", "soil erosion",
        "pesticide resistance", "labor shortage", "high input costs",
        "crop losses", "disease outbreak", "low yields", "climate change",
    ],
    "result_word": [
        "năng suất", "sản lượng", "thu nhập", "lợi nhuận", "chi phí",
        "giá thành", "tiết kiệm", "giảm", "tăng", "cải thiện", "nâng cao",
        "rút ngắn", "hiệu quả", "chất lượng", "thiệt hại", "lãi",
        "yield", "yields", "income", "profit", "cost", "costs", "saved",
        "saving", "increased", "increase", "improved", "improvement",
        "reduced", "reduction", "decreased", "decrease", "productivity",
        "harvest", "water use", "production", "losses", "benefit",
    ],
    "place": [
        "ĐBSCL", "đồng bằng sông Cửu Long", "Cần Thơ", "An Giang", "Đồng Tháp",
        "Cà Mau", "Kiên Giang", "Sóc Trăng", "Bạc Liêu", "Hậu Giang",
        "Vĩnh Long", "Tiền Giang", "Long An", "Trà Vinh", "Bến Tre",
        "Tây Nguyên", "Lâm Đồng", "Đắk Lắk", "Gia Lai", "Kon Tum",
        "Ninh Thuận", "Bình Thuận", "Nghệ An", "Thanh Hóa", "Sơn La",
        "Cambodia", "Cambodian", "Battambang", "Kampong Thom",
        "Kampong Cham", "Kampot", "Siem Reap", "Prey Veng", "Takeo",
        "Pursat", "Kandal", "Kratie", "Preah Vihear", "Ratanakiri",
    ],
}

# ---- THANG BẬC TRIỂN KHAI ------------------------------------------------
# Mỗi cụm được gán MỘT BẬC. Bậc là ngữ nghĩa của động từ, không phải trọng số.
SCALE_CUES = ["nhân rộng", "mở rộng mô hình", "lan rộng", "phổ biến rộng rãi",
              "áp dụng đại trà", "nhân ra diện rộng", "scaled up", "rolled out",
              "roll out", "scale up", "expanded to", "expand to",
              "replicated in", "replicate in", "widely adopted"]
              # v3.1: bare infinitives ("plans to ROLL OUT") were missing —
              # only the past-tense forms existed, so a plan to scale up
              # fell all the way to "mention only" instead of "planned".
PILOT_CUES = ["thử nghiệm", "thí điểm", "khảo nghiệm", "trình diễn",
              "mô hình điểm", "bước đầu áp dụng", "piloted",
              "trial", "trialed", "trialled", "tested on"]
              # v3.1: bare "pilot" removed — "the PILOT project team plans
              # to..." matched "pilot" as a cue for whatever practice
              # followed, misreading a project's name/phase as a verb.
              # "piloted" (the verb) is unambiguous and stays.
IMPL_CUES = [
    "đã áp dụng", "đã triển khai", "đã chuyển sang", "đã đưa vào",
    "đã lắp đặt", "đã đầu tư", "đã xây dựng", "đã sử dụng", "đã canh tác",
    "đưa vào sử dụng", "đi vào hoạt động", "đang áp dụng", "đang triển khai",
    "đang sử dụng", "đang canh tác", "đang nuôi theo",
    "áp dụng", "triển khai", "chuyển sang", "lắp đặt", "canh tác theo",
    "nuôi theo", "sản xuất theo", "thực hiện mô hình", "vận hành",
    "bắt đầu sử dụng", "bắt đầu áp dụng", "bắt đầu dùng", "bắt đầu nuôi",
    "bắt đầu trồng", "đưa vào canh tác", "started using",
    # Starfarm 1.9.1: bare Vietnamese "use" verbs, the counterpart of the bare English
    # "use/used". Without them "Nông dân KHÔNG sử dụng drone" was "mention only"
    # instead of "negated", and "bà con dùng drone" was not adoption.
    "sử dụng", "dùng",
    "adopted", "implemented", "deployed", "has used", "have used",
    "are using", "is using", "started to use", "put into practice",
    "now use", "now uses", "use", "uses",
    "introduced on farms", "introduced on their farms", "introduced onto fields",
    "installed", "installed on", "used on farms",
    "adopt", "implement", "deploy",
    # Battambang interview English describes observed farming with ordinary
    # past-tense verbs. These cues still pass the existing proximity and
    # modality gates; their presence alone never proves an innovation is new.
    "grew", "grown", "planted", "planting", "used", "using",
    "broadcasted", "broadcast", "removed", "hired", "joined",
    "switched to", "changed to", "started growing", "started planting",
    "started to grow", "started to plant", "raised",
    # v3.1: bare "introduced" removed — "the workshop introduced X to
    # farmers" describes a demonstration/training event, not adoption on
    # the ground, and was landing false positives straight in VERIFY.
]
ALL_CUES = SCALE_CUES + PILOT_CUES + IMPL_CUES

# Starfarm 1.9.3, open vocabulary (Settings.open_vocab): English verbs of realised uptake
# that news and project reports use far more often than "adopted". Developed on the VAAS
# dev split only (research/data/VAAS/vaas_article_split_20261129.csv).
EN_OPEN_CUES = [
    "applied", "applies", "applying", "apply", "invested in", "invests in", "investing in",
    "invest in", "converted to", "converting to", "convert to", "converted", "built", "has built",
    "put into production", "put into operation", "put into use", "brought into production",
    "cultivating", "cultivated", "cultivates", "raising", "raises", "equipped with",
    "switched", "mechanized", "certified", "grows", "growing", "pioneered",
]
_OPEN_ALL_CUES = ALL_CUES + [c for c in EN_OPEN_CUES if c not in ALL_CUES]

A_NEGATED, A_MENTION, A_PLANNED, A_PILOT, A_IMPL, A_SCALED = -1, 0, 1, 2, 3, 4
ADOPTION_NAME = {
    A_NEGATED: "phủ định/từ bỏ",
    A_MENTION: "chỉ nhắc tới",
    A_PLANNED: "kế hoạch/khuyến nghị",
    A_PILOT: "thí điểm",
    A_IMPL: "đã triển khai",
    A_SCALED: "đã nhân rộng",
}

# Dấu hiệu thì/thể — quyết định HẠ BẬC, chứ không xoá candidate (khác v2).
# v2.1: CHỈ quét PHÍA TRƯỚC cụm triển khai. Trong tiếng Việt, trợ từ thì/thể
# (sẽ, dự kiến, nên, nếu...) đứng TRƯỚC động từ. Mệnh đề mục đích phía sau
# ("đã áp dụng IPM NHẰM giảm chi phí") không làm câu thành kế hoạch.
MODALITY: Dict[str, List[str]] = {
    "kế hoạch": [r"sẽ", r"dự kiến", r"kế hoạch", r"sắp", r"chuẩn bị",
                 r"phấn đấu", r"hướng tới", r"mục tiêu", r"nhằm", r"will",
                 r"plans? to", r"going to", r"intend(?:s|ed)? to", r"propos(?:e|ed) to",
                 r"wants? to", r"wanted to", r"hopes? to", r"hoped to"],
    "khuyến nghị": [r"nên", r"cần phải", r"cần\s+(?:sớm|khẩn)", r"khuyến cáo",
                    r"khuyến nghị", r"đề xuất", r"kêu gọi", r"vận động",
                    r"should", r"recommend\w*", r"encourage[ds]?", r"urge[ds]?",
                    r"advis(?:e|es|ed|ing)", r"call(?:s|ed)?\s+(?:on|for)",
                    r"push(?:es|ed)?\s+for", r"ought to"],
    "giả định": [r"nếu", r"giả sử", r"trường hợp", r"if", r"would", r"could"],
}
RE_MODAL = {k: re.compile(r"(?<!\w)(?:" + "|".join(v) + r")(?!\w)",
                          re.IGNORECASE | re.UNICODE)
            for k, v in MODALITY.items()}
RE_PAST = re.compile(r"(?<!\w)(?:đã|đang|vừa|từng|has|have|had)(?!\w)",
                     re.IGNORECASE | re.UNICODE)
# Phủ định phải đứng SÁT cụm triển khai (cách tối đa 2 từ): "chưa áp dụng",
# "không được áp dụng", "không còn sử dụng". Quét cả câu như v2 khiến
# "máy bay KHÔNG người lái" và "KHÔNG chỉ... mà còn" bị coi là phủ định.
RE_NEG_NEAR = re.compile(
    r"(?<!\w)(chưa|không|chẳng|ngừng|từ bỏ|not|never|no longer|stopped|did not|does not|didn't|doesn't)(?!\w)"
    r"((?:\s+[\wÀ-ỹ]+){0,2})\s*$", re.IGNORECASE | re.UNICODE)
RE_NOT_ONLY = re.compile(r"^\s*(?:chỉ|những|riêng|ngừng|ngớt)(?!\w)", re.IGNORECASE)
RE_FAIL_AFTER = re.compile(r"(?<!\w)(?:thất bại|không thành công|không hiệu quả|"
                           r"bị bỏ dở|failed)(?!\w)", re.IGNORECASE | re.UNICODE)
# "đã triển khai KẾ HOẠCH chuyển đổi số" — đối tượng của động từ là văn bản
# chính sách hay sự kiện, không phải một practice đang được dùng.
RE_POLICY_OBJ = re.compile(
    r"^\s*(?:[\wÀ-ỹ]+\s+){0,1}(?:kế hoạch|đề án|chiến lược|nghị quyết|chỉ thị|"
    r"hội thảo|hội nghị|tập huấn|khảo sát|tuyên truyền)(?!\w)",
    re.IGNORECASE | re.UNICODE)

ANAPHORA = [r"\bmô hình (?:này|trên|đó)\b", r"\bkỹ thuật (?:này|trên|đó)\b",
            r"\bcông nghệ (?:này|trên|đó)\b", r"\bquy trình (?:này|trên|đó)\b",
            r"\bphương pháp (?:này|trên|đó)\b", r"\bgiải pháp (?:này|trên|đó)\b",
            r"\bcách làm (?:này|trên|đó)\b", r"\bhệ thống (?:này|trên|đó)\b"]
RE_ANAPHORA = re.compile("|".join(ANAPHORA), re.IGNORECASE | re.UNICODE)

RE_OPEN_PRACTICE = re.compile(
    r"(?:mô hình|kỹ thuật|công nghệ|quy trình|hệ thống|phương pháp|giải pháp|"
    r"thiết bị|giống|chế phẩm|máy)\s+"
    r"([\wÀ-ỹ][\wÀ-ỹ]*(?:\s+[\wÀ-ỹ]+){0,3})",
    re.IGNORECASE | re.UNICODE)
OPEN_STOP = {"này", "đó", "trên", "mới", "cũ", "sản xuất", "nông nghiệp",
             "canh tác", "trồng trọt", "chăn nuôi", "hiệu quả", "kinh tế",
             "phù hợp", "tiên tiến", "hiện đại", "truyền thống", "khác",
             "tương tự", "nói trên", "trình diễn", "điểm", "mẫu"}

UNIT = (r"%|kg|tạ|tấn|ha|hecta|m2|m3|lít|con|cây|hộ|đồng|nghìn|ngàn|triệu|tỷ|"
        r"ngày|tuần|tháng|vụ|năm|lần|kg/ha|t/ha|tấn/ha|con/m2|"
        r"hectares?|tons?|tonnes?|litres?|liters?|farmers?|households?|"
        r"days?|months?|years?|dollars?|usd")
RE_NUM = re.compile(rf"(\d+(?:[.,]\d+)?)\s*({UNIT})\b", re.IGNORECASE)
RE_PCT = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
RE_FOLD = re.compile(r"gấp\s*(\d+(?:[.,]\d+)?)\s*lần", re.IGNORECASE)
RE_FROMTO = re.compile(r"(?:từ|from)\s*(\d+(?:[.,]\d+)?)[^\d]{0,18}?"
                       r"(?:xuống|lên|còn|to)\s*(\d+(?:[.,]\d+)?)", re.IGNORECASE)
RE_BASELINE = re.compile(r"so với|đối chứng|cao hơn|thấp hơn|gấp|trước đây|"
                         r"vụ trước|năm trước|so cùng kỳ|compared|relative to|"
                         r"versus|than before|baseline|previous season|control group",
                         re.IGNORECASE)
RE_CONTROL = re.compile(r"ruộng đối chứng|nhóm đối chứng|ao đối chứng|"
                        r"thí nghiệm có lặp|bố trí thí nghiệm|randomi[sz]ed",
                        re.IGNORECASE)

TEXT_COLS = ["Content", "content", "context", "text", "Text", "document_text",
             "Document", "Doc", "Sentence Text", "noi_dung", "Nội dung"]
DATE_COLS = ["date", "Date", "timestamp", "time", "created_at", "published",
             "ngay", "Ngày"]
SRC_COLS = ["Source", "source", "domain", "site", "báo", "bao", "publisher"]


# =====================================================================
# 4. TIỆN ÍCH
# =====================================================================

def norm(x: Any) -> str:
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return ""
    return unicodedata.normalize("NFC", str(x)).strip()


_CACHE: Dict[str, re.Pattern] = {}
_VOWELS = set("aeiou")


def _inflect_last_word(word: str) -> str:
    """Regex fragment for one English word, with an optional regular plural
    / 3rd-person-singular suffix on the LAST word of a term.

    v3.1: v3's lexicon added many bare English nouns/verbs ("sensor",
    "pump", "drone", "adopt"...). Because pat() built one exact-string
    regex, "soil moisture sensors" or "the farm adopts X" never matched —
    a silent recall hole unique to English (Vietnamese doesn't inflect).
    Vietnamese terms and ALL-CAPS acronyms (IPM, AWD, SRI) are untouched:
    the ^[a-z]+$ test only fires on plain ASCII lowercase words.
    """
    esc = re.escape(word)
    if not re.fullmatch(r"[a-z]+", word) or len(word) < 3:
        return esc
    if word[-1] in "sxz" or word[-2:] in ("ch", "sh"):
        return esc + "(?:es)?"
    if word[-1] == "y" and word[-2] not in _VOWELS:
        return re.escape(word[:-1]) + "(?:y|ies)"
    return esc + "(?:s)?"


def _term_fragment(k: str) -> str:
    words = k.split(" ")
    parts = [re.escape(w) for w in words[:-1]] + [_inflect_last_word(words[-1])]
    return r"\s+".join(parts)


def _desuffix(text_key: str, canon: Dict[str, str]) -> Optional[str]:
    """Map a matched inflected form back to its canonical lexicon term."""
    if text_key in canon:
        return canon[text_key]
    if text_key.endswith("ies") and (text_key[:-3] + "y") in canon:
        return canon[text_key[:-3] + "y"]
    if text_key.endswith("es") and text_key[:-2] in canon:
        return canon[text_key[:-2]]
    if text_key.endswith("s") and text_key[:-1] in canon:
        return canon[text_key[:-1]]
    return None


_CACHE_MAX = 50_000          # Starfarm: bound the caches in a long-running server


def pat(term: str) -> re.Pattern:
    k = term.lower()
    rx = _CACHE.get(k)
    if rx is None:
        if len(_CACHE) > _CACHE_MAX:
            _CACHE.clear()
        frag = _term_fragment(k)
        rx = re.compile(rf"(?<!\w){frag}(?!\w)", re.IGNORECASE | re.UNICODE)
        _CACHE[k] = rx
    return rx


def sentences(text: str) -> List[str]:
    # Starfarm 1.9.1: also Khmer (។ ៕) and CJK (。！？) sentence marks, which are
    # often not followed by a space. Without them a Khmer document was ONE sentence.
    parts = re.split(r"(?<=[.!?…])\s+|(?<=[។៕。！？])\s*|\n+", text)
    return [p.strip() for p in parts if p and len(p.strip()) > 15]


_RE_THOUSANDS = re.compile(r"^\d{1,3}(?:\.\d{3})+$")
_RE_THOUSANDS_EN = re.compile(r"^\d{1,3}(?:,\d{3})+$")


def num(s: str) -> Optional[float]:
    """Đọc số kiểu Việt: '1.200' = 1200, '2,5' = 2.5, '1.200,5' = 1200.5.

    Starfarm 1.9.1: cũng đọc đúng số kiểu Anh, vì corpus có tiếng Anh (Battambang,
    YouTube): '1,200' = 1200 (không phải 1,2), '1,200.5' = 1200.5. Một dấu phẩy
    theo sau đúng 3 chữ số ('1,200', '12,500,000') là dấu nghìn; '2,5' vẫn là 2,5.
    """
    try:
        s = s.strip()
        if "," in s and "." in s:
            if s.rfind(".") > s.rfind(","):            # 1,200.5 (Anh)
                return float(s.replace(",", ""))
            return float(s.replace(".", "").replace(",", "."))   # 1.200,5 (Việt)
        if _RE_THOUSANDS_EN.match(s):
            return float(s.replace(",", ""))
        if "," in s:
            return float(s.replace(",", "."))
        if _RE_THOUSANDS.match(s):
            return float(s.replace(".", ""))
        return float(s)
    except (ValueError, AttributeError):
        return None


def pick_col(df: pd.DataFrame, cands: Sequence[str]) -> Optional[str]:
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def pct_rank(v: np.ndarray) -> np.ndarray:
    """Phân vị trong corpus (0–1). ĐÂY LÀ CÔNG CỤ XOÁ NGƯỠNG chính của ASM.

    Mọi đại lượng thô (khoảng cách embedding, tỉ lệ burst, số nguồn) đều
    có thang đo phụ thuộc mô hình/ngôn ngữ/độ dài. Phân vị thì không: nó
    chỉ nói "cao hơn bao nhiêu phần trăm phần còn lại CỦA CHÍNH CORPUS
    NÀY". Nhờ vậy không cần abs_strong=0.62 hay coverage_min_st=0.35.
    """
    v = np.asarray(v, dtype=float)
    n = len(v)
    if n == 0:
        return v
    if n == 1:
        return np.array([0.5])
    r = pd.Series(v).rank(method="average").values - 1.0   # đồng hạng = hạng TB
    return r / (n - 1.0)


# =====================================================================
# 5. GOM CÂU CHUYỆN TRÙNG LẶP (MinHash — băm ỔN ĐỊNH)
# ---------------------------------------------------------------------
# SỬA LỖI TÁI LẬP CỦA v2: v2 dùng hash() built-in của Python, vốn được
# ngẫu nhiên hoá theo PYTHONHASHSEED ở MỖI TIẾN TRÌNH. Vì vậy dù có
# seed=42, kết quả gom nhóm KHÔNG tái lập được giữa hai lần chạy độc lập.
# Ở đây dùng blake2b → cùng input, cùng output, mãi mãi.
# =====================================================================

def _stable_hash(g: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "little")


def _minhash(text: str, n_perm: int = DUP_BANDS * DUP_ROWS) -> np.ndarray:
    t = re.sub(r"[^\wÀ-ỹ ]+", " ", text.lower())
    t = re.sub(r"\d+", "#", t)
    toks = t.split()
    grams = {" ".join(toks[i:i + 4]) for i in range(max(len(toks) - 3, 1))}
    if not grams:
        return np.zeros(n_perm, dtype=np.int64)
    h = np.array([_stable_hash(g) & 0x7FFFFFFF for g in grams], dtype=np.int64)
    p = np.int64(2147483647)
    # rút gọn hệ số về < p TRƯỚC khi nhân để h*a < 2^62, không tràn int64
    a = (np.arange(1, n_perm + 1, dtype=np.int64) * 2654435761) % p
    b = (np.arange(n_perm, dtype=np.int64) * 40503) % p
    return ((np.outer(h, a) % p + b) % p).min(axis=0)


def dedup_clusters(texts: Sequence[str]) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros(0, dtype=int)
    sig = np.vstack([_minhash(t) for t in texts])
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for band in range(DUP_BANDS):
        buckets: Dict[bytes, List[int]] = defaultdict(list)
        s = band * DUP_ROWS
        for i in range(n):
            buckets[sig[i, s:s + DUP_ROWS].tobytes()].append(i)
        for mem in buckets.values():
            for j in mem[1:]:
                ra, rb = find(mem[0]), find(j)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    _, cid = np.unique([find(i) for i in range(n)], return_inverse=True)
    return cid


# =====================================================================
# 6. EMBEDDER (từ v5) — sentence-transformers, fallback TF-IDF char n-gram
# =====================================================================

DEFAULT_ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Registry of BERT-family sentence encoders offered in the dashboard.
#   prefix       — text prepended to EVERY input. E5 models are trained with
#                  "query: " / "passage: " and degrade without it. All uses
#                  here are symmetric (phrase↔phrase, story↔story), for which
#                  the E5 authors recommend "query: " on both sides.
#   multilingual — False = English-only: Vietnamese/Khmer text is embedded
#                  poorly, and Vietnamese lexicon terms are excluded from the
#                  semantic prototype (see discover()).
# Sizes are approximate first-run downloads. None of these was trained on
# agriculture-specific data; which one is best for YOUR corpus is an empirical
# question (see README: "Choosing an embedding model").
EMBEDDING_MODELS: Dict[str, Dict[str, Any]] = {
    "BAAI/bge-small-en-v1.5": dict(
        label="BGE small · English · fast", prefix="", multilingual=False,
        size="~130 MB", note="Smallest and fastest; a good first try on a laptop."),
    "BAAI/bge-base-en-v1.5": dict(
        label="BGE base · English · recommended", prefix="", multilingual=False,
        size="~440 MB", note="Stronger English retrieval encoder than MiniLM at a modest cost."),
    "sentence-transformers/all-mpnet-base-v2": dict(
        label="MPNet base · English", prefix="", multilingual=False,
        size="~420 MB", note="Widely used general English sentence encoder."),
    "intfloat/e5-base-v2": dict(
        label="E5 base v2 · English", prefix="query: ", multilingual=False,
        size="~440 MB", note="Uses the 'query: ' input prefix automatically."),
    "intfloat/multilingual-e5-base": dict(
        label="Multilingual E5 base", prefix="query: ", multilingual=True,
        size="~1.1 GB", note="Use when a corpus mixes English with Vietnamese/Khmer/other languages."),
    "BAAI/bge-m3": dict(
        label="BGE-M3 · 100+ languages · heavy", prefix="", multilingual=True,
        size="~2.2 GB", note="Largest and slowest; best coverage for mixed-language corpora."),
    DEFAULT_ST_MODEL: dict(
        label="MiniLM multilingual · legacy default", prefix="", multilingual=True,
        size="~470 MB", note="The v3.0/v3.1 default (2021). Small and multilingual, but older."),
}


class Embedder:
    """TF-IDF fallback or a sentence-transformers (BERT-family) encoder.

    v3.2: the model is selectable; failure to load is recorded in `.error`
    (v3.1 swallowed it, so the dashboard could not say WHY it fell back);
    model-specific input prefixes are applied.
    """

    def __init__(self, use_st: bool = True, log=print,
                 model_name: Optional[str] = None):
        self.kind, self._st, self._tfidf = "tfidf", None, None
        self._fitted = False
        self.model_name = model_name or DEFAULT_ST_MODEL
        meta = EMBEDDING_MODELS.get(self.model_name, {})
        self.prefix: str = meta.get("prefix", "")
        # unknown / custom model: assume multilingual so nothing is filtered
        self.multilingual: bool = bool(meta.get("multilingual", True))
        self.device, self.error = "", ""
        local = None
        if use_st:
            try:  # v3.5: a local model folder runs torch-free (ONNX Runtime or NumPy)
                from .transformer_backend import is_local_model
                local = is_local_model(self.model_name)
            except Exception:  # noqa: BLE001
                local = False
        if use_st and local:
            try:
                from .transformer_backend import LocalEncoder
                self._st = LocalEncoder(self.model_name)
                self.kind, self.device = "local-transformer", "cpu"
                low = self.model_name.lower()
                # folder names carry the model id; English-only unless it says otherwise
                self.multilingual = any(k in low for k in ("multilingual", "m3", "xlm", "labse"))
                if "e5" in low:
                    self.prefix = "query: "
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                log(f"[i] Could not load local model '{self.model_name}' ({self.error}) → TF-IDF.")
        elif use_st:
            try:
                from sentence_transformers import SentenceTransformer
                self._st = SentenceTransformer(self.model_name)
                self.kind = "sentence-transformers"
                self.device = str(getattr(self._st, "device", ""))
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                log(f"[i] Could not load '{self.model_name}' ({self.error}) → "
                    f"falling back to TF-IDF character n-grams. Semantic quality "
                    f"is weaker; every threshold is a percentile, so nothing "
                    f"else needs retuning.")
        if self._st is None:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4),
                                          max_features=60000, sublinear_tf=True)

    @property
    def is_dense(self) -> bool:
        """True for any transformer backend (sentence-transformers or local)."""
        return self.kind in ("sentence-transformers", "local-transformer")

    @property
    def description(self) -> str:
        """Human-readable backend name for metadata and the dashboard."""
        if self.kind == "local-transformer":
            return f"local transformer · {self._st.description}"
        if self.kind == "sentence-transformers":
            dev = f" ({self.device})" if self.device else ""
            return f"sentence-transformers · {self.model_name}{dev}"
        return "TF-IDF character n-grams"

    def _prep(self, texts: List[str]) -> List[str]:
        return [self.prefix + t for t in texts] if self.prefix else list(texts)

    def _st_encode(self, texts: List[str]) -> np.ndarray:
        return self._st.encode(self._prep(texts), batch_size=64, convert_to_numpy=True,
                               normalize_embeddings=True,
                               show_progress_bar=False).astype(np.float32)

    def ensure_fit(self, texts: List[str]) -> None:
        """TF-IDF phải học từ vựng của CHÍNH corpus trước khi encode bất cứ gì."""
        if self._st is None and not self._fitted:
            self._tfidf.fit(list(texts) + [t for v in LEXICON.values() for t in v])
            self._fitted = True

    def fit(self, texts: List[str]) -> np.ndarray:
        if self._st is not None:
            return self._st_encode(texts)
        self.ensure_fit(texts)
        m = self._tfidf.transform(texts)
        return self._l2(np.asarray(m.todense(), dtype=np.float32))

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        if self._st is not None:
            return self._st_encode(texts)
        m = self._tfidf.transform(texts)
        return self._l2(np.asarray(m.todense(), dtype=np.float32))

    def encode_matrix(self, texts: List[str]):
        """Like ``encode`` but keeps TF-IDF SPARSE (rows L2-normalised).

        Starfarm 1.9.3: ``encode`` densifies TF-IDF to n x 60,000 floats, which is
        2.7 GB for 11,500 texts; use this for corpus-wide neighbour searches.
        """
        if self._st is not None or not texts:
            return self.encode(texts)
        from sklearn.preprocessing import normalize
        return normalize(self._tfidf.transform(texts).astype(np.float32), norm="l2")

    @staticmethod
    def _l2(m: np.ndarray) -> np.ndarray:
        return m / np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-12)


# =====================================================================
# 7. PHÁT HIỆN ỨNG VIÊN + THANG BẬC TRIỂN KHAI
# =====================================================================

@dataclass
class Hit:
    doc: int
    sent_i: int
    sentence: str
    practice: str
    practice_src: str          # "lex" | "open" | "sem"
    sem_sim: float
    cue: str
    distance: int
    via_anaphora: bool
    adoption: int
    modality: str
    marked: str


_PRACTICE_RX: Dict[Tuple[str, ...], Tuple[re.Pattern, Dict[str, str]]] = {}


def _key(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def _practice_regex(terms: Sequence[str]) -> Tuple[re.Pattern, Dict[str, str]]:
    """MỘT regex cho cả từ điển (thay vì ~70 lần search mỗi câu).

    Thuật ngữ dài đứng trước nên "tưới ngập khô xen kẽ" thắng "ngập khô xen
    kẽ", "drone phun thuốc" thắng "drone" tại cùng vị trí. v3.1: mỗi thuật
    ngữ tiếng Anh được phép có hậu tố số nhiều/động từ ngôi 3 tùy chọn ở từ
    cuối (xem _inflect_last_word), nên "soil moisture sensors" khớp với
    lexicon "soil moisture sensor" thay vì bị bỏ sót hoàn toàn.
    """
    tk = tuple(terms)
    hit = _PRACTICE_RX.get(tk)
    if hit is None:
        # Starfarm: per-document lexicons (NER/PRAI terms) create many distinct keys.
        if len(_PRACTICE_RX) > 256:
            _PRACTICE_RX.clear()
        uniq = sorted({_key(t): t for t in terms if t.strip()}.items(),
                      key=lambda kv: -len(kv[0]))
        alt = "|".join(_term_fragment(k) for k, _ in uniq)
        rx = re.compile(rf"(?<!\w)(?:{alt})(?!\w)", re.IGNORECASE | re.UNICODE)
        hit = (rx, dict(uniq))
        _PRACTICE_RX[tk] = hit
    return hit


_EN_STOP_WORDS = (r"to|for|with|in|on|at|by|from|which|that|who|whose|and|or|but|as|so|because|"
                  r"since|while|when|after|before|thanks|into|onto|is|are|was|were|be|been|has|have|"
                  r"had|will|would|can|could|should|may|must|helping|helps|help|to|than|of|per|"
                  r"under|over|through|during|along|across|according|instead|such|like")
_RE_EN_OBJECT = re.compile(
    r"^\s*(?:(?:the|a|an|their|his|her|its|our|my|this|these|those|more|over|about|nearly|almost|"
    r"some|many|several|all|both|up to|more than|another|other)\s+)*"
    r"(?:[\d][\d.,]*\s*(?:hectares?|ha|acres?|sao|m2|square meters?|tons?|tonnes?|heads?|trees?|"
    r"plants?|ponds?|cages?|households?|%|percent)?\s*(?:of\s+)?)?"
    rf"((?:(?!(?:{_EN_STOP_WORDS})\b)[A-Za-z][\w'/-]*)"
    rf"(?:\s+(?!(?:{_EN_STOP_WORDS})\b)[A-Za-z0-9][\w'/-]*){{0,5}})", re.IGNORECASE)
_RE_EN_PASSIVE = re.compile(
    r"(?<!\w)(?:(?:has|have|had)\s+been|(?:is|are|was|were)(?:\s+being)?)\s+(?:\w+ly\s+)?"
    r"(applied|used|grown|planted|installed|deployed|adopted|implemented|built|cultivated|raised|"
    r"certified|put into production|put into use|put into operation|brought into production|"
    r"invested|developed and applied|mechanized|replicated|expanded|piloted|tested)(?!\w)",
    re.IGNORECASE)
_RE_DET_LEAD = re.compile(r"^(?:the|a|an|their|his|her|its|our|this|these|those|many|some|all|"
                          r"new|both)\s+", re.IGNORECASE)
# Heads that are not practices: people, money, abstract effort, time, places.
OPEN_EN_STOP_HEAD = {
    "it", "them", "they", "this", "that", "these", "those", "he", "she", "we", "you", "i", "us",
    "people", "farmers", "farmer", "households", "household", "members", "member", "workers",
    "money", "capital", "funds", "billion", "million", "vnd", "dong", "usd", "budget",
    "efforts", "effort", "resources", "attention", "time", "years", "year", "months", "days",
    "also", "not", "only", "very", "much", "even", "still", "already", "currently", "now",
    "research", "measures", "solutions", "policies", "policy", "regulations", "plans", "plan",
    "training", "meeting", "conference", "workshop", "propaganda", "area", "areas", "land",
    "here", "there", "itself", "themselves", "everything", "something", "nothing", "one",
}
_NOUNABLE_GERUND = re.compile(r"^\s+(?:area|areas|region|regions|zone|zones|season|seasons|code|codes|"
                              r"conditions?|households?|villages?|communes?|provinces?|localities)(?!\w)",
                              re.IGNORECASE)


# A phrase made only of these words names a sector or an abstraction, not a practice.
OPEN_EN_GENERIC = {
    "agriculture", "agricultural", "production", "science", "sciences", "technology", "technologies",
    "high", "tech", "high-tech", "model", "models", "lot", "lots", "concerns", "concern", "products",
    "product", "solutions", "solution", "measures", "measure", "methods", "method", "advances",
    "advance", "scientific", "technical", "new", "modern", "process", "processes", "sector", "field",
    "fields", "activities", "activity", "work", "development", "economy", "economic", "things",
    "investment", "projects", "project", "programs", "program", "programmes", "programme", "it",
    "sustainable", "effective", "efficient", "advanced", "farming", "business", "businesses",
}

# English irrealis / non-factual frames read in the clause before the cue (open mode).
# MODALITY above already has will / plan to / should / recommend / if / would / could.
_RE_EN_IRREALIS = re.compile(
    r"(?<!\w)(?:can|may|might|must|need(?:s|ed)?\s+to|have\s+to|has\s+to|aim(?:s|ed|ing)?\s+(?:to|at)|"
    r"strive[sd]?\s+to|striving\s+to|expected\s+to|in\s+order\s+to|so\s+as\s+to|in\s+order\s+for|"
    r"orient(?:ed|ation)?|goal|goals|target(?:s|ed)?|by\s+20[2-9]\d|difficult(?:y|ies)|barriers?|"
    r"obstacles?|challenges?|attract\w*|support(?:s|ed|ing)?|help(?:s|ed|ing)?|enable[sd]?|"
    r"promot(?:e|es|ed|ing)|creat(?:e|es|ing)\s+(?:favorable\s+)?conditions?|mobiliz\w+|"
    r"call(?:s|ed)?\s+on|focus(?:es|ed|ing)?\s+on|direct(?:s|ed)?|guid(?:e|es|ed|ing)|"
    r"instruct(?:s|ed)?|propos(?:e|es|ed|al)|solutions?|tasks?|need|needs|requir\w+)(?!\w)",
    re.IGNORECASE)
_RE_EN_TO_INF = re.compile(r"(?<!\w)to\s+(?:\w+ly\s+)?$", re.IGNORECASE)
_RE_EN_STARTED_TO = re.compile(r"(?<!\w)(?:start(?:s|ed)?|began|begun|continu(?:e|es|ed)|"
                               r"manag(?:e|es|ed)|decid(?:e|es|ed)|used|chose|opted)\s+to\s+$",
                               re.IGNORECASE)
_RE_EN_PREP_GERUND = re.compile(r"(?<!\w)(?:of|in|on|for|about|toward|towards)\s+$",
                                re.IGNORECASE)
_RE_EN_NEG = re.compile(r"(?<!\w)(?:no|not|never|without|none|lack(?:s|ed|ing)?(?:\s+of)?|few|"
                        r"limited|hardly|rarely|yet\s+to|unable\s+to|fail(?:s|ed)?\s+to)"
                        r"(?:\s+[\w-]+){0,2}\s*$", re.IGNORECASE)
_RE_EN_REALIS = re.compile(r"(?<!\w)(?:has|have|had|was|were|did|already|successfully|now|"
                           r"currently|since|in\s+(?:19|20)\d\d|last\s+year|so\s+far|up\s+to\s+now)(?!\w)",
                           re.IGNORECASE)


def english_open_modality(sent: str, cue: str, cue_pos: int, practice: str) -> Optional[str]:
    """Extra English checks used only in open-vocabulary mode. None = no objection.

    Returns 'phủ định', 'kế hoạch' (irrealis) or 'nhắc tới' (gerund used as a noun).
    """
    before = sent[:cue_pos]
    if _RE_EN_NEG.search(before[-40:]):
        return "phủ định"
    if _RE_EN_TO_INF.search(before[-12:]) and not _RE_EN_STARTED_TO.search(before[-25:]):
        return "kế hoạch"                                 # "to invest in", "need to apply"
    if cue.lower().endswith("ing") and _RE_EN_PREP_GERUND.search(before[-8:]):
        return "nhắc tới"                                 # "the process of applying X"
    win = before[-CLAUSE:]
    last_irr = max((m.start() for m in _RE_EN_IRREALIS.finditer(win)), default=-1)
    last_real = max((m.start() for m in _RE_EN_REALIS.finditer(win)), default=-1)
    if last_irr >= 0 and last_irr > last_real:
        return "kế hoạch"
    return None


# Frame nouns, quantities and adverbs: "applied for a PERIOD", "grown NATURALLY",
# "raising THOUSAND HECTARES" are not practices (found on the VAAS case-study ranking).
OPEN_EN_FRAME = {
    "period", "periods", "stage", "stages", "type", "types", "kind", "kinds", "way", "ways", "form",
    "forms", "right", "thousand", "thousands", "hundred", "hundreds", "hectare", "hectares", "ha",
    "tons", "tonnes", "ton", "percent", "times", "part", "parts", "number", "amount", "level",
    "levels", "scale", "step", "steps", "round", "rounds", "phase", "phases", "much", "most", "well",
    "first", "second", "time", "rate", "share", "basis", "purpose", "role", "result", "results",
    # Starfarm 1.9.4 (YouTube advisory speech): degree words and measures are not practices
    # ("grows TOO FAST", "QUITE A LOT", "the HIGHEST AMOUNT", "raises commercial VALUE").
    "too", "quite", "very", "so", "highest", "lowest", "more", "less", "enough", "amount", "amounts",
    "dose", "doses", "dosage", "series", "value", "values", "quality", "price", "prices", "income",
    "yield", "yields", "productivity", "efficiency", "energy", "fast", "slow", "lot", "lots",
    "if", "when", "whether", "unless",
}
# Heads (last word) that name a measure or an outcome, not a practice.
OPEN_EN_BAD_HEAD = {"value", "values", "amount", "amounts", "dose", "doses", "series", "quality", "price",
                    "prices", "income", "yield", "yields", "productivity", "efficiency", "energy", "fast",
                    "lot", "lots", "time", "times", "level", "levels", "rate", "rates"}


def _clean_open(np_text: str) -> str:
    p = _RE_DET_LEAD.sub("", np_text.strip(" ,.;:\"'()")).strip()
    words = [w.lower().strip(",.") for w in p.split()]
    if not words or all(w in OPEN_EN_GENERIC or w in OPEN_EN_FRAME for w in words):
        return ""
    if words[0] in OPEN_EN_FRAME or (words[0].endswith("ly") and len(words[0]) > 4):
        return ""                        # "naturally", "period of ...", "thousand hectares ..."
    if words[-1] in OPEN_EN_BAD_HEAD:
        return ""                        # "commercial value", "the highest amount"
    return p


def find_open_english(sent: str) -> List[Tuple[str, int, str, int]]:
    """Open-vocabulary practices governed by an English adoption verb (Starfarm 1.9.3).

    Active: CUE + object noun phrase ("has invested in [dryers]", "apply [mesh bags]").
    Passive: noun phrase + be + participle ("[new lotus varieties] have been put into
    production"). The phrase is at most 6 words and stops at function words, so it is
    a span of the text, never a paraphrase.
    """
    out: List[Tuple[str, int, str, int]] = []
    seen = set()

    def add(p: str, pos: int) -> None:
        words = p.split()
        if not words or len(p) < 3 or words[0].lower() in OPEN_EN_STOP_HEAD \
                or words[-1].lower() in OPEN_EN_STOP_HEAD or p.lower() in seen:
            return
        seen.add(p.lower())
        out.append((p.lower(), pos, "open", len(p)))

    for c in _OPEN_ALL_CUES:
        if not c.isascii():
            continue
        for m in pat(c).finditer(sent):
            if c in _NOUNABLE_CUES and _is_noun_use(sent, m.start(), m.end()):
                continue
            if c.endswith("ing") and (_NOUNABLE_GERUND.match(sent[m.end():m.end() + 20])
                                      or _RE_NOUN_BEFORE.search(sent[max(0, m.start() - 30):m.start()])):
                continue
            mo = _RE_EN_OBJECT.match(sent[m.end():m.end() + 90])
            if mo and mo.group(1):
                p = _clean_open(mo.group(1))
                add(p, sent.find(p, m.end()) if p else m.end())
            if len(out) >= 3:
                return out
    for m in _RE_EN_PASSIVE.finditer(sent):
        before = sent[:m.start()]
        clause = re.split(r"[,;:()\"“”]|\b(?:that|which|and|but|when|while|because|so|if|unless|"
                          r"although|though|once|whether|as|until|before|after)\b", before, flags=re.IGNORECASE)[-1]
        words = clause.split()[-6:]
        p = _clean_open(" ".join(words))
        if p:
            add(p, before.rfind(p) if before.rfind(p) >= 0 else m.start())
        if len(out) >= 3:
            break
    return out


def find_practices(sent: str, lex: Dict[str, List[str]], open_vocab: bool = False
                   ) -> List[Tuple[str, int, str, int]]:
    """Trả về tối đa 3 practice KHÁC NHAU: (tên, vị trí, nguồn, độ dài khớp)."""
    out: List[Tuple[str, int, str, int]] = []
    if lex["practice"]:
        rx, canon = _practice_regex(lex["practice"])
        seen = set()
        for m in rx.finditer(sent):
            mk = _key(m.group(0))
            name = canon.get(mk) or _desuffix(mk, canon) or m.group(0)
            if name.lower() in seen:
                continue
            seen.add(name.lower())
            out.append((name, m.start(), "lex", m.end() - m.start()))
            if len(out) >= 3:
                break
    if out:
        return out
    for m in RE_OPEN_PRACTICE.finditer(sent):
        p = re.sub(r"\b(?:này|đó|của|và|với|trên|cho|để|nhằm|tại|ở|trong)\b.*$",
                   "", m.group(1)).strip(" ,.;:")
        if len(p) >= 3 and p.lower() not in OPEN_STOP:
            out.append((p.lower(), m.start(1), "open", len(p)))
        if len(out) >= 2:
            break
    if not out and open_vocab:
        out = find_open_english(sent)
    return out


# Starfarm 1.9.1: bare "use"/"uses" were added as adoption cues (3.5, Battambang),
# but in news text they are very often the NOUN: "the use of drones is still rare"
# was read as "drones: implemented". A determiner before it, or "of" after it,
# marks the noun.
_NOUNABLE_CUES = {"use", "uses"}
_RE_NOUN_BEFORE = re.compile(
    r"(?<!\w)(?:the|a|an|its|their|his|her|our|this|that|no|any|wider|widespread|"
    r"increased|increasing|limited|growing|excessive|efficient|proper)\s+$", re.IGNORECASE)
_RE_NOUN_AFTER = re.compile(r"^\s+of(?!\w)", re.IGNORECASE)


def _is_noun_use(sent: str, start: int, end: int) -> bool:
    return bool(_RE_NOUN_BEFORE.search(sent[max(0, start - 30):start])
                or _RE_NOUN_AFTER.match(sent[end:end + 6]))


def bind_cue(sent: str, p_pos: int, p_len: int,
             cues: Optional[Sequence[str]] = None) -> Optional[Tuple[str, int, int]]:
    """Cụm triển khai phải NẰM SÁT practice — điều v5 hoàn toàn thiếu.

    v5 chỉ hỏi 'văn bản có practice?' và 'có từ áp dụng?', không hỏi 'từ áp
    dụng ấy có áp dụng ĐÚNG practice ấy không?'. Đây là ràng buộc cấu trúc,
    và nó thay thế hoàn toàn coherence_amplitude=0.20 của v5: thay vì nhân
    điểm cho 'có vẻ khớp', ta YÊU CẦU khớp về mặt cú pháp.
    """
    best = None
    for c in (ALL_CUES if cues is None else cues):
        for m in pat(c).finditer(sent):
            if c in _NOUNABLE_CUES and _is_noun_use(sent, m.start(), m.end()):
                continue          # "the use of drones" is a noun, not "farmers use drones"
            if cues is not None and c.endswith("ing") and c in EN_OPEN_CUES and (
                    _NOUNABLE_GERUND.match(sent[m.end():m.end() + 20])
                    or _RE_NOUN_BEFORE.search(sent[max(0, m.start() - 30):m.start()])):
                continue          # "the growing area", "raising households": nouns
            if m.end() <= p_pos:
                d, ok = p_pos - m.end(), (p_pos - m.end()) <= CUE_AFTER
            elif m.start() >= p_pos + p_len:
                d = m.start() - (p_pos + p_len)
                ok = d <= CUE_BEFORE
            elif m.start() >= p_pos and m.end() <= p_pos + p_len:
                # v3.5: the cue is part of the practice NAME ("RAISED bed farming",
                # "USED on farms"), not a verb acting on it. The Battambang cue list
                # added "raised"/"used", which made this case real.
                continue
            else:
                d, ok = 0, True
            if ok and (best is None or d < best[2]):
                best = (c, m.start(), d)
    return best


def read_modality(sent: str, cue_pos: int, cue_len: int = 0,
                  p_pos: int = -1, p_len: int = 0) -> str:
    """Đọc thì/thể của cụm triển khai. Trả về một trong:
    'thực hữu' · 'kế hoạch' · 'khuyến nghị' · 'giả định' · 'phủ định' ·
    'đối tượng là kế hoạch/sự kiện'.

    Quy tắc (v2.1):
      1. Tên practice bị che trước khi quét, để chữ trong tên practice
         ("máy bay không người lái") không bị đọc là trợ từ.
      2. Phủ định chỉ tính khi đứng sát trước cụm (≤ 2 từ), trừ "không chỉ /
         không những"; hoặc khi sau cụm có "thất bại / không hiệu quả".
      3. Kế hoạch / khuyến nghị / giả định chỉ quét PHÍA TRƯỚC cụm, trong
         một mệnh đề (CLAUSE ký tự). Nếu 'đã/đang/vừa' đứng GẦN cụm hơn trợ
         từ tình thái thì câu là thực hữu ("Theo kế hoạch, HTX đã áp dụng").
    """
    masked = sent
    if p_pos >= 0 and p_len > 0:
        masked = sent[:p_pos] + "X" * p_len + sent[p_pos + p_len:]
    cue_end = cue_pos + cue_len

    # (2) phủ định sát trước cụm
    m = RE_NEG_NEAR.search(masked[max(0, cue_pos - 40):cue_pos])
    if m:
        after_neg = masked[max(0, cue_pos - 40) + m.end(1):]
        if not (m.group(1).lower() == "không" and RE_NOT_ONLY.match(after_neg)):
            return "phủ định"
    if RE_FAIL_AFTER.search(masked[cue_end:cue_end + 80]):
        return "phủ định"

    # đối tượng của động từ là kế hoạch / hội thảo ... (không phải practice)
    if RE_POLICY_OBJ.match(masked[cue_end:cue_end + 40]):
        return "đối tượng là kế hoạch/sự kiện"

    # (3) tình thái phía trước, trong một mệnh đề — gần nhất thắng
    win = masked[max(0, cue_pos - CLAUSE):cue_pos]
    last_past = max((mm.start() for mm in RE_PAST.finditer(win)), default=-1)
    if RE_PAST.match(sent[cue_pos:cue_end]):        # cụm "đã áp dụng" tự mang thì
        last_past = len(win)
    best_reason, best_pos = None, -1
    for reason, rx in RE_MODAL.items():
        for mm in rx.finditer(win):
            if mm.start() > best_pos:
                best_reason, best_pos = reason, mm.start()
    if best_reason is not None and best_pos > last_past:
        return best_reason
    return "thực hữu"


def adoption_level(cue: str, modality: str) -> int:
    """THANG BẬC thay cho CỔNG NHỊ PHÂN — điểm 8 & 9 trong nhận xét của bạn.

    v2 chặn thẳng 'sẽ triển khai'. Đúng cho câu hỏi "đã là đổi mới chưa?",
    nhưng SAI cho câu hỏi "có tín hiệu gì đang hình thành không?". Ở đây
    'sẽ triển khai' không bị xoá — nó xuống bậc 1 và nằm ở bảng riêng.
    Người dùng chọn ngưỡng bằng --min-adoption, và MỌI BẬC đều được xuất ra.
    """
    if modality == "phủ định":
        return A_NEGATED
    if modality in ("kế hoạch", "khuyến nghị", "giả định",
                    "đối tượng là kế hoạch/sự kiện"):
        return A_PLANNED
    c = cue.lower()
    if any(c == s.lower() or s.lower() in c for s in SCALE_CUES):
        return A_SCALED
    if any(c == s.lower() or s.lower() in c for s in PILOT_CUES):
        return A_PILOT
    return A_IMPL


def mark(sent: str, practice: str, cue: str) -> str:
    out = sent
    for t in (practice, cue):
        try:
            out = pat(t).sub(lambda mm: f"⟦{mm.group(0)}⟧", out, count=1)
        except re.error:
            pass
    return out.strip()[:700]


_PRIORITY = {A_SCALED: 6, A_IMPL: 5, A_PILOT: 4, A_PLANNED: 3,
             A_NEGATED: 2, A_MENTION: 1}


def _better(a: Hit, b: Hit) -> bool:
    """a tốt hơn b? Bậc triển khai cao hơn → nguồn từ điển → cụm gần hơn."""
    ka = (_PRIORITY[a.adoption], a.practice_src == "lex", -max(a.distance, 0))
    kb = (_PRIORITY[b.adoption], b.practice_src == "lex", -max(b.distance, 0))
    return ka > kb


def _ground(di: int, si: int, sent: str, sents: List[str], pname: str,
            ppos: int, plen: int, psrc: str, sem_sim: float,
            st: Settings) -> Hit:
    """Gắn một practice với cụm triển khai gần nhất và đọc thì/thể."""
    cues = _OPEN_ALL_CUES if getattr(st, "open_vocab", False) else None
    found = bind_cue(sent, ppos, plen, cues)
    via_ana, host, hp_pos, hp_len = False, sent, ppos, plen
    if found is None and st.allow_next_sentence and si + 1 < len(sents):
        nxt = sents[si + 1]
        m_ana = RE_ANAPHORA.search(nxt)
        if m_ana:
            f2 = bind_cue(nxt, m_ana.start(), len(m_ana.group(0)), cues)
            if f2:
                found, via_ana, host = f2, True, nxt
                hp_pos, hp_len = m_ana.start(), len(m_ana.group(0))
    if found is None:
        return Hit(di, si, sent[:700], pname, psrc, sem_sim, "", -1, False,
                   A_MENTION, "-", mark(sent, pname, pname))
    cue, cpos, dist = found
    mod = read_modality(host, cpos, len(cue), hp_pos, hp_len)
    if cues is not None and mod == "thực hữu" and cue.isascii():
        extra = english_open_modality(host, cue, cpos, pname)
        if extra == "nhắc tới":
            return Hit(di, si, sent[:700], pname, psrc, sem_sim, cue, dist, via_ana,
                       A_MENTION, "danh động từ", mark(sent, pname, cue))
        if extra:
            mod = extra
    lvl = adoption_level(cue, mod)
    disp = sent if not via_ana else f"{sent} ⟶ {host}"
    return Hit(di, si, disp[:700], pname, psrc, sem_sim, cue, dist, via_ana,
               lvl, mod, mark(disp, pname, cue))


def discover(texts: Sequence[str], lex: Dict[str, List[str]], st: Settings,
             emb_model: Optional[Embedder], log=print) -> List[Hit]:
    """Ba nguồn ứng viên: từ điển → mẫu mở → SEMANTIC (kế thừa v5).

    v2.1: quét MỌI câu của văn bản và giữ câu TỐT NHẤT cho mỗi practice
    (bậc triển khai cao nhất). Bản cũ dừng ở câu đầu tiên có practice nên
    "Nhà màng đang là xu hướng. HTX X đã lắp đặt nhà màng..." chỉ được
    tính là 'chỉ nhắc tới'. Mỗi văn bản có thể cho nhiều practice.
    """
    best: Dict[Tuple[int, str], Hit] = {}
    pending: List[Tuple[int, int, str, List[str]]] = []

    def keep(h: Hit) -> None:
        k = (h.doc, h.practice.lower())
        if k not in best or _better(h, best[k]):
            best[k] = h

    for di, text in enumerate(texts):
        sents = sentences(text)
        for si, sent in enumerate(sents):
            practices = find_practices(sent, lex, st.open_vocab)
            if not practices:
                if any(pat(c).search(sent) for c in ALL_CUES):
                    pending.append((di, si, sent, sents))
                continue
            for pname, ppos, psrc, plen in practices:
                keep(_ground(di, si, sent, sents, pname, ppos, plen, psrc, 0.0, st))

    # ---- tầng semantic: NGÂN SÁCH thay cho NGƯỠNG SIMILARITY ----------
    if emb_model is not None and pending and st.semantic_budget > 0:
        proto_terms = [t for t in lex["practice"] if t.strip()]
        if not getattr(emb_model, "multilingual", True):
            # An English-only encoder embeds Vietnamese terms as noise; averaging
            # them into the prototype would blur it. Keep ASCII (English) terms.
            english = [t for t in proto_terms if t.isascii()]
            proto_terms = english or proto_terms
        proto = emb_model.encode(proto_terms).mean(axis=0, keepdims=True)
        proto = proto / max(float(np.linalg.norm(proto)), 1e-12)

        cand_rows: List[Tuple[int, str, int]] = []   # (pending_idx, phrase, pos)
        for pi, (_, _, sent, _) in enumerate(pending):
            for ph, pos in _candidate_phrases(sent):
                cand_rows.append((pi, ph, pos))
                if len(cand_rows) >= SEM_MAX_CAND:
                    break
            if len(cand_rows) >= SEM_MAX_CAND:
                break
        if cand_rows:
            # Starfarm 1.9.3: sparse TF-IDF here; the dense path was 20,000 x 60,000 floats (4.8 GB).
            enc = getattr(emb_model, "encode_matrix", emb_model.encode)
            ce = enc([c[1] for c in cand_rows])
            sims = np.asarray(ce @ proto.T, dtype=np.float64).reshape(-1)
            # ngưỡng = phân vị tương ứng NGÂN SÁCH, không phải hằng số 0.35
            thr = float(np.quantile(sims, 1.0 - st.semantic_budget))
            pick: Dict[int, Tuple[str, int, float]] = {}
            for (pi, ph, pos), sm in zip(cand_rows, sims):
                if sm >= thr and (pi not in pick or sm > pick[pi][2]):
                    pick[pi] = (ph, pos, float(sm))
            log(f"[i] semantic discovery: {len(pending)} câu có cụm triển khai "
                f"nhưng không rõ practice → nhận {len(pick)} ứng viên "
                f"(ngưỡng phân vị {1-st.semantic_budget:.0%} = sim {thr:.3f})")
            for pi, (ph, pos, sm) in pick.items():
                di, si, sent, sents = pending[pi]
                if bind_cue(sent, pos, len(ph)) is None:
                    continue
                keep(_ground(di, si, sent, sents, ph.lower(), pos, len(ph),
                             "sem", round(sm, 3), st))
    return sorted(best.values(), key=lambda h: (h.doc, h.sent_i))


def _candidate_phrases(sent: str, cap: int = 40) -> List[Tuple[str, int]]:
    out, seen = [], set()
    for n in (2, 3, 4):
        for m in re.finditer(rf"(?<!\w)((?:[\wÀ-ỹ\-]+\s+){{{n-1}}}[\wÀ-ỹ\-]+)(?!\w)",
                             sent):
            ph = m.group(1).strip()
            k = ph.lower()
            if 6 <= len(ph) <= 60 and k not in seen and k not in OPEN_STOP:
                out.append((ph, m.start(1)))
                seen.add(k)
            if len(out) >= cap:
                return out
    return out


# =====================================================================
# 8. HỒ SƠ BẰNG CHỨNG (từ v2) — KHÔNG DÙNG ĐỂ LOẠI ỨNG VIÊN
# ---------------------------------------------------------------------
# Điểm 8 trong nhận xét của bạn, đã sửa: v2 mặc định min_evidence=1 khiến
# "HTX A đã bắt đầu dùng drone phun thuốc" (có practice + có adoption thật,
# chưa nói kết quả) BỊ LOẠI. Sai — một đổi mới không cần có bằng chứng hiệu
# quả mới tồn tại. Ở ASM, evidence là MỘT TRỤC ĐỘC LẬP, không phải bộ lọc.
# =====================================================================

def evidence_grade(sent: str, lex: Dict[str, List[str]]) -> Tuple[int, str]:
    """0 không có · 1 định tính · 2 có số · 3 có số + mốc so sánh/đối chứng."""
    res_pos = [m.start() for w in lex["result_word"] for m in pat(w).finditer(sent)]
    numeric_hits = list(RE_NUM.finditer(sent)) + list(RE_PCT.finditer(sent))
    # v2.1: con số chỉ là KẾT QUẢ khi đứng gần từ chỉ kết quả. Bản cũ tính
    # mọi con số khi câu không có từ kết quả → "thí điểm tại 12 hộ",
    # "trên 300 ha" (quy mô áp dụng) bị xếp thành bằng chứng định lượng.
    scored = [(min(abs(m.start() - p) for p in res_pos), m) for m in numeric_hits
              if res_pos and any(abs(m.start() - p) <= NEAR_RESULT for p in res_pos)]
    # "giảm từ 1.200 xuống 300" tự nó đã là số liệu có mốc so sánh
    for m in RE_FROMTO.finditer(sent):
        if res_pos and any(abs(m.start() - p) <= NEAR_RESULT for p in res_pos):
            return 3, f"{m.group(0).strip()} + mốc so sánh"
    if scored:
        span = min(scored, key=lambda x: (x[0], x[1].start()))[1].group(0)
        if RE_CONTROL.search(sent):
            return 3, f"{span} + đối chứng"
        if RE_BASELINE.search(sent):
            return 3, f"{span} + mốc so sánh"
        return 2, span
    return (1, "chỉ định tính") if res_pos else (0, "")


def magnitude(sent: str) -> float:
    best = 0.0
    for m in RE_PCT.finditer(sent):
        v = num(m.group(1))
        if v:
            best = max(best, min(v, 100) / 50)
    for m in RE_FOLD.finditer(sent):
        v = num(m.group(1))
        if v and v > 1:
            best = max(best, min((v - 1) / 3, 1.0))
    for m in RE_FROMTO.finditer(sent):
        a, b = num(m.group(1)), num(m.group(2))
        if a and b and max(a, b) > 0:
            best = max(best, min(abs(a - b) / max(a, b) * 2, 1.0))
    return round(min(best, 1.0), 3)


# =====================================================================
# 9. TẦNG ĐỘ NỔI (EMERGENCE) — thế mạnh v5, nhưng tính trên CÂU CHUYỆN
# ---------------------------------------------------------------------
# Điểm 14 trong nhận xét của bạn: một bài được 25 báo đăng lại KHÔNG phải
# burst. Mọi đại lượng ở đây đếm theo CỤM TRÙNG LẶP (câu chuyện độc lập),
# và thêm số NGUỒN độc lập nếu có cột Source.
#
# Bốn thành phần, mỗi cái quy về PHÂN VỊ CORPUS rồi lấy TRUNG VỊ:
#   novelty       — practice này khác lạ so với phần còn lại của corpus?
#   growth        — z-score Poisson: số câu chuyện gần đây so với kỳ vọng
#   corroboration — bao nhiêu câu chuyện / nguồn ĐỘC LẬP nhắc tới?
#   recency       — lần đầu xuất hiện có mới không?
#
# VÌ SAO TRUNG VỊ CHỨ KHÔNG PHẢI TỔNG CÓ TRỌNG SỐ:
#   trung vị của các phân vị là một phép GỘP HẠNG (rank aggregation) —
#   bất biến với mọi phép biến đổi đơn điệu của từng thành phần, và KHÔNG
#   CÓ THAM SỐ. Reviewer hỏi "why w_novelty=0.15?" thì câu trả lời là
#   "không có w_novelty". Ai muốn trọng số vẫn chạy được --sensitivity để
#   thấy trọng số ngẫu nhiên hầu như không đổi top-K.
# =====================================================================

def emergence_table(feats: pd.DataFrame, story_novelty: Dict[int, float],
                    st: Settings) -> pd.DataFrame:
    d = feats[feats["adoption"] >= A_MENTION].copy()
    if not len(d):
        return pd.DataFrame()
    d["story"] = d["dup_cluster"]
    per: Dict[str, Dict[str, Any]] = {}
    has_date = d["period"].notna().any()
    # `p is not None` alone is not enough: a pd.Series of periods turns None into NaT,
    # which is not None, and NaT sorts as neither min nor max -- a NaT in the first
    # position makes max()/min() return NaT, and (last - first_all).n then raises.
    periods = [p for p in d["period"] if p is not None and not pd.isna(p)]
    last = max(periods) if periods else None
    first_all = min(periods) if periods else None
    has_date = has_date and last is not None and first_all is not None
    cutoff = (last - (st.recent_months - 1)) if has_date else None

    for p, g in d.groupby("practice"):
        u = g.drop_duplicates(subset=["story"])
        stories = len(u)
        sources = int(g.loc[g["source"].astype(str).ne(""), "source"].nunique()) or stories
        rec = hist = 0
        first_seen = None
        if has_date:
            gp = u[u["period"].notna()]
            if len(gp):
                first_seen = min(gp["period"])
                rec = int((gp["period"] >= cutoff).sum())
                hist = int((gp["period"] < cutoff).sum())
        per[p] = dict(practice=p, so_cau_chuyen=stories, so_nguon=sources,
                      so_lan_dang=len(g), gan_day=rec, truoc_do=hist,
                      lan_dau_thay=str(first_seen) if first_seen else "",
                      novelty_raw=float(np.median(
                          [story_novelty.get(int(s), 0.5) for s in u["story"]])))
    t = pd.DataFrame(list(per.values()))

    # --- growth: z-score Poisson, KHÔNG phải tỉ số tuỳ tiện của v5 ------
    # v5: ratio = r_rate/(h_rate+1e-9), và khi h_rate=0 thì gán r_rate*4 —
    # con số 4 không có ý nghĩa thống kê. Ở đây: dưới giả thuyết "tốc độ
    # không đổi", số câu chuyện gần đây ~ Poisson(λ·W). z = (obs-exp)/√exp
    # có ý nghĩa và so sánh được giữa các practice.
    if has_date and last is not None and first_all is not None:
        total_m = max(1, (last - first_all).n + 1)
        hist_m = max(1, total_m - st.recent_months)
        lam = (t["truoc_do"] / hist_m).values
        exp = np.maximum(lam * st.recent_months, 0.5)     # prior Jeffreys 0.5
        t["growth_z"] = ((t["gan_day"].values - exp) / np.sqrt(exp)).round(2)
    else:
        t["growth_z"] = 0.0

    if has_date:
        seen = [pd.Period(s, freq="M") for s in t["lan_dau_thay"] if s]
        base = min(seen) if seen else None
        t["first_age"] = [
            (pd.Period(s, freq="M") - base).n if (s and base is not None) else 0
            for s in t["lan_dau_thay"]]
    else:
        t["first_age"] = 0

    t["pct_novelty"] = pct_rank(t["novelty_raw"].values)
    t["pct_growth"] = pct_rank(t["growth_z"].values)
    t["pct_corrob"] = pct_rank(np.log1p(t["so_cau_chuyen"].values
                                        + t["so_nguon"].values))
    t["pct_recency"] = pct_rank(t["first_age"].values)
    comp = t[["pct_novelty", "pct_growth", "pct_corrob", "pct_recency"]].values
    t["emergence"] = np.median(comp, axis=1).round(3)      # GỘP HẠNG, 0 tham số
    t["emergence_pct"] = pct_rank(t["emergence"].values).round(3)
    t["emergence_class"] = emergence_classes(t["emergence_pct"].values)
    t["canh_bao"] = np.where(t["so_cau_chuyen"] <= MIN_STORIES_EMERGE,
                             "chỉ 1 câu chuyện — độ nổi chưa đáng tin", "")
    return t.sort_values("emergence_pct", ascending=False).reset_index(drop=True)


EMERGENCE_UNDETERMINED = "chưa xác định"


def emergence_classes(pct: np.ndarray) -> List[str]:
    """Terciles of the emergence percentile, robust to ties (Starfarm 1.9.1).

    The old rule ``"cao" if v >= q2`` put EVERY practice in "cao" whenever the
    values were tied (no publication dates, one story each, small corpus):
    q1 = q2 = the tied value, so a batch of two undated documents came out as
    "emerging innovation" across the board. Now:

    * no variation at all -> "chưa xác định" (the corpus cannot rank emergence);
    * a value tied with the corpus MINIMUM is never "cao" or "trung bình";
    * otherwise the usual terciles.
    """
    v = np.asarray(pct, dtype=float)
    if len(v) == 0:
        return []
    vmin, vmax = float(np.min(v)), float(np.max(v))
    if vmax - vmin < 1e-9:
        return [EMERGENCE_UNDETERMINED] * len(v)
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3]) if len(v) >= 3 else (vmin, vmax)
    out = []
    for x in v:
        above_min = x > vmin + 1e-9
        out.append("cao" if (x >= q2 and above_min) else
                   "trung bình" if (x >= q1 and above_min) else "thấp")
    return out


def story_novelty_map(texts: Sequence[str], cid: np.ndarray,
                      emb_model: Optional[Embedder]) -> Dict[int, float]:
    """Novelty ở cấp CÂU CHUYỆN, không phải cấp document.

    Nếu tính theo document, 25 bản đăng lại của cùng một bài sẽ là 25 láng
    giềng gần nhau → novelty bị kéo xuống 0 một cách giả tạo. Lấy một đại
    diện mỗi cụm rồi mới tính kNN.
    """
    if emb_model is None:
        return {}
    reps: Dict[int, int] = {}
    for i, c in enumerate(cid):
        reps.setdefault(int(c), i)
    idx = list(reps.values())
    if len(idx) < 3:
        return {int(c): 0.5 for c in reps}
    enc = getattr(emb_model, "encode_matrix", emb_model.encode)
    emb = enc([texts[i] for i in idx])
    raw = knn_mean_cosine_distance(emb, min(KNN + 1, len(idx)))
    pr = pct_rank(raw)
    return {c: float(pr[j]) for j, c in enumerate(reps.keys())}


def knn_mean_cosine_distance(emb, k: int, block: int = 512) -> np.ndarray:
    """Mean cosine distance to the k-1 nearest OTHER rows (self dropped), in row blocks.

    Same values as ``NearestNeighbors(n_neighbors=k, metric="cosine")`` followed by
    ``dist[:, 1:].mean(1)``, but memory is O(block x n) instead of O(n x n): the brute-force
    sklearn call built the full similarity matrix and was killed (out of memory) at
    ~11,500 texts on an 8 GB machine (Starfarm 1.9.3). Accepts dense or sparse rows.
    """
    import scipy.sparse as sp
    if sp.issparse(emb):
        from sklearn.preprocessing import normalize
        x = normalize(sp.csr_matrix(emb, dtype=np.float32), norm="l2")
    else:
        x = np.asarray(emb, dtype=np.float32)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    n = x.shape[0]
    k = max(1, min(int(k), n))
    out = np.zeros(n, dtype=np.float64)
    xt = x.T.tocsc() if sp.issparse(x) else x.T
    for s in range(0, n, block):
        sim = x[s:s + block] @ xt
        sim = sim.toarray() if sp.issparse(sim) else np.asarray(sim)
        d = np.clip(1.0 - sim.astype(np.float64), 0.0, 2.0)
        part = np.partition(d, k - 1, axis=1)[:, :k] if k < n else d
        part.sort(axis=1)
        out[s:s + block] = part[:, 1:].mean(axis=1) if k > 1 else 0.0
    return out


# =====================================================================
# 10. PHÂN LOẠI TÍN HIỆU — MA TRẬN Adoption × Emergence
# ---------------------------------------------------------------------
# Đây là điểm 9 & 10 trong nhận xét của bạn, hiện thực hoá: burst KHÔNG
# cộng vào "điểm đổi mới". Một practice bùng nổ 500% không làm nó "đổi mới
# hơn" — nó chỉ nói SOMETHING IS CHANGING. Hai câu hỏi khác nhau → hai
# trục khác nhau → một ô trong ma trận, không phải một con số.
# =====================================================================

MATRIX = {
    (A_NEGATED, "thấp"): "không áp dụng / thất bại",
    (A_NEGATED, "cao"): "rào cản đáng chú ý (từ chối dù đang nổi)",
    (A_MENTION, "thấp"): "thảo luận / nhiễu",
    (A_MENTION, "cao"): "tín hiệu yếu (weak signal)",
    (A_PLANNED, "thấp"): "kế hoạch thường lệ",
    (A_PLANNED, "cao"): "tín hiệu yếu — ý định đang tăng",
    (A_PILOT, "thấp"): "thử nghiệm lẻ tẻ",
    (A_PILOT, "cao"): "ĐỔI MỚI ĐANG NỔI (emerging innovation)",
    (A_IMPL, "thấp"): "đổi mới đã ổn định (established)",
    (A_IMPL, "cao"): "ĐỔI MỚI MỚI ĐƯỢC ÁP DỤNG (emerging adopted)",
    (A_SCALED, "thấp"): "thực hành phổ biến (mainstream)",
    (A_SCALED, "cao"): "ĐANG LAN TOẢ NHANH (rapidly diffusing)",
}


def classify(adoption: int, emergence_class: str) -> str:
    if emergence_class == EMERGENCE_UNDETERMINED:
        # No basis to call it "emerging" or "established": say only what the text says.
        return f"{ADOPTION_NAME.get(int(adoption), '?')} — chưa xác định độ nổi"
    key = "cao" if emergence_class == "cao" else "thấp"
    return MATRIX.get((int(adoption), key), "?")


# =====================================================================
# 11. XẾP HẠNG — HAI BẢNG, KHÔNG PHẢI MỘT ĐIỂM
# ---------------------------------------------------------------------
# VERIFY  : "đâu là đổi mới đã triển khai, có bằng chứng?"  (thế mạnh v2)
# DISCOVER: "đâu là thứ đang nổi mà tôi chưa biết?"          (thế mạnh v5)
# Hai mục tiêu khác nhau thì KHÔNG THỂ tối ưu bằng cùng một thứ tự. Ép
# chúng vào một final_score chính là nguồn gốc của 31 tham số ở v5.
# =====================================================================

VERIFY_KEYS = ["adoption", "evidence", "magnitude", "completeness", "emergence_pct"]
DISCOVER_KEYS = ["emergence_pct", "adoption", "evidence", "magnitude"]
FEATURES = ["adoption", "evidence", "magnitude", "who_where", "has_problem",
            "pct_novelty", "pct_growth", "pct_corrob", "pct_recency",
            "practice_open", "practice_sem"]

TEMPLATE_SLOTS = ("actor_or_place", "problem", "practice", "adoption", "result")


# ---- v3.3: signal levels -------------------------------------------------
# A deterministic lookup from two existing axes (adoption stage, evidence tier).
# No weights, no score, no cut-off tuned on data. Emergence is deliberately NOT
# part of it: how solid a signal is and how new/fast-growing it is are different
# questions. The wording says "adopted", not "verified": VERIFY membership is
# decided separately by the adoption gate and by practice_src (semantic-only
# candidates are never VERIFY, whatever their level).
SIGNAL_LEVELS: Dict[int, str] = {
    4: "Adopted, quantified outcome",
    3: "Adopted, or piloted with quantified outcome",
    2: "Pilot",
    1: "Intent / watch",
    0: "Not adopted",
}
SIGNAL_LEVEL_RULE = (
    "L4: implemented/scaled and evidence tier >= 2 | "
    "L3: implemented/scaled with tier 0-1, or pilot with tier >= 2 | "
    "L2: pilot with tier < 2 | L1: planned, recommended or mention only | "
    "L0: negated or discontinued")


def signal_level(adoption: int, evidence: int) -> int:
    a, e = int(adoption), int(evidence)
    if a < 0:
        return 0
    if a <= 1:
        return 1
    if a == 2:
        return 3 if e >= 2 else 2
    return 4 if e >= 2 else 3


def add_template_scores(df: pd.DataFrame, gate: int = 2) -> pd.DataFrame:
    """Add transparent, parameter-free template and balanced scores.

    template_score is the percentage of five observable slots: Actor/Place,
    Problem, Practice, Adoption and Result/Evidence. signal_score_raw is the
    median of template coverage, adoption ladder, evidence tier and emergence
    rank. Neither score is a probability or an extraction threshold.

    v3.3: the median may drop any one axis, including adoption, so a practice
    that was explicitly rejected could outscore a real pilot (e.g. 75 vs 63).
    For stages BELOW the adoption gate, signal_score is therefore capped at the
    adoption axis itself ((adoption + 1) / 5: negated 0, mention 20, planned 40).
    That is the ladder's own value, not a tuned number. signal_score_raw keeps
    the uncapped median, and score_capped marks rows where the cap applied.
    Also adds signal_level (0-4, see SIGNAL_LEVELS).
    """
    d = df.copy()
    if d.empty:
        return d
    zero = pd.Series(0, index=d.index)
    blank = pd.Series("", index=d.index, dtype=object)
    d["tpl_actor_or_place"] = d.get("who_where", zero).fillna(0).astype(int).clip(0, 1)
    d["tpl_problem"] = d.get("has_problem", zero).fillna(0).astype(int).clip(0, 1)
    d["tpl_practice"] = d.get("practice", blank).fillna("").astype(str).str.strip().ne("").astype(int)
    cue = d.get("implemented_cue", blank).fillna("").astype(str).str.strip()
    d["tpl_adoption"] = cue.ne("").astype(int)
    d["tpl_result"] = d.get("evidence", zero).fillna(0).astype(float).gt(0).astype(int)
    slot_cols = [f"tpl_{s}" for s in TEMPLATE_SLOTS]
    d["template_score"] = (100.0 * d[slot_cols].mean(axis=1)).round(1)
    adoption_axis = ((d.get("adoption", zero).fillna(0).astype(float) + 1.0) / 5.0).clip(0, 1)
    evidence_axis = (d.get("evidence", zero).fillna(0).astype(float) / 3.0).clip(0, 1)
    emergence_axis = d.get("emergence_pct", pd.Series(0.5, index=d.index)).fillna(0.5).astype(float).clip(0, 1)
    axes = np.column_stack([d["template_score"].to_numpy() / 100.0,
                            adoption_axis.to_numpy(), evidence_axis.to_numpy(),
                            emergence_axis.to_numpy()])
    raw = 100.0 * np.median(axes, axis=1)
    ceiling = 100.0 * adoption_axis.to_numpy()
    below_gate = d.get("adoption", zero).fillna(0).astype(float).to_numpy() < gate
    d["signal_score_raw"] = raw.round(1)
    d["signal_score"] = np.where(below_gate, np.minimum(raw, ceiling), raw).round(1)
    d["score_capped"] = (below_gate & (raw > ceiling)).astype(int)
    d["signal_level"] = [signal_level(a, e) for a, e in
                         zip(d.get("adoption", zero).fillna(0), d.get("evidence", zero).fillna(0))]
    d["signal_level_name"] = d["signal_level"].map(SIGNAL_LEVELS)
    return d


def template_explanation(r: pd.Series) -> str:
    labels = {"actor_or_place": "Actor/Place", "problem": "Problem",
              "practice": "Practice", "adoption": "Adoption",
              "result": "Result/Evidence"}
    present = [labels[s] for s in TEMPLATE_SLOTS if int(r.get(f"tpl_{s}", 0)) == 1]
    missing = [labels[s] for s in TEMPLATE_SLOTS if int(r.get(f"tpl_{s}", 0)) == 0]
    return (f"Khớp {len(present)}/5 ô: {', '.join(present) or 'không có'}. "
            f"Thiếu: {', '.join(missing) if missing else 'không thiếu ô nào'}.")


def decision_explanation(r: pd.Series, min_adoption: int = 2) -> str:
    """Human-readable audit trail for the VERIFY/DISCOVER decision."""
    adoption = int(r.get("adoption", 0))
    if r.get("practice_src") == "sem":
        return "Semantic phrase is a discovery candidate; practice identity requires human confirmation."
    if adoption < 0:
        return "Không VERIFY: câu mang dấu hiệu phủ định hoặc từ bỏ practice."
    if adoption == 0:
        return "Chỉ đề cập practice; chưa có cụm từ cho thấy đã triển khai."
    if adoption == 1:
        return "Pre-adoption: mới là kế hoạch, khuyến nghị hoặc giả định."
    if adoption < min_adoption:
        return f"Có adoption nhưng chưa đạt ngưỡng VERIFY ({min_adoption})."
    evidence = int(r.get("evidence", 0))
    ev = {0: "chưa nêu kết quả", 1: "kết quả định tính",
          2: "kết quả định lượng", 3: "kết quả có mốc so sánh/đối chứng"}.get(evidence, "")
    return f"Được VERIFY: Practice gắn với {r.get('adoption_name', 'adoption thực')}; {ev}."


def rank_lexicographic(df: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    d = df.copy()
    d["completeness"] = d.get("who_where", 0) + d.get("has_problem", 0)
    d["_pen"] = ((d["practice_src"] != "lex").astype(int)
                 if "practice_src" in d.columns else 0)
    for c in keys:
        if c not in d.columns:
            d[c] = 0.0
    return (d.sort_values(list(keys) + ["_pen"],
                          ascending=[False] * len(keys) + [True])
            .drop(columns=["_pen"]).reset_index(drop=True))


def rank_learned(df: pd.DataFrame, labels: pd.Series) -> Tuple[pd.DataFrame, Dict]:
    """Chỉ dùng khi CÓ NHÃN — và phải THẮNG baseline không-trọng-số.

    Đây là cách duy nhất trung thực để "tìm tham số": không phải dò cho ra
    kết quả đẹp, mà là ĐO xem trọng số học được có dự báo nhãn của bạn tốt
    hơn thứ tự từ điển hay không. Nếu không thắng, giữ baseline và ghi vào
    bài báo rằng mô hình có trọng số không cải thiện gì.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score

    m = labels.isin([0, 1])
    X = df.loc[m, FEATURES].astype(float).values
    y = labels[m].astype(int).values
    if len(y) < 20 or len(set(y.tolist())) < 2:
        out = rank_lexicographic(df, VERIFY_KEYS)
        out["rank_method"] = "thứ tự từ điển (chưa đủ nhãn để học)"
        return out, {"status": "chưa đủ nhãn", "n": int(len(y))}

    if min(int((y == 1).sum()), int((y == 0).sum())) < 2:
        out = rank_lexicographic(df, VERIFY_KEYS)
        out["rank_method"] = "lexicographic (too few labels in one class)"
        return out, {"status": "chưa đủ nhãn", "n": int(len(y))}

    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=1000, class_weight="balanced"))
    k = max(2, min(5, int((y == 1).sum()), int((y == 0).sum())))
    oof = cross_val_predict(pipe, X, y,
                            cv=StratifiedKFold(k, shuffle=True, random_state=0),
                            method="predict_proba")[:, 1]
    pipe.fit(X, y)

    # baseline không-trọng-số: giữ id trước khi hàm xếp hạng reset index
    labelled = df.loc[m].copy()
    labelled["_row_id"] = labelled.index
    base_rank = rank_lexicographic(labelled, VERIFY_KEYS)
    pos = {int(row_id): rank for rank, row_id in enumerate(base_rank["_row_id"])}
    base_score = np.array([-pos[int(i)] for i in labelled.index], dtype=float)
    try:
        auc_learn = roc_auc_score(y, oof)
        auc_base = roc_auc_score(y, base_score)
    except ValueError:
        auc_learn = auc_base = float("nan")

    if not np.isfinite(auc_learn) or not np.isfinite(auc_base) or auc_learn <= auc_base:
        out = rank_lexicographic(df, VERIFY_KEYS)
        out["rank_method"] = "thứ tự từ điển (mô hình học không thắng baseline)"
        return out, {"status": "giữ baseline", "n": int(len(y)),
                     "auc_learned": auc_learn, "auc_baseline": auc_base,
                     "oof": oof, "y": y}

    out = df.copy()
    out["score"] = pipe.predict_proba(
        out[FEATURES].astype(float).values)[:, 1].round(3)
    out = out.sort_values("score", ascending=False).reset_index(drop=True)
    out["rank_method"] = f"học từ {len(y)} nhãn"
    return out, {"status": "đã học", "n": int(len(y)),
                 "weights": {f: round(float(c), 2)
                             for f, c in zip(FEATURES, pipe[-1].coef_[0])},
                 "auc_learned": auc_learn, "auc_baseline": auc_base,
                 "oof": oof, "y": y}


def dedupe_ranking(df: pd.DataFrame) -> pd.DataFrame:
    """Giữ 1 dòng cho mỗi (câu chuyện, practice) — dòng xếp hạng cao nhất."""
    if df.empty:
        return df.assign(n_ban_sao=pd.Series(dtype=int))
    d = df.copy()
    d["_ord"] = np.arange(len(d))
    d["_pk"] = d["practice"].astype(str).str.lower()
    keys = ["dup_cluster", "_pk"]
    keep = d.groupby(keys)["_ord"].min().values
    sizes = d.groupby(keys)["doc"].nunique()
    out = d[d["_ord"].isin(keep)].copy()
    out["n_ban_sao"] = [int(sizes[(c, k)]) for c, k in zip(out["dup_cluster"], out["_pk"])]
    return (out.sort_values("_ord").drop(columns=["_ord", "_pk"])
            .reset_index(drop=True))


# =====================================================================
# 12. PHÂN TÍCH ĐỘ NHẠY — CÔNG CỤ TRẢ LỜI "WHY 0.18?"
# ---------------------------------------------------------------------
# Ý tưởng: nếu bạn KHÔNG BIẾT trọng số đúng, đừng đoán một bộ — hãy rút
# NGẪU NHIÊN hàng trăm bộ và xem kết luận có đổi không.
#
#   Jaccard@K cao  ⇒ top-K không phụ thuộc trọng số. Viết thẳng vào bài:
#                    "top-50 ổn định 0.87 (SD 0.04) qua 200 bộ trọng số
#                     Dirichlet ngẫu nhiên" — reviewer hết đường hỏi.
#   Jaccard@K thấp ⇒ tham số đó THẬT SỰ quyết định. Lúc này mới đáng bỏ
#                    công gán nhãn, và gán ĐÚNG VÀO những dòng bị đảo hạng.
# =====================================================================

def sensitivity(df: pd.DataFrame, n_draws: int = 200, k: int = 50,
                seed: int = 42) -> str:
    keys = ["adoption", "evidence", "magnitude", "completeness",
            "pct_novelty", "pct_growth", "pct_corrob", "pct_recency"]
    d = df.copy()
    d["completeness"] = d["who_where"] + d["has_problem"]
    for c in keys:
        if c not in d.columns:
            d[c] = 0.0
    Z = d[keys].astype(float).values
    Z = (Z - Z.min(axis=0)) / np.maximum(Z.max(axis=0) - Z.min(axis=0), 1e-9)
    n = len(d)
    # k phải NHỎ HƠN pool: nếu k = toàn bộ pool thì Jaccard luôn = 1.0 một cách
    # vô nghĩa và bạn sẽ tin nhầm rằng kết quả ổn định.
    k = max(3, min(k, n // 2))
    if n < 8:
        return ("Quá ít ứng viên để phân tích độ nhạy (cần ≥ 8, đang có "
                f"{n}). Chạy trên corpus thật.")

    uid = d["_uid"].values if "_uid" in d.columns else np.arange(n)

    rng = np.random.default_rng(seed)
    jac, taus = [], []
    ref_order = np.argsort(-(Z @ np.full(len(keys), 1.0 / len(keys))))
    for _ in range(n_draws):
        w = rng.dirichlet(np.ones(len(keys)))
        s = Z @ w
        order = np.argsort(-s)
        top = set(uid[order[:k]].tolist())
        base = set(uid[ref_order[:k]].tolist())
        jac.append(len(top & base) / len(top | base))
        taus.append(_kendall(ref_order[:200], order[:200]))
    jac, taus = np.array(jac), np.array([t for t in taus if t == t])

    L = ["=" * 68, f"PHÂN TÍCH ĐỘ NHẠY THAM SỐ — {n_draws} bộ trọng số ngẫu nhiên",
         "=" * 68,
         f"  Trọng số rút từ Dirichlet(1) trên {len(keys)} đặc trưng: {', '.join(keys)}",
         f"  So sánh với bộ trọng số ĐỀU (mỗi đặc trưng {1/len(keys):.3f}).", "",
         f"  Jaccard@{k}  = {jac.mean():.3f}  (SD {jac.std():.3f}, "
         f"min {jac.min():.3f})",
         f"  Kendall tau  = {taus.mean():.3f}  (SD {taus.std():.3f})" if len(taus)
         else "  Kendall tau  = n/a", ""]
    if jac.mean() >= 0.80:
        L += ["  → KẾT LUẬN: top-K KHÔNG phụ thuộc trọng số. Bạn không cần đi",
              "    tìm 'tham số đúng' — không tồn tại câu hỏi đó ở đây. Ghi con",
              "    số trên vào phần Methodology và dùng bảng xếp hạng từ điển."]
    elif jac.mean() >= 0.60:
        L += ["  → KẾT LUẬN: phụ thuộc VỪA PHẢI. Dùng thứ tự từ điển làm kết quả",
              "    chính, và báo cáo khoảng dao động này như một giới hạn."]
    else:
        L += ["  → KẾT LUẬN: kết quả PHỤ THUỘC MẠNH vào trọng số. Đây là lúc",
              "    (và là lúc DUY NHẤT) bạn cần gán nhãn để HỌC trọng số:",
              "        python agri_signal_miner.py --input ... --labels ...",
              "    Đừng chọn tay một bộ trọng số cho 'đẹp kết quả'."]
    L.append("")
    L.append("  Ảnh hưởng riêng của từng đặc trưng (tương quan trọng số ↔ hạng):")
    for j, key in enumerate(keys):
        ws, hs = [], []
        for _ in range(60):
            w = rng.dirichlet(np.ones(len(keys)))
            s = Z @ w
            ws.append(w[j])
            hs.append(len(set(uid[np.argsort(-s)[:k]]) & set(uid[ref_order[:k]])))
        r = (float(np.corrcoef(ws, hs)[0, 1])
             if np.std(ws) > 0 and np.std(hs) > 0 else 0.0)
        if r != r:                       # NaN (top-K không đổi chút nào)
            r = 0.0
        L.append(f"    {key:16s} |r| = {abs(r):.2f} {'█' * int(abs(r) * 20)}")
    L.append("  (|r| lớn = đặc trưng này thực sự lay chuyển top-K → đáng gán nhãn)")
    return "\n".join(L)


def _kendall(a: np.ndarray, b: np.ndarray) -> float:
    try:
        from scipy.stats import kendalltau
        pa = {v: i for i, v in enumerate(a)}
        common = [v for v in b if v in pa]
        if len(common) < 3:
            return float("nan")
        return float(kendalltau([pa[v] for v in common],
                                list(range(len(common)))).correlation)
    except Exception:
        return float("nan")


# =====================================================================
# 13. LẤY MẪU GÁN NHÃN — PHÂN TẦNG THEO Ô CỦA MA TRẬN
# ---------------------------------------------------------------------
# v5 chỉ gán nhãn top-ranked → precision đo được CHỆCH LÊN. v2 đã đúng khi
# lấy cả dòng bị chặn. ASM đi xa hơn: lấy mẫu theo TỪNG Ô, nên bạn đo được
# precision RIÊNG cho "emerging innovation" và RIÊNG cho "thảo luận/nhiễu"
# — tức là đo được cả hai loại lỗi, ở đúng nơi chúng xảy ra.
# =====================================================================

def sample_for_labeling(all_rows: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cells = [c for c, g in all_rows.groupby("signal_class") if len(g)]
    if not cells:
        return all_rows.head(0)
    per = max(3, n // max(len(cells), 1))
    parts = []
    for c in cells:
        g = all_rows[all_rows["signal_class"] == c]
        take = min(per, len(g))
        idx = rng.choice(len(g), take, replace=False)
        s = g.iloc[idx].copy()
        s["stratum"] = c
        parts.append(s)
    out = pd.concat(parts, ignore_index=True)
    if len(out) > n:
        out = out.sample(n, random_state=seed)
    out = out.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out["label"] = ""
    cols = ["label", "stratum", "signal_class", "marked", "practice",
            "adoption_name", "modality", "evidence", "evidence_span",
            "magnitude", "emergence_pct", "practice_src", "doc"]
    return out[[c for c in cols if c in out.columns]]


def _wilson(k: int, n: int) -> Tuple[float, float, float]:
    if n == 0:
        return 0.0, 0.0, 1.0
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def precision_table(sample: pd.DataFrame) -> pd.DataFrame:
    """Precision theo từng ô tín hiệu + KTC Wilson 95%, từ file nhãn đã điền."""
    if sample is None or "label" not in sample.columns or "stratum" not in sample.columns:
        return pd.DataFrame()
    y = pd.to_numeric(sample["label"], errors="coerce")
    lab = sample.assign(y=y)[y.isin([0, 1])]
    rows = []
    for c, g in lab.groupby("stratum"):
        k, m = int(g["y"].sum()), len(g)
        p_, lo, hi = _wilson(k, m)
        rows.append({"ô tín hiệu": c, "đúng": k, "tổng": m,
                     "precision": round(p_, 3), "KTC 95% thấp": round(lo, 3),
                     "KTC 95% cao": round(hi, 3)})
    return pd.DataFrame(rows).sort_values("tổng", ascending=False).reset_index(drop=True)


def validate(sample: pd.DataFrame, info: Optional[Dict] = None) -> str:
    L = ["=" * 68, "BẰNG CHỨNG HIỆU QUẢ (không phải khẳng định)", "=" * 68]
    lab = sample[sample["label"].astype(str).isin(["0", "1", "0.0", "1.0"])].copy()
    if len(lab) < 20:
        return "\n".join(L + [f"\nCHƯA CÓ BẰNG CHỨNG. Mới {len(lab)} nhãn, cần ≥ 20.",
                              "Điền cột 'label' (1 = đổi mới thật, 0 = không) rồi",
                              "chạy lại với --labels asm_to_label.xlsx"])
    lab["y"] = lab["label"].astype(float).astype(int)
    L.append("\nĐỘ CHÍNH XÁC THEO TỪNG Ô CỦA MA TRẬN:")
    L.append(f"  {'ô tín hiệu':42s} {'đúng/tổng':>10s}  {'precision':>10s}  KTC 95%")
    for c, g in lab.groupby("stratum"):
        k, m = int(g["y"].sum()), len(g)
        p, lo, hi = _wilson(k, m)
        L.append(f"  {str(c)[:42]:42s} {k:>4d}/{m:<5d}  {p:>9.0%}  "
                 f"[{lo:.0%} – {hi:.0%}]")
    low = lab[lab["stratum"].astype(str).str.contains("nhiễu|kế hoạch|chỉ nhắc",
                                                      na=False)]
    if len(low):
        k, m = int(low["y"].sum()), len(low)
        p, lo, hi = _wilson(k, m)
        L += ["", "TỈ LỆ BỎ SÓT (dòng ở ô 'nhiễu/kế hoạch' hoá ra là đổi mới thật):",
              f"  {k}/{m} = {p:.0%}   KTC 95% [{lo:.0%} – {hi:.0%}]",
              "  → tỉ lệ này cao nghĩa là LUẬT hạ bậc đang quá gắt, sửa MODALITY."]
    if info and info.get("status") == "đã học":
        al, ab = info.get("auc_learned"), info.get("auc_baseline")
        L += ["", "TRỌNG SỐ HỌC ĐƯỢC CÓ ĐÁNG KHÔNG?",
              f"  AUC mô hình học (cross-validation) = {al:.2f}",
              f"  AUC baseline thứ tự từ điển        = {ab:.2f}"]
        if al == al and ab == ab:
            L.append("  → " + ("mô hình học THẮNG baseline, hãy dùng nó."
                               if al > ab + 0.03 else
                               "KHÔNG thắng baseline. Giữ thứ tự từ điển và ghi rõ "
                               "trong bài báo — đây là kết quả có giá trị."))
        L.append("")
        L.append("  Trọng số (do dữ liệu quyết định, không phải tác giả):")
        for f, w in sorted(info["weights"].items(), key=lambda kv: -abs(kv[1])):
            L.append(f"    {f:16s} {w:+.2f} {'█' * int(min(abs(w), 3) * 8)}")
        L.append("    → đặc trưng nào ≈ 0 thì BỎ, đừng giữ cho đẹp kiến trúc.")
    return "\n".join(L)


# =====================================================================
# 14. PIPELINE CHÍNH
# =====================================================================

def verdict(r: pd.Series) -> str:
    ev = {3: "kết quả CÓ MỐC SO SÁNH", 2: "có số liệu kết quả",
          1: "chỉ mô tả định tính", 0: "không nêu kết quả"}[int(r["evidence"])]
    who = "rõ ai/ở đâu" if r["who_where"] else "KHÔNG rõ ai/ở đâu"
    prob = f", giải quyết {r['problem']}" if r["has_problem"] else ""
    mag = f", mức tác động ~{r['magnitude']:.0%}" if r["magnitude"] > 0 else ""
    src = {"open": " [tên tự phát hiện — cần kiểm tra]",
           "sem": f" [SEMANTIC đoán, sim={r.get('sem_sim', 0)} — cần kiểm tra]"
           }.get(r["practice_src"], "")
    ana = " [cụm triển khai ở câu kế tiếp]" if r.get("via_anaphora") else ""
    dup = (f" · {int(r['n_ban_sao'])} báo đăng lại"
           if r.get("n_ban_sao", 1) > 1 else "")
    em = f" · độ nổi {r['emergence_pct']:.0%}" if pd.notna(r.get("emergence_pct")) else ""
    return (f"“{r['practice']}”{src} — {r['adoption_name'].upper()}, {ev}, "
            f"{who}{prob}{mag}{ana}{em}{dup}")


_RE_SLASH_DATE = re.compile(r"^\s*(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})")


def parse_dates(col: pd.Series) -> pd.Series:
    """Publication dates, day-first when the column says so (Starfarm 1.9.3).

    ``pd.to_datetime`` reads "01/02/2024" as 2 January (month first). Vietnamese and most
    non-US sources write day first, so 1 February became 2 January and every date with a
    day <= 12 moved to another month. Rule: if any d/m/y value has a first field > 12 and
    none has a second field > 12, the whole column is day-first. ISO dates are unaffected.
    """
    s = col.astype("string")
    parts = s.str.extract(_RE_SLASH_DATE)
    a = pd.to_numeric(parts[0], errors="coerce")
    b = pd.to_numeric(parts[1], errors="coerce")
    dayfirst = bool((a > 12).any() and not (b > 12).any())
    try:
        return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst, format="mixed")
    except (TypeError, ValueError):
        return pd.to_datetime(s, errors="coerce", dayfirst=dayfirst)


def mine(df: pd.DataFrame, text_col: str, st: Optional[Settings] = None,
         labels: Optional[pd.DataFrame] = None, date_col: Optional[str] = None,
         src_col: Optional[str] = None, log=print,
         embedder: Optional["Embedder"] = None,
         lexicon_extra: Optional[Dict[str, List[str]]] = None):
    st = st or Settings()
    lex = {k: list(v) for k, v in LEXICON.items()}
    if st.lexicon_path and os.path.exists(st.lexicon_path):
        with open(st.lexicon_path, encoding="utf-8") as f:
            for k, v in json.load(f).items():
                lex[k] = list(dict.fromkeys(lex.get(k, []) + list(v)))
    if lexicon_extra:
        for k, v in lexicon_extra.items():
            if k not in lex or not isinstance(v, list) or not all(isinstance(t, str) for t in v):
                raise ValueError(f"Invalid lexicon entry: {k!r}")
            lex[k] = list(dict.fromkeys(lex[k] + v))

    texts = [norm(x) for x in df[text_col].tolist()]
    cid = dedup_clusters(texts)
    periods: List[Optional[pd.Period]] = [None] * len(texts)
    if date_col and date_col in df.columns:
        dt = parse_dates(df[date_col])
        periods = [d.to_period("M") if pd.notna(d) else None for d in dt]
    sources = ([norm(x) for x in df[src_col].tolist()]
               if src_col and src_col in df.columns else [""] * len(texts))

    # Embedder TF-IDF phải fit lại theo corpus, nên chỉ tái dùng bản ST.
    if embedder is not None and embedder.is_dense:
        emb_model = embedder
    else:
        emb_model = Embedder(st.use_st, log=log, model_name=st.embed_model)
    emb_model.ensure_fit(texts)
    hits = discover(texts, lex, st, emb_model, log=log)
    info: Dict[str, Any] = {"so_dong": len(texts),
                            "so_cau_chuyen_doc_lap": int(len(np.unique(cid))),
                            "so_ung_vien": len(hits)}
    if not hits:
        e = pd.DataFrame()
        info["status"] = "không tìm thấy practice nào"
        return e, e, e, e, info

    rows = []
    for h in hits:
        s = h.sentence
        eg, espan = evidence_grade(s, lex)
        actor_span = next((t for t in lex["actor"] if pat(t).search(s)), "")
        place_span = next((t for t in lex["place"] if pat(t).search(s)), "")
        who = bool(actor_span)
        where = bool(place_span)
        prob = next((t for t in lex["problem"] if pat(t).search(s)), "")
        result_word = next((t for t in lex["result_word"] if pat(t).search(s)), "")
        exact_number = espan.split(" + ")[0] if eg >= 2 else ""
        result_span = " | ".join(dict.fromkeys(x for x in (result_word, exact_number) if x))
        rows.append({
            "doc": h.doc, "sent_i": h.sent_i, "dup_cluster": int(cid[h.doc]),
            "period": periods[h.doc], "source": sources[h.doc],
            "practice": h.practice, "practice_src": h.practice_src,
            "sem_sim": h.sem_sim,
            "practice_open": int(h.practice_src == "open"),
            "practice_sem": int(h.practice_src == "sem"),
            "adoption": h.adoption, "adoption_name": ADOPTION_NAME[h.adoption],
            "modality": h.modality, "implemented_cue": h.cue,
            "cue_distance": h.distance, "via_anaphora": int(h.via_anaphora),
            "evidence": eg, "evidence_span": espan, "magnitude": magnitude(s),
            "who_where": int(who or where), "actor_span": actor_span,
            "place_span": place_span, "problem": prob, "problem_span": prob,
            "result_span": result_span,
            "has_problem": int(bool(prob)), "sentence": s, "marked": h.marked,
        })
    feats = pd.DataFrame(rows)

    novmap = story_novelty_map(texts, cid, emb_model)
    emerge = emergence_table(feats, novmap, st)
    if len(emerge):
        cols = ["practice", "emergence_pct", "emergence_class", "pct_novelty",
                "pct_growth", "pct_corrob", "pct_recency", "so_cau_chuyen",
                "so_nguon", "growth_z", "lan_dau_thay", "canh_bao"]
        feats = feats.merge(emerge[cols], on="practice", how="left")
    for c in ["emergence_pct", "pct_novelty", "pct_growth", "pct_corrob",
              "pct_recency"]:
        if c not in feats.columns:
            feats[c] = 0.5
        feats[c] = feats[c].fillna(0.5)
    if "emergence_class" not in feats.columns:      # vd: mọi ứng viên đều bị phủ định
        feats["emergence_class"] = "thấp"
    feats["emergence_class"] = feats["emergence_class"].fillna("thấp")
    feats["signal_class"] = [classify(a, e) for a, e in
                             zip(feats["adoption"], feats["emergence_class"])]
    feats = add_template_scores(feats, gate=st.min_adoption)
    # A high-similarity n-gram is not itself a verified agricultural practice.
    # Keep semantic-only phrases visible in DISCOVER for human review, not VERIFY.
    feats["verify_eligible"] = ((feats["adoption"] >= st.min_adoption) &
                                (feats["practice_src"] != "sem")).astype(int)
    feats["template_explanation"] = [template_explanation(r) for _, r in feats.iterrows()]
    feats["score_band"] = pd.cut(feats["signal_score"], [-0.1, 49.999, 74.999, 100.0],
                                 labels=["thấp", "trung bình", "cao"]).astype(str)
    feats["decision_explanation"] = [decision_explanation(r, st.min_adoption)
                                      for _, r in feats.iterrows()]
    feats["_uid"] = np.arange(len(feats))

    confirmed = feats[feats["verify_eligible"] == 1].copy()
    weak = feats[feats["verify_eligible"] == 0].copy()

    if labels is not None and len(labels) and "label" in labels.columns:
        on = ["doc", "practice"] if "practice" in labels.columns else ["doc"]
        lab = labels[on + ["label"]].dropna().drop_duplicates(on)
        lab = lab[pd.to_numeric(lab["label"], errors="coerce").isin([0, 1])].copy()
        lab["label"] = pd.to_numeric(lab["label"]).astype(int)
        lab["doc"] = pd.to_numeric(lab["doc"], errors="coerce")
        lab = lab.dropna(subset=["doc"]).astype({"doc": int})
        merged = confirmed.merge(lab, on=on, how="left")
        verify, learn = rank_learned(merged, merged["label"])
    else:
        verify = rank_lexicographic(confirmed, VERIFY_KEYS)
        verify["rank_method"] = "thứ tự từ điển (0 trọng số)"
        learn = {"status": "chưa có nhãn"}

    verify = dedupe_ranking(verify).head(st.top_n).reset_index(drop=True)
    verify.insert(0, "hang", np.arange(1, len(verify) + 1))
    verify["ket_luan"] = [verdict(r) for _, r in verify.iterrows()]

    disc_pool = feats[feats["adoption"] >= A_MENTION].copy()
    discover_tbl = dedupe_ranking(
        rank_lexicographic(disc_pool, DISCOVER_KEYS)).head(st.top_n).reset_index(drop=True)
    discover_tbl.insert(0, "hang", np.arange(1, len(discover_tbl) + 1))
    discover_tbl["ket_luan"] = [verdict(r) for _, r in discover_tbl.iterrows()]

    sample = sample_for_labeling(dedupe_ranking(feats), st.label_sample, st.seed)

    info.update({
        "phan_bo_bac_trien_khai": feats["adoption_name"].value_counts().to_dict(),
        "phan_bo_o_tin_hieu": feats["signal_class"].value_counts().to_dict(),
        "nguon_practice": feats["practice_src"].value_counts().to_dict(),
        f"qua_nguong_min_adoption_{st.min_adoption}": int(len(confirmed)),
        "duoi_nguong": int(len(weak)),
        "embedder": emb_model.description,
        "hoc_tu_nhan": learn.get("status"),
    })
    if "weights" in learn:
        info["trong_so_hoc_duoc"] = learn["weights"]
    return verify, discover_tbl, emerge, sample, {**info, "_learn": learn,
                                                  "_feats": feats}


# =====================================================================
# 15. XUẤT EXCEL
# =====================================================================

def export(verify, discover_tbl, emerge, sample, info, out_dir: str = ".",
           label_name: str = "asm_to_label.xlsx") -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    p1 = os.path.join(out_dir, "asm_signals.xlsx")
    p2 = os.path.join(out_dir, label_name)
    cols = ["hang", "ket_luan", "signal_class", "marked", "practice",
            "template_score", "signal_score", "template_explanation",
            "tpl_actor_or_place", "tpl_problem", "tpl_practice", "tpl_adoption", "tpl_result",
            "actor_span", "place_span", "problem_span", "result_span",
            "score_band", "decision_explanation",
            "adoption", "adoption_name", "modality", "evidence", "evidence_span",
            "magnitude", "emergence_pct", "emergence_class", "pct_novelty",
            "pct_growth", "pct_corrob", "pct_recency", "who_where", "has_problem",
            "problem", "practice_src", "sem_sim", "implemented_cue",
            "cue_distance", "via_anaphora", "n_ban_sao", "score", "rank_method",
            "doc", "sentence"]
    v = verify[[c for c in cols if c in verify.columns]]
    d = discover_tbl[[c for c in cols if c in discover_tbl.columns]]
    feats = info.get("_feats", pd.DataFrame())
    matrix = (feats.pivot_table(index="adoption_name", columns="emergence_class",
                                values="doc", aggfunc="count").fillna(0).astype(int)
              .reset_index() if len(feats) else pd.DataFrame())
    meta = {k: v2 for k, v2 in info.items() if not k.startswith("_")}
    with pd.ExcelWriter(p1, engine="openpyxl") as xw:
        v.to_excel(xw, sheet_name="1_VERIFY", index=False)
        d.to_excel(xw, sheet_name="2_DISCOVER", index=False)
        emerge.to_excel(xw, sheet_name="3_do_noi_practice", index=False)
        matrix.to_excel(xw, sheet_name="4_ma_tran", index=False)
        if len(feats):
            feats.drop(columns=["_uid"], errors="ignore").to_excel(
                xw, sheet_name="5_tat_ca_ung_vien", index=False)
        pd.DataFrame({"chi_so": list(meta.keys()),
                      "gia_tri": [json.dumps(x, ensure_ascii=False, default=str)
                                  for x in meta.values()]}
                     ).to_excel(xw, sheet_name="6_tong_quan", index=False)
        _style(xw, v, "1_VERIFY")
        _style(xw, d, "2_DISCOVER")
    sample.to_excel(p2, index=False)
    return [p1, p2]


def _style(xw, show: pd.DataFrame, sheet: str) -> None:
    try:
        from openpyxl.styles import PatternFill, Font, Alignment
        ws = xw.sheets[sheet]
        fills = {4: "B7E1CD", 3: "C6EFCE", 2: "FFEB9C", 1: "FFF2CC",
                 0: "F2F2F2", -1: "F4CCCC"}
        widths = {"ket_luan": 62, "marked": 88, "practice": 24, "sentence": 55,
                  "signal_class": 32, "adoption_name": 18}
        for i, c in enumerate(show.columns, start=1):
            cell = ws.cell(row=1, column=i)
            cell.font = Font(bold=True)
            ws.column_dimensions[cell.column_letter].width = widths.get(c, 12)
        if "adoption" in show.columns:
            acol = list(show.columns).index("adoption") + 1
            for r in range(2, len(show) + 2):
                g = ws.cell(row=r, column=acol).value
                f = PatternFill("solid", fgColor=fills.get(int(g or 0), "FFFFFF"))
                for c in range(1, len(show.columns) + 1):
                    ws.cell(row=r, column=c).fill = f
                    ws.cell(row=r, column=c).alignment = Alignment(
                        wrap_text=True, vertical="top")
        ws.freeze_panes = "C2"
    except Exception:
        pass


# =====================================================================
# 16. KIỂM THỬ
# =====================================================================

CASES: List[Tuple[int, str]] = [
    (1, "Ông Nguyễn Văn Ba, nông dân xã Vĩnh Lộc, tỉnh An Giang, đã áp dụng kỹ "
        "thuật tưới ngập khô xen kẽ trên 2,5 ha lúa từ vụ đông xuân 2023, giúp "
        "giảm 34% lượng nước bơm, năng suất đạt 7,2 tấn/ha, cao hơn 12% so với "
        "ruộng đối chứng."),
    (1, "Hợp tác xã Tân Phú ở Đồng Tháp đã chuyển sang mô hình tôm lúa để thích "
        "ứng với xâm nhập mặn, thu nhập của 42 hộ tăng từ 58 triệu lên 91 triệu "
        "đồng mỗi ha."),
    (1, "Nông dân Trà Vinh đã lắp đặt cảm biến độ mặn tại 18 điểm, diện tích lúa "
        "mất trắng giảm từ 120 ha xuống còn 9 ha trong vụ 2024."),
    (1, "Trang trại của anh Lê Minh tại Lâm Đồng đã đưa vào sử dụng nhà màng kết "
        "hợp tưới nhỏ giọt, sản lượng cà chua gấp 3 lần canh tác ngoài trời."),
    (1, "Anh Trần Văn Tú ở Bến Tre trồng dưa lưới trong nhà màng. Mô hình này đã "
        "được áp dụng từ năm 2022, cho lợi nhuận 450 triệu đồng mỗi năm, cao hơn "
        "gấp đôi so với trồng lúa."),
    # CA MỚI — v2 LOẠI NHẦM vì min_evidence=1; ASM phải GIỮ (điểm 8 của bạn)
    (1, "Hợp tác xã Bình Minh ở Hậu Giang đã bắt đầu sử dụng drone phun thuốc "
        "trên toàn bộ diện tích lúa của các thành viên từ đầu vụ này."),
    # CA MỚI — thí điểm thật, phải vào bậc 2 chứ không bị chặn
    (1, "Sở Nông nghiệp Cà Mau đang thí điểm mô hình nuôi tuần hoàn tại 12 hộ "
        "nuôi tôm ở huyện Đầm Dơi."),
    (0, "Sở Nông nghiệp Sóc Trăng cho biết sẽ triển khai mô hình tưới ngập khô "
        "xen kẽ trên 500 ha trong năm 2026."),
    (0, "Các chuyên gia khuyến nghị nông dân nên áp dụng IPM để giảm chi phí "
        "thuốc bảo vệ thực vật."),
    (0, "Nếu nông dân áp dụng quy trình 1 phải 5 giảm đồng bộ thì có thể giảm "
        "20% chi phí đầu vào."),
    (0, "Nhiều nông dân ở Bạc Liêu chưa áp dụng biofloc do chi phí đầu tư lớn."),
    (0, "Giá lúa tại Kiên Giang tuần này tăng 300 đồng/kg so với tuần trước, "
        "nông dân phấn khởi vì lợi nhuận tăng."),
    (0, "Lễ hội trái cây Nam Bộ thu hút 12.000 lượt khách tại Tiền Giang."),
    (0, "Hội thảo tại Cần Thơ giới thiệu nhiều công nghệ như cảm biến, IoT và "
        "drone trong nông nghiệp."),
    (0, "Tỉnh đã triển khai kế hoạch chuyển đổi số ngành nông nghiệp giai đoạn "
        "2021-2025 với nhiều nội dung quan trọng."),
]


# Hồi quy v2.1 — mỗi câu từng bị bản v2 đọc SAI bậc triển khai.
REGRESSION: List[Tuple[str, str, str]] = [
    ("HTX Mỹ Thành ở Cần Thơ đã áp dụng IPM nhằm giảm chi phí thuốc bảo vệ thực vật.",
     "IPM", "đã triển khai"),                       # v2: 'kế hoạch' (vì chữ 'nhằm')
    ("Nông dân An Giang đã sử dụng máy bay không người lái để phun thuốc trên 300 ha.",
     "máy bay không người lái", "đã triển khai"),   # v2: 'phủ định' (vì chữ 'không')
    ("Mô hình không chỉ giúp giảm chi phí mà còn được bà con Tiền Giang áp dụng tưới nhỏ giọt rộng rãi.",
     "tưới nhỏ giọt", "đã triển khai"),             # v2: 'phủ định'
    ("Nhà màng là xu hướng mới trong nông nghiệp. Tại Lâm Đồng, HTX Xuân Thọ đã lắp đặt nhà màng trên 5 ha.",
     "nhà màng", "đã triển khai"),                  # v2: 'chỉ nhắc tới' (dừng ở câu 1)
    ("Mô hình tưới nhỏ giọt ở Ninh Thuận chưa được nhân rộng vì thiếu vốn.",
     "tưới nhỏ giọt", "phủ định/từ bỏ"),
    ("Theo kế hoạch của tỉnh, HTX Hòa Bình đã áp dụng sạ cụm trên 80 ha.",
     "sạ cụm", "đã triển khai"),
    ("Ngành nông nghiệp đang triển khai tập huấn IPM cho nông dân Long An.",
     "IPM", "kế hoạch/khuyến nghị"),
    # v3.1 — STAR-FARM English cues introduced (then fixed) these:
    ("Since March, the cooperative has used solar-powered pumps to irrigate 80 hectares.",
     "solar-powered pump", "đã triển khai"),        # v3: plural "pumps" matched nothing
    ("The company plans to deploy soil moisture sensors across the region by 2027.",
     "soil moisture sensor", "kế hoạch/khuyến nghị"),  # v3: plural "sensors" matched nothing
    ("The workshop introduced digital advisory services, IoT sensors and drones to farmers in Kandal.",
     "IoT", "chỉ nhắc tới"),                        # v3: bare 'introduced' → false 'đã triển khai'
    ("NGO staff introduced drip irrigation kits to visiting farmers during the field day.",
     "drip irrigation", "chỉ nhắc tới"),             # v3: same false-positive pattern
    ("Farmers are encouraged to implement crop rotation to restore soil health.",
     "crop rotation", "kế hoạch/khuyến nghị"),       # v3: 'encourage' not read as a recommendation
    ("Officials urged farmers to adopt organic farming next season.",
     None, "kế hoạch/khuyến nghị"),                  # v3: 'urge' not read as a recommendation
    ("The pilot project team plans to introduce raised bed farming next quarter.",
     "raised bed farming", "chỉ nhắc tới"),          # v3: bare 'pilot' (the noun) misread as a cue
    ("By 2024, over 300 households in Kampot had installed solar water pumps.",
     "solar water pump", "đã triển khai"),           # v3: only 'installed on' existed, not bare 'installed'
]


def selftest(use_st: bool = True) -> int:
    print("=" * 68)
    print("KIỂM THỬ ASM v1 — mỗi ca là một lỗi cụ thể của v2 hoặc v5")
    print("=" * 68)
    dates = [f"2024-{(i % 12) + 1:02d}-15" for i in range(len(CASES))]
    df = pd.DataFrame({"Content": [t for _, t in CASES], "date": dates,
                       "Source": [f"bao{i%4}.vn" for i in range(len(CASES))]})
    gold = {i for i, (g, _) in enumerate(CASES) if g == 1}

    verify, disc, emerge, sample, info = mine(
        df, "Content", Settings(min_adoption=A_PILOT, use_st=use_st), date_col="date",
        src_col="Source")

    print(f"\n{info['so_dong']} dòng → {info['so_ung_vien']} ứng viên "
          f"({info['so_cau_chuyen_doc_lap']} câu chuyện độc lập) · "
          f"embedder = {info['embedder']}")
    print(f"bậc triển khai: {info['phan_bo_bac_trien_khai']}")
    print(f"nguồn practice: {info['nguon_practice']}\n")

    got = set(verify["doc"].tolist())
    feats = info["_feats"]
    lvl = (feats.assign(_p=feats["adoption"].map(_PRIORITY))
           .sort_values("_p").groupby("doc")["adoption_name"].last().to_dict())
    print(f"{'gold':>4} {'nhận':>5}  {'bậc triển khai':>22}  câu")
    print("-" * 108)
    for i, (g, t) in enumerate(CASES):
        flag = "✓" if i in got else "✗"
        err = "  ← SAI" if (i in got) != (i in gold) else ""
        print(f"{g:>4} {flag:>5}  {lvl.get(i,'không có practice'):>22}  "
              f"{t[:46]}...{err}")

    tp, fp, fn = len(got & gold), len(got - gold), len(gold - got)
    print(f"\nprecision = {tp}/{tp+fp} = {tp/max(tp+fp,1):.0%}    "
          f"recall = {tp}/{tp+fn} = {tp/max(tp+fn,1):.0%}")

    print("\n" + "-" * 68)
    print("BẢNG 1 — VERIFY (đổi mới đã triển khai, thứ tự từ điển):\n")
    for _, r in verify.head(8).iterrows():
        print(f"  {r['hang']}. {r['ket_luan']}")
    print("\nBẢNG 2 — DISCOVER (độ nổi trước, gồm cả bậc thấp):\n")
    for _, r in disc.head(5).iterrows():
        print(f"  {r['hang']}. [{r['signal_class']}] {r['practice']} "
              f"· độ nổi {r['emergence_pct']:.0%}")
    print("\nMA TRẬN Adoption × Emergence:")
    print(feats.pivot_table(index="adoption_name", columns="emergence_class",
                            values="doc", aggfunc="count").fillna(0).astype(int))
    print("\n" + sensitivity(feats, n_draws=100, k=8, seed=42))

    print("\n" + "-" * 68)
    print("HỒI QUY v2.1 — các câu bản v2 từng đọc sai:\n")
    rdf = pd.DataFrame({"Content": [t for t, _, _ in REGRESSION]})
    _, _, _, _, rinfo = mine(rdf, "Content", Settings(use_st=False, semantic_budget=0),
                             log=lambda *a: None)
    rf = rinfo["_feats"]
    reg_fail = 0
    for i, (t, prac, want) in enumerate(REGRESSION):
        doc_rows = rf[rf["doc"] == i]
        row = doc_rows if prac is None else doc_rows[doc_rows["practice"].str.lower() == prac.lower()]
        got_lvl = row["adoption_name"].iloc[0] if len(row) else "không thấy"
        good = got_lvl == want
        reg_fail += not good
        label = prac if prac is not None else "(any practice)"
        print(f"  {'✓' if good else '✗'} {label:24s} {got_lvl:22s} {t[:52]}...")

    ok = (fp == 0 and fn == 0 and reg_fail == 0)
    print("\n" + "-" * 68)
    print("ĐẠT ✓" if ok else f"CHƯA ĐẠT ✗ ({fp} báo nhầm, {fn} bỏ sót, "
                             f"{reg_fail} ca hồi quy sai)")
    print("\n⚠ TRUNG THỰC: bộ ca này do chính tôi viết nên KHÔNG phải bằng chứng")
    print("  hiệu quả trên dữ liệu của bạn. Bằng chứng thật chỉ có sau khi bạn")
    print("  gán nhãn asm_to_label.xlsx và chạy lại với --labels.")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Agri Innovation Signal Miner v1")
    ap.add_argument("--input")
    ap.add_argument("--text-col", default=None)
    ap.add_argument("--date-col", default=None)
    ap.add_argument("--source-col", default=None)
    ap.add_argument("--labels")
    ap.add_argument("--top-n", type=int, default=200)
    ap.add_argument("--label-sample", type=int, default=80)
    ap.add_argument("--recent-months", type=int, default=6)
    ap.add_argument("--semantic-budget", type=float, default=0.02)
    ap.add_argument("--min-adoption", type=int, default=2, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--no-st", action="store_true",
                    help="không dùng sentence-transformers, chỉ TF-IDF")
    ap.add_argument("--embed-model", default=DEFAULT_ST_MODEL,
                    help="Hugging Face id or local folder for sentence-transformers "
                         "(see --list-models)")
    ap.add_argument("--list-models", action="store_true",
                    help="print the built-in embedding model choices and exit")
    ap.add_argument("--lexicon", default="")
    ap.add_argument("--out-dir", default=".")
    ap.add_argument("--sensitivity", action="store_true",
                    help="chạy phân tích độ nhạy tham số (200 bộ trọng số ngẫu nhiên)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.list_models:
        for mid, m in EMBEDDING_MODELS.items():
            lang = "multilingual" if m["multilingual"] else "English-only"
            print(f"{mid}\n    {m['label']} · {lang} · {m['size']}\n    {m['note']}")
        return 0
    if a.selftest or not a.input:
        return selftest(use_st=not a.no_st)

    df = (pd.read_csv(a.input) if a.input.lower().endswith(".csv")
          else pd.read_excel(a.input))
    tcol = a.text_col or pick_col(df, TEXT_COLS)
    if tcol is None:
        print(f"Không tìm thấy cột văn bản. Các cột có: {list(df.columns)}")
        return 1
    dcol = a.date_col or pick_col(df, DATE_COLS)
    scol = a.source_col or pick_col(df, SRC_COLS)

    labels = None
    if a.labels and os.path.exists(a.labels):
        labels = pd.read_excel(a.labels)
        labels = labels[labels["label"].astype(str).isin(
            ["0", "1", "0.0", "1.0"])].copy()
        labels["label"] = labels["label"].astype(float).astype(int)

    st = Settings(top_n=a.top_n, label_sample=a.label_sample,
                  recent_months=a.recent_months,
                  semantic_budget=a.semantic_budget,
                  min_adoption=a.min_adoption, lexicon_path=a.lexicon,
                  use_st=not a.no_st, embed_model=a.embed_model)
    verify, disc, emerge, sample, info = mine(df, tcol, st, labels, dcol, scol)
    if not len(verify) and not len(disc):
        print("Không có tín hiệu nào.")
        return 1

    # KHÔNG ghi đè file nhãn bạn vừa điền — vòng sau ghi ra file mới.
    label_name = "asm_to_label_vong2.xlsx" if a.labels else "asm_to_label.xlsx"
    paths = export(verify, disc, emerge, sample, info, a.out_dir, label_name)
    print(f"\ncột văn bản: {tcol}" + (f" · ngày: {dcol}" if dcol else "")
          + (f" · nguồn: {scol}" if scol else ""))
    print(f"{info['so_dong']} dòng → {info['so_ung_vien']} ứng viên, "
          f"{info['so_cau_chuyen_doc_lap']} câu chuyện độc lập")
    print(f"bậc triển khai: {info['phan_bo_bac_trien_khai']}")
    print(f"\n10 TÍN HIỆU HÀNG ĐẦU (VERIFY):")
    for _, r in verify.head(10).iterrows():
        print(f"  {r['hang']:>2}. {r['ket_luan']}")
    print(f"\n10 TÍN HIỆU HÀNG ĐẦU (DISCOVER — độ nổi):")
    for _, r in disc.head(10).iterrows():
        print(f"  {r['hang']:>2}. [{r['signal_class']}] {r['practice']} "
              f"· độ nổi {r['emergence_pct']:.0%}")
    print(f"\nĐã xuất:\n  {paths[0]}\n  {paths[1]}")

    if a.sensitivity:
        print("\n" + sensitivity(info["_feats"], n_draws=200, k=50, seed=st.seed))
    if a.labels:
        print("\n" + validate(pd.read_excel(a.labels), info.get("_learn")))
    else:
        print("\nBƯỚC TIẾP THEO:")
        print("  1. --sensitivity  → xem kết quả có phụ thuộc trọng số không")
        print("  2. điền cột 'label' trong asm_to_label.xlsx (mẫu đã phân tầng")
        print("     theo TỪNG Ô của ma trận, không chỉ top)")
        print(f"  3. python {os.path.basename(__file__)} --input {a.input} "
              f"--labels asm_to_label.xlsx")
    return 0


if __name__ == "__main__":
    sys.exit(main())
