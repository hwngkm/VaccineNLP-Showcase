# VaccineNLP — Tài liệu Hệ thống Toàn diện

<p align="center">
  <img src="VaccineNLP_Web/Logo_VaccineNLP_Web.png" alt="VaccineNLP logo" width="140" />
</p>

> **Đồ án tốt nghiệp HUPH 2026** · Kim Mạnh Hưng (2211090016) · Đinh Lê Quỳnh Phương (2211090031) · GVHD: TS. Trần Lâm Quân
>
> Hệ thống **phát hiện thông tin sai lệch về vaccine + phân tích thái độ/cảm xúc** cho tiếng Việt, kiến trúc *hybrid* 2 tầng (PhoBERT phân loại nhanh → LLM suy luận sâu có đối chiếu nguồn), liêm chính nhận thức và kháng nhiễu đối kháng.
>
> 🌐 **Demo trực tuyến:** https://vaccinenlp-web-758351874942.asia-southeast1.run.app *(Google Cloud Run, scale-to-zero — lần mở đầu chờ ~30–60s)*

---

## Mục lục
1. [Triết lý & 3 trụ cột](#1-triết-lý--3-trụ-cột)
2. [Kiến trúc tổng thể](#2-kiến-trúc-tổng-thể)
3. [Các mô hình AI & Benchmark](#3-các-mô-hình-ai--benchmark)
4. [Luồng phân tích 2 tầng (Cascade)](#4-luồng-phân-tích-2-tầng-cascade)
5. [Pipeline đối chiếu bằng chứng (RAG)](#5-pipeline-đối-chiếu-bằng-chứng-rag)
6. [Kháng nhiễu đối kháng 4 tầng](#6-kháng-nhiễu-đối-kháng-4-tầng)
7. [Catalog tính năng đầy đủ](#7-catalog-tính-năng-đầy-đủ)
8. [Tham chiếu API](#8-tham-chiếu-api)
9. [Phân quyền RBAC](#9-phân-quyền-rbac)
10. [Backend XAI linh hoạt (Gemini / Gemma local)](#10-backend-xai-linh-hoạt-gemini--gemma-local)
11. [Triển khai & Vận hành](#11-triển-khai--vận-hành)
12. [Liêm chính & An ninh (Bất biến)](#12-liêm-chính--an-ninh-bất-biến)
13. [Mô hình dữ liệu (ERD)](#mô-hình-dữ-liệu-erd)
14. [Giao diện người dùng](#giao-diện-người-dùng)
15. [Cấu trúc thư mục](#13-cấu-trúc-thư-mục)
16. [Khởi chạy nhanh](#14-khởi-chạy-nhanh)
17. [Nâng cấp Pha 8–11 (07/2026)](#15-nâng-cấp-pha-811-072026)

---

## 1. Triết lý & 3 trụ cột

Hệ thống được nâng cấp theo **3 trụ cột**, với một **bất biến số 1**: *tri thức nằm NGOÀI trọng số* — cập nhật tri thức bằng re-index / đổi LLM / phản hồi chuyên gia, **KHÔNG retrain** PhoBERT/Gemma đã kiểm chứng.

| Trụ cột | Nội dung | Hệ quả thiết kế |
|---|---|---|
| **1. Liêm chính nhận thức** | Bỏ nhãn khẳng định sự thật ("Chính xác"/"Tin thật"). AI chỉ báo *tín hiệu*, không phán xét đúng/sai. | Nhãn hiển thị "Không phát hiện dấu hiệu sai lệch" thay vì "Chính xác"; vùng "Cần kiểm chứng"; disclaimer bắt buộc. |
| **2. Đối chiếu bằng chứng (RAG)** | Neo giải thích vào nguồn xác thực, cập nhật ngoài trọng số. | Vector store dùng chung + truy hồi đa nguồn live (tạp chí/học thuật/báo chí) + tổng hợp đa nguồn. |
| **3. Kháng nhiễu đối kháng** | Chống lách ở **4 tầng**: ký tự → từ vựng → LLM ngữ nghĩa → bất thường embedding. | `hardening.py`, `semantic_norm.py`, embedding-anomaly; phân loại 2-lượt (raw vs canonical). |

---

## 2. Kiến trúc tổng thể

Ba dịch vụ tách lớp, giao tiếp qua REST + SSE. Frontend React một-origin (proxy `/api`), backend FastAPI hai tầng, lưu trữ Postgres/SQLite.

```mermaid
graph TB
    subgraph Client["🌐 Trình duyệt"]
        UI["Frontend React/Vite/TS<br/>(SPA, RBAC theo vai)"]
    end

    subgraph API["⚙️ api_service · FastAPI :8000/:7860"]
        PB["PhoBERT-v2 đa nhiệm<br/>(misinfo · stance · sentiment)"]
        HARD["hardening.py<br/>(kháng nhiễu ký tự/ngữ nghĩa)"]
        CAS["Cổng escalate<br/>(should_escalate)"]
        RBAC["JWT RBAC<br/>(free/manager/admin)"]
        DB[("Postgres / SQLite<br/>history · jobs · feedback")]
    end

    subgraph XAI["🧠 xai_service · FastAPI :8001"]
        DEEP["deep_classify<br/>(LLM Tầng-2, misinfo-only)"]
        EV["evidence.py<br/>(RAG đa nguồn + cổng lọc)"]
        E5["embedding_index.py<br/>(multilingual-e5-small + sqlite-vec)"]
        GA["gemini_assist.py<br/>(query/analyze/synthesis)"]
    end

    subgraph Backends["🔀 Backend suy luận (đổi lúc chạy)"]
        GEM["Gemini cloud<br/>(2.5-flash / gemma-4-31b...)"]
        LMS["Gemma4 local<br/>(LM Studio)"]
        GGUF["Gemma GGUF<br/>(llama.cpp in-container)"]
    end

    subgraph Ext["📚 Nguồn bằng chứng live (free)"]
        PMC["Europe PMC"]
        OA["OpenAlex"]
        S2["Semantic Scholar"]
        NEWS["Google News RSS"]
        KB["fact_kb.json<br/>(tri thức WHO/CDC/Bộ Y tế)"]
    end

    UI -->|"REST + SSE"| API
    PB --> HARD
    PB --> CAS
    CAS -->|"~20% ca khó"| XAI
    API -->|"escalate"| DEEP
    DEEP --> EV
    EV --> E5
    EV --> GA
    DEEP --> Backends
    GA --> GEM
    EV --> Ext
    API --- DB
```

**Vì sao tách 2 tầng:** PhoBERT phân loại **mọi** input nhanh (Tầng-1); chỉ ~20% ca khó (mỉa mai/ẩn ý/đoạn dài/nghi né) mới **escalate** sang LLM Tầng-2 có RAG → tiết kiệm chi phí + độ trễ, vẫn giữ chất lượng cho ca khó.

---

## 3. Các mô hình AI & Benchmark

| Thành phần | Mô hình | Vai trò trong hệ thống |
|---|---|---|
| **Động cơ phân loại (Tầng-1)** | **PhoBERT-v2** (multi-task, 3 heads) | Phân loại **mọi** input: misinfo · stance · sentiment. **stance + sentiment luôn lấy từ PhoBERT.** |
| **Động cơ suy luận (Tầng-2)** | **Gemma-4 E4B-it** (QLoRA, fine-tuned) | Tái phân loại trục **misinfo** ca khó + sinh rationale + key_spans. Chạy qua Gemini cloud / LM Studio / GGUF. |
| **Baseline** | **XLM-RoBERTa-v1** | So sánh đa ngôn ngữ (trong luận văn). |
| **Embedding / RAG** | **intfloat/multilingual-e5-small** (384-dim) | Vector store dùng chung (truy hồi bằng chứng + phát hiện bất thường ngữ nghĩa + gom cụm chiến dịch). |

**Benchmark — Macro F1, Gold Test Set (n=186):**

| Mô hình | Misinfo | Stance | Sentiment | Trung bình |
|---|:---:|:---:|:---:|:---:|
| **PhoBERT-v2** | 0.6996 | **0.6640** | 0.7266 | **0.6967** |
| Gemma-4 4B | 0.6377 | 0.6264 | **0.7700** | 0.6780 |
| XLM-R-v1 | **0.7038** | 0.6224 | 0.6866 | 0.6709 |

> **Khoá nội bộ (BẤT BIẾN, dùng trong model/DB/API):** misinfo `{Fake, Real}` · stance `{Favor, Against, Neutral}` · sentiment `{Positive, Negative, Neutral}`. Nhãn hiển thị tiếng Việt là tầng trình bày tách biệt.

### Trực quan hoá kết quả thực nghiệm (Gold Test Set)

| So sánh Macro-F1 3 mô hình | F1 theo từng lớp |
|---|---|
| ![Macro-F1 comparison](experiments/results/figures/macro_f1_comparison.png) | ![Per-class F1](experiments/results/figures/per_class_f1.png) |

| Ma trận nhầm lẫn | Độ hiệu chỉnh (reliability) |
|---|---|
| ![Confusion matrices](experiments/results/figures/confusion_matrices.png) | ![Reliability diagram](experiments/results/figures/reliability_diagram.png) |

*Các biểu đồ huấn luyện/hiệu chỉnh đầy đủ ở [`experiments/results/figures/`](experiments/results/figures/).*

### Mô hình công bố trên Hugging Face

Các mô hình huấn luyện được publish công khai để tải / đối chứng / tái lập:

| Mô hình | Repo Hugging Face | Vai trò |
|---|---|---|
| **Gemma-4 E4B QAT (merged) — model suy luận Tầng-2 CHÍNH** | [hung2903/gemma-4-E4B-vaccine-xai-merged-qat](https://hf.co/hung2903/gemma-4-E4B-vaccine-xai-merged-qat) | GGUF Q4_0 QAT, dùng cho deploy (LM Studio / llama.cpp). **DOI: [10.57967/hf/9241](https://doi.org/10.57967/hf/9241)** |
| Gemma-4 E2B QAT (merged) — biến thể nhẹ | [hung2903/gemma-4-E2B-vaccine-xai-merged-qat](https://hf.co/hung2903/gemma-4-E2B-vaccine-xai-merged-qat) | GGUF Q4_0 QAT cho máy ít RAM |
| LoRA adapter (E4B QAT) | [hung2903/gemma-4-E4B-unsloth-vaccine-xai-qat](https://hf.co/hung2903/gemma-4-E4B-unsloth-vaccine-xai-qat) | PEFT adapter (Unsloth/TRL SFT) |
| PhoBERT đa nhiệm (Tầng-1) | [hung2903/phobert-vaccine-multitask](https://hf.co/hung2903/phobert-vaccine-multitask) | 3 heads misinfo/stance/sentiment |
| XLM-R baseline | [hung2903/xlmr-vaccine-multitask](https://hf.co/hung2903/xlmr-vaccine-multitask) | So sánh đa ngôn ngữ |

**Trích dẫn model chính (QAT mới nhất):**

> Kim Mạnh Hưng. (2026). *gemma-4-E4B-vaccine-xai-merged-qat* — QAT (QLoRA) Gemma-4 E4B tinh chỉnh cho phát hiện thông tin sai lệch vaccine tiếng Việt kèm giải thích [Model]. Hugging Face. https://doi.org/10.57967/hf/9241

```bibtex
@misc{kim2026gemma4e4bvaccinexaiqat,
  author    = {Kim, Manh Hung},
  title     = {gemma-4-E4B-vaccine-xai-merged-qat},
  year      = {2026},
  publisher = {Hugging Face},
  doi       = {10.57967/hf/9241},
  url       = {https://doi.org/10.57967/hf/9241}
}
```

---

## 4. Luồng phân tích 2 tầng (Cascade)

```mermaid
sequenceDiagram
    actor U as Người dùng
    participant FE as Frontend
    participant API as api_service
    participant PB as PhoBERT (Tầng-1)
    participant H as Hardening
    participant XAI as xai_service (Tầng-2)
    participant EV as Evidence (RAG)
    participant LLM as Gemma/Gemini

    U->>FE: Nhập văn bản
    FE->>API: POST /api/analyze
    API->>H: canonicalize() + obfuscation_report()
    API->>PB: phân loại 2-lượt (raw vs canonical)
    PB-->>API: misinfo/stance/sentiment + score + cờ né tránh

    alt should_escalate = False (~80%)
        API-->>FE: Kết quả PhoBERT + nhãn hiển thị + disclaimer
    else should_escalate = True (~20% ca khó)
        API->>XAI: POST deep-classify {text, phobert_label}
        XAI->>EV: retrieve_evidence(text)
        EV-->>XAI: nguồn đã lọc liên quan + synthesis
        XAI->>LLM: prompt + RAG context → rationale + key_spans
        LLM-->>XAI: misinfo (Fake/Real) + lý luận
        Note over XAI: confidence & key_spans do CODE quyết<br/>(neo PhoBERT prob, cap tín hiệu, xác minh span)
        XAI-->>API: deep_classification + verification_status + synthesis
        API-->>FE: Kết quả tổng hợp (2 tầng + nguồn đối chiếu)
    end
```

**Cổng escalate** (`should_escalate`) bật khi BẤT KỲ: `misinfo_score < 0.60` · cờ `evasion_suspected/unusual/high_risk` · `anomaly.is_anomalous` · `coded_language ≠ []` · đoạn > 256 token.

**Hoà giải nhãn:** PhoBERT-misinfo vs LLM-misinfo khớp → tin cao; lệch → lấy **LLM-có-RAG** + `needs_human_review=true`. stance/sentiment **luôn = PhoBERT**.

**Liêm chính độ chắc (SCHEMA v2):** `confidence` và `key_spans` người dùng thấy **KHÔNG lấy thẳng từ model**:
- `confidence` cuối = code tổng hợp (`aggregate_confidence`): neo `phobert_prob` thật + cap theo tín hiệu (không grounded→0.60 · 2 model lệch→0.50 · thiếu ngữ cảnh→0.40 · low_context→0.35; lấy min).
- `key_spans` = chỉ giữ span là **substring nguyên văn** của text (loại span model bịa); rỗng → bù bằng e5.
- **Abstain:** thiếu căn cứ → hạ confidence + `advisory` + đẩy hàng đợi rà soát (KHÔNG tạo nhãn mới).

---

## 5. Pipeline đối chiếu bằng chứng (RAG)

Truy hồi đa nguồn → **cổng lọc liên quan** (diệt "điểm khớp cao mà lạc đề") → đối chiếu stance từng nguồn → **tổng hợp đa nguồn** → trạng thái xác thực.

```mermaid
flowchart TD
    A["Văn bản (VN)"] --> B["analyze_claim()<br/>trích từ khoá + ngữ cảnh<br/>→ query trọng tâm VI + EN"]
    B --> C1["fact_kb (offline, e5)"]
    B --> C2["Europe PMC · OpenAlex · Semantic Scholar<br/>(3 paper)"]
    B --> C3["Google News RSS<br/>(5 báo, ưu tiên paper lên đầu)"]
    C1 & C2 & C3 --> D["Dedup + rerank e5"]
    D --> E{"CỔNG LỌC LIÊN QUAN"}
    E -->|"relevance = cosine_rescaled × lexical_overlap"| F["Loại doc lexical=0 & cosine thấp<br/>(chống bão hoà e5 'điểm cao mà lạc đề')"]
    F --> G["gemini_analyze_sources()<br/>1 call: stance + quote + tóm tắt VN + verdict"]
    G --> H["synthesis: consensus · conflicts<br/>đếm support/refute/neutral BẰNG CODE"]
    H --> I{"verdict = insufficient?"}
    I -->|"có (đúng 1 vòng)"| B
    I -->|"không"| J["verification_status<br/>corroborated · debunked · verifying · unverified"]
    J --> K["Hiển thị: badge trạng thái + nguồn + trích dẫn nguyên văn"]
```

**Điểm cốt lõi:**
- **Cổng lọc liên quan** chống lỗi e5-small *bão hoà cosine* (mọi văn bản ~0.78–0.88). Blend `relevance = α·rescale(cosine) + β·lexical_overlap`; loại bỏ thực thể generic ("vaccine") để không tự thoả; gate cứng doc không chồng lấp từ khoá.
- **Tổng hợp đa nguồn:** `consensus` (strong_support/strong_refute/mixed/weak), `conflicts`, đếm `support/refute/neutral` **tính bằng code** (model không tự đếm).
- **Trạng thái xác thực** chống *khoá-cứng-tin-giả*: có nguồn support → `corroborated`; refute → `debunked`; chưa rõ → `verifying`; không nguồn → `unverified`.
- **Ngân sách quota:** ≤ 2 lần gọi Gemini / phân tích (1 analyze + tối đa 1 sau refine). Mọi lỗi/không key → degrade an toàn (rule-based).

---

## 6. Kháng nhiễu đối kháng 4 tầng

```mermaid
flowchart LR
    T["Văn bản gốc<br/>(GIỮ NGUYÊN để hiển thị)"] --> L1
    subgraph L1["Tầng 1 — Ký tự"]
        direction TB
        A1["canonicalize(): NFKC → bỏ zero-width<br/>→ gập confusables → de-leet gated<br/>→ gộp separator"]
        A2["obfuscation_report()<br/>score/level + flags"]
    end
    L1 --> L2["Tầng 2 — Từ vựng<br/>semantic_normalize + lexicon_hits<br/>(coded_language: uyển ngữ/lóng/âm mưu)"]
    L2 --> L3["Tầng 3 — LLM-normalize<br/>(backlog, rephrase uyển ngữ)"]
    L3 --> L4["Tầng 4 — Bất thường embedding<br/>embedding_anomaly() so KB qua e5"]
    L4 --> R["Phân loại 2-lượt<br/>raw vs canonical<br/>(kết quả CHÍNH = canonical)"]
    R --> F["Lệch raw≠canonical hoặc level=high<br/>→ cờ evasion_suspected → escalate"]
```

**Nguyên tắc:** hardening **chỉ áp lên bản đem-phân-loại**; văn bản gốc người dùng **giữ nguyên để hiển thị**. de-leet *gated theo token* (chỉ khi tạo/đứng cạnh từ khoá vaccine) để không corrupt tiếng Việt sạch.

> **Lưu ý dương-tính-giả (đã sửa):** "vắc-xin" (gạch nối hợp lệ) và "COVID-19" (số trong tên bệnh) KHÔNG còn bị tính là né tránh. Cờ `separator` chỉ bật khi chuỗi chữ ĐƠN bị tách (`v-a-c-c-i-n-e`); cờ `leet` chỉ khi ký tự leet nằm GIỮA hai chữ cái (`vacc1ne`).

---

## 7. Catalog tính năng đầy đủ

| Nhóm | Tính năng | Mô tả |
|---|---|---|
| **Phân tích** | Phân tích đơn + streaming | PhoBERT 3 trục + XAI rationale (SSE token chảy thật) |
| | Cascade ca khó | Escalate LLM Tầng-2 có RAG cho mỉa mai/ẩn ý/đoạn dài |
| | Phân tích hàng loạt (Batch) | Nhiều văn bản, có escalate ca khó |
| | Chiến dịch (Campaign, job async) | `/api/jobs` xử lý nền, bền qua restart |
| | Ngữ cảnh luồng (Thread) | Phân tích bình luận theo bài gốc (giải mỉa mai/lập trường reply) |
| | Phát hiện chiến dịch | Gom cụm narrative (community detection trên e5) → cờ nghi phối hợp |
| **Bằng chứng** | Đối chiếu RAG đa nguồn | fact_kb + Europe PMC + OpenAlex + Semantic Scholar + báo chí |
| | Cổng lọc liên quan | Diệt nguồn "điểm cao mà lạc đề" (blend cosine×lexical) |
| | Tổng hợp đa nguồn | consensus + mâu thuẫn + đếm support/refute/neutral |
| | Trạng thái xác thực | corroborated/debunked/verifying/unverified (chống khoá-cứng) |
| | Dịch/tóm tắt nguồn ngoại | Gemini dịch tiếng Việt + chuẩn hoá format |
| **Giải thích (XAI)** | Rationale kết-luận-trước | Verdict 3 trục in đậm TRƯỚC lý do (chống đọc nhầm) |
| | Key spans (saliency) | Câu/cụm quyết định, xác minh substring nguyên văn |
| | Bất đồng thuận PhoBERT vs Gemma | Bảng so nhãn 3 trục |
| | Captum Integrated Gradients | Attribution token (manager+) |
| **Người-trong-vòng-lặp** | Hàng đợi rà soát | Ca cờ bất thường/nghi-lách → người duyệt |
| | Relabel (`/api/relabel`) | Hiệu chỉnh nhãn → dataset vàng tương lai (offline) |
| | Thu thập phản hồi | Nút báo lỗi/góp ý |
| **Vận hành** | Tự-kiểm sức khỏe | PhoBERT/DB/e5/fact_kb/Gemini/GGUF + đổi backend (admin) |
| | Thư viện ví dụ | Mẫu phân nhóm, thu gọn sau đăng nhập |
| | Báo cáo MD/TXT | Kèm nguồn đối chứng đầy đủ (URL+tóm tắt+stance) |
| | Thu thập URL | Báo chí (free) · MXH Facebook/YouTube (manager+) |
| **Quản trị (desktop)** | Dashboard điều khiển tự-host | App desktop local (CustomTkinter): start/stop Docker stack + Cloudflare tunnel, readiness check (API/XAI/LM Studio/n8n), badge màu, copy link public. **KHÔNG endpoint điều khiển qua HTTP.** |
| | Quản lý người dùng (DB-backed) | Bảng `users` (mật khẩu băm **PBKDF2 + salt per-user**) + CRUD `/api/users` (admin); tạo/đổi-mật-khẩu/xoá tài khoản từ dashboard. Quản trị **gỡ khỏi web public** (giảm bề mặt tấn công), chỉ thao tác từ desktop. |
| | Hàng đợi rà soát + đổi backend | Chuyển từ web sang dashboard desktop (admin). |
| **Tự động hoá (n8n)** | Phân tích qua webhook | `Webhook POST {text}` → `/api/analyze` → trả JSON (n8n làm cổng tự-động) |
| | Giám sát theo lịch | `Schedule` → crawl URL → analyze → lọc `Fake` → cảnh báo |
| | Cảnh báo hành động được | Nhánh Fake/needs-review POST tới `{{$env.ALERT_WEBHOOK_URL}}` (Slack/Telegram/email tuỳ cắm) |
| | Workflow manager (auth) | Login lấy Bearer → gọi endpoint manager (`/api/review-queue`, batch) |

> Bí mật của n8n (password/token/webhook) **chỉ qua biến môi trường / n8n credential**, không nhúng vào workflow JSON. Template `VaccineNLP_Web/n8n/workflows/*.json` không chứa secret và không có node chạy shell.

---

## 8. Tham chiếu API

| Endpoint | Method | Quyền | Mô tả |
|---|---|---|---|
| `/api/analyze` | POST | free | Phân tích đơn (PhoBERT + escalate cascade) |
| `/api/analyze-stream` | POST (SSE) | free | Phân tích streaming |
| `/api/explain-stream` | POST (SSE) | free | XAI rationale token chảy + evidence + anomaly |
| `/api/batch-analyze` | POST | manager | Phân tích hàng loạt |
| `/api/jobs` · `/api/jobs/{id}` | POST/GET | manager | Job async (campaign/thread) |
| `/api/analyze-thread` | POST | free | Ngữ cảnh luồng (bài gốc + bình luận) |
| `/api/cluster` | POST | manager | Gom cụm narrative |
| `/api/crawl-url` | POST | free* | Thu URL (MXH cần manager) |
| `/api/attribute` | POST | manager | Captum Integrated Gradients |
| `/api/relabel` | POST | manager | Hiệu chỉnh nhãn (người-trong-vòng-lặp) |
| `/api/review-queue` | GET | manager | Hàng đợi rà soát |
| `/api/history` · `/api/analysis/{id}` | GET | manager | Lịch sử |
| `/api/report/{id}.md` | GET | free | Báo cáo Markdown |
| `/api/feedback` | POST/GET | free / admin | Gửi / xem phản hồi |
| `/api/users` | GET/POST/DELETE/PUT | admin | Quản lý người dùng DB-backed (liệt kê/tạo/xoá/đổi mật khẩu) |
| `/api/health-check` | GET | admin | Tự-kiểm hệ thống |
| `/api/xai-backend` | POST | admin | Đổi backend XAI lúc chạy (gemini/lmstudio/local) |
| `/api/xai-lmstudio-url` | POST | admin | Hot-update LMSTUDIO_URL (script auto-tunnel gọi khi có URL mới) |
| `/api/auth/login` · `/api/auth/me` | POST/GET | — | JWT RBAC |

**SSE event:** `{"type": "phobert"|"token"|"final"|"error", ...}`. Mọi `iter_lines` SSE phải `encoding="utf-8"` (chống mojibake tiếng Việt).

---

## 9. Phân quyền RBAC

3 vai tăng dần `free < manager < admin`, xác thực JWT (exp 12h, ký `JWT_SECRET`). **free = không cần đăng nhập.** Backend `require_role(min_role)` là **phòng thủ chính**; ẩn UI chỉ là UX.

```mermaid
graph LR
    F["👤 free<br/>(không đăng nhập)"] --> M["🧑‍💼 manager"] --> A["🛡️ admin"]
    F -.->|"được"| F1["Phân tích đơn · XAI · RAG · luồng<br/>export · thư viện ví dụ · feedback · báo chí"]
    M -.->|"thêm"| M1["Batch · Campaign · Hàng đợi rà soát<br/>Relabel · Lịch sử · Captum · MXH crawl"]
    A -.->|"thêm"| A1["Tự-kiểm sức khỏe · đổi backend XAI<br/>Xem feedback · quota/job hệ thống"]
```

*Lý do gate Batch/Campaign ở manager+: tốn quota Gemini → chống lạm dụng từ public.*

**Tài khoản đa người dùng (DB-backed):** ngoài mật khẩu env (`ADMIN_PASSWORD`/`MANAGER_PASSWORD`), hệ thống hỗ trợ bảng `users` — admin tạo nhiều tài khoản manager/admin qua dashboard, mật khẩu băm **PBKDF2-HMAC-SHA256 (200k vòng) + salt ngẫu nhiên per-user** (KHÔNG lưu thô). **Quản trị (đổi backend, rà soát, quản lý user) đã gỡ khỏi web public** và chỉ thao tác từ **dashboard desktop local** → link công khai chỉ phơi bày tính năng người dùng. *Lưu ý vận hành: endpoint admin vẫn tồn tại sau proxy `/api`, nên phải đặt `ADMIN_PASSWORD` mạnh trước khi mở tunnel công khai.*

---

## 10. Backend XAI linh hoạt (Gemini / Gemma local)

Backend suy luận Tầng-2 **đổi được lúc chạy** (admin, không restart) qua trang Tự-kiểm sức khỏe:

```mermaid
graph TB
    SW["⚙️ Nút đổi backend (admin)<br/>POST /api/xai-backend"] --> XAI["xai_service<br/>_active_backend()"]
    XAI --> G["☁️ Gemini cloud<br/>(primary trên Space, nhanh ~15s)"]
    XAI --> L["🖥️ Gemma4 Local (LM Studio)<br/>(máy có GPU, model fine-tuned thật)"]
    XAI --> GG["📦 Gemma GGUF in-container<br/>(llama.cpp CPU, ~5GB)"]
    G -.->|"fallback khi 429/quota"| L
    L -.->|"fallback khi không reach"| G
    note["Tunnel chia sẻ demo: CLI run_tunnel.py / run_tunnel_lmstudio.py (Cloudflare)<br/>KHÔNG điều khiển subprocess qua HTTP (ranh giới an ninh)"]
```

| Backend | Dùng khi | Đặc điểm |
|---|---|---|
| **Gemini cloud** | Mặc định Space (demo công khai) | Nhanh, không cần GPU; xoay 5 key + nhiều model (2.5-flash, gemma-4-31b-it…); quota free-tier per-model-per-key |
| **Gemma4 Local (LM Studio)** | Demo trên máy có GPU / HF Space gọi model local qua tunnel | Đúng model fine-tuned; OpenAI-compat `/v1/chat/completions` + token. Với HF Space dùng `run_tunnel_lmstudio.py`: Space → Cloudflare Quick Tunnel → local GET bridge `:1235` → LM Studio `:1234/v1`. |
| **Gemma GGUF in-container** | Máy đủ RAM (≥ ~10GB) | llama.cpp CPU; mặc định **TẮT trên Space** (`XAI_ALLOW_RUNTIME_GGUF`) tránh OOM |

**Dual-model (§3.15):** khi GGUF nạp + bật, chạy ý kiến thứ 2 song song (Gemini primary ↔ Gemma local) → cờ đồng thuận.

**LM Studio qua tunnel (HF Space):**
- Chạy local bằng CLI: `python VaccineNLP_Web/run_tunnel_lmstudio.py --skip-chat-test`.
- Script tự mở bridge `127.0.0.1:1235`, tạo Cloudflare Quick Tunnel, kiểm tra public `/models`, rồi **hot-update runtime** qua `/api/xai-lmstudio-url` nếu `ADMIN_PASSWORD` local khớp secret admin trên Space.
- Mặc định **không lưu** URL `trycloudflare.com` vào HF secrets/variables, vì HF có thể pause Space bằng abuse rule `Cloudflare`. Chỉ dùng `--persist-hf-config` khi chủ động chấp nhận rủi ro này.
- Phải giữ process tunnel đang chạy. Quick Tunnel là URL tạm; tắt process/tắt máy/đổi mạng → chạy lại script để lấy URL mới và cập nhật HF.
- Kiểm chứng thật không chỉ là `/models`; cần thấy request `/v1/chat/completions` trong log bridge (`--verbose-bridge`) hoặc response `/api/analyze` có `deep_classification`.

---

## 11. Triển khai & Vận hành

### Hai môi trường

```mermaid
graph TB
    subgraph CloudRun["☁️ Google Cloud Run (vaccinenlp-web, asia-southeast1, PUBLIC, Gemini-only)"]
        SUP["supervisord"] --> SAPI["api :8080 (phục vụ SPA tĩnh + /api)"]
        SUP --> SXAI["xai :8001 (nội bộ)"]
        SAPI --- SDB[("SQLite /tmp")]
        SASSET["PhoBERT weights + fact_kb<br/>tải runtime từ HF Hub (HF_TOKEN)"]
    end

    subgraph Local["💻 Stack local (demo)"]
        DC["docker compose: frontend:5173 · api:8000 · xai:8001 · collector:8002 · postgres"]
        LMST["LM Studio (Gemma4 -qat)"]
        CF["run_tunnel.py → public UI<br/>run_tunnel_lmstudio.py → LM Studio bridge"]
        DC --- LMST
        DC --- CF
    end
```

- **Google Cloud Run (công khai — từ 07/2026):** 1 container (`hf_space/Dockerfile.cloudrun`), `supervisord` chạy api (`$PORT`=8080, phục vụ frontend tĩnh PWA) + xai (8001 nội bộ), `XAI_BACKEND=gemini`. Cấu hình: **4Gi RAM** (2 process cùng load model — 2Gi đã xác nhận OOM), scale-to-zero (`min-instances=0`, ~0đ khi rảnh), `max-instances=1` chặn chi phí. Deploy: `hf_space/deploy_cloudrun.ps1`. *(HF Space `vaccinenlp-app-safe` là bản legacy — HF free tier từ 07/2026 chặn tạo Docker Space mới, lỗi `402 Payment Required`.)*
- **Local (demo thử nghiệm):** `docker compose up` (6 service, gồm `collector_service` thu thập real-time) → có thể đổi sang Gemma4 local (LM Studio). Chia sẻ link test ẩn danh qua `python run_tunnel.py` (Cloudflare). Tunnel **chỉ khởi động bằng CLI** (không bật từ web — ranh giới an ninh).

### Secrets bắt buộc trên Cloud Run
`GEMINI_API_KEY` (+`_2`..`_5` rotation) · `HF_TOKEN` (tải PhoBERT weights + dataset private) · `JWT_SECRET` (≥32 ký tự, script deploy tự sinh bản đầu) · `ADMIN_PASSWORD` · `MANAGER_PASSWORD`. *(Tuỳ chọn: `APIFY_API_TOKEN` (+`_2`..`_5`), `S2_API_KEY`.)* Đặt qua `gcloud run services update --update-env-vars` (KHÔNG `--set-env-vars` kẻo ghi đè JWT_SECRET) hoặc Cloud Run Console → Variables & Secrets.

---

## 12. Liêm chính & An ninh (Bất biến)

**Liêm chính nhận thức:**
- KHÔNG hiển thị "Chính xác"/"Tin thật" ở tầng verdict — `Real` → "Không phát hiện dấu hiệu sai lệch".
- Disclaimer bắt buộc kèm mọi kết quả misinfo.
- `confidence`/`key_spans` do **code** quyết, không lấy thẳng từ model (chống model bịa).
- Thiếu căn cứ → **abstain** (advisory + human review), không tạo nhãn mới.

**An ninh:**
- Bí mật (key/token/password) **chỉ ở `.env`/secret store** — không commit, không hardcode, không log. API key được **che (`***REDACTED***`) trong mọi log** (Gemini key đi qua URL → exception requests che trước khi in).
- **KHÔNG endpoint nào chạy subprocess / điều khiển hệ thống qua HTTP** (bài học lỗ hổng tunnel). Đổi backend = chỉ chuyển enum, KHÔNG start tiến trình.
- Chống prompt-injection: mọi văn bản phân tích là **DỮ LIỆU**, không phải chỉ thị.
- Zero-retrain để cập nhật tri thức (BẤT BIẾN số 1).

---

## Mô hình dữ liệu (ERD)

Ba bảng độc lập (SQLAlchemy, Postgres/SQLite). **Không ràng buộc khoá ngoại cứng** — liên kết ở mức logic: `analysis_jobs.result` chứa kết quả phân tích dạng JSON; `feedback`/`history` đối chiếu qua văn bản. `create_all` chỉ tạo bảng thiếu (cột mới như `user_correction` cần ALTER trên DB Postgres cũ).

```mermaid
erDiagram
    ANALYSIS_HISTORY {
        int id PK
        text source_text
        string source_url
        string text_hash "index"
        string misinfo_label "Fake|Real"
        float misinfo_score
        string stance_label "Favor|Against|Neutral"
        float stance_score
        string sentiment_label "Positive|Negative|Neutral"
        float sentiment_score
        json phobert_probs
        json user_correction "Pha4 relabel"
        string consistency_flag
        string xai_status
        json xai_explanation "rationale, key_spans, deep_classification"
        datetime created_at
    }
    ANALYSIS_JOBS {
        string id PK "uuid4"
        string status "queued|running|done|error"
        string progress "n/total"
        string mode "flat|campaign|thread"
        json result "danh sách kết quả phân tích"
        text error
        datetime created_at
    }
    FEEDBACK {
        int id PK
        text source_text
        text comment
        datetime created_at
    }
    ANALYSIS_HISTORY }o..o{ ANALYSIS_JOBS : "logic (JSON, không FK)"
    ANALYSIS_HISTORY }o..o| FEEDBACK : "logic (theo văn bản)"
```

---

## Giao diện người dùng

Sáu màn hình chính (SPA React, hiển thị/ẩn theo vai RBAC):

| # | Màn hình | Nội dung chính | Ảnh |
|---|---|---|---|
| 1 | Phân tích đơn | Ô nhập + 3 trục (misinfo/stance/sentiment) + nhãn hiển thị + disclaimer | `docs_assets/screenshots/01_phan_tich_don.png` |
| 2 | Giải thích (XAI) | Kết-luận-trước + lý-do-sau + key spans + bảng bất đồng thuận | `02_xai_rationale.png` |
| 3 | Đối chiếu nguồn | Nguồn (paper/báo) + tổng hợp đa nguồn + trạng thái xác thực | `03_doi_chieu_nguon.png` |
| 4 | Tự-kiểm sức khỏe | Trạng thái 6 dịch vụ + nút đổi backend XAI (admin) | `04_health_check.png` |
| 5 | Đăng nhập (RBAC) | Login chuyên nghiệp, ẩn-hẳn tính năng theo vai | `05_dang_nhap.png` |
| 6 | Lịch sử / Rà soát | Lịch sử + hàng đợi rà soát ca cờ bất thường | `06_lich_su_review.png` |
| 7 | Chế độ Người dân (Pha 10) | Kết luận + khuyến nghị + ≤3 nguồn, không jargon kỹ thuật | `07_che_do_nguoi_dan.png` |
| 8 | Chế độ Nghiên cứu (Pha 10) | + RiskRadar + phân phối softmax + Captum IG (ML-internals) | `08_che_do_nghien_cuu.png` |
| 9 | Mobile 360px (Pha 10) | 1 cột + bottom-nav + touch ≥44px, PWA cài được | `09_mobile_360.png` |
| 10 | Extension MV3 (Pha 10) | Bôi đen → kiểm tra → nhãn §3.2 + disclaimer trong popup | `10_extension_mv3.png` |

> Ảnh chụp UI được lưu trong [`docs_assets/screenshots/`](docs_assets/screenshots/) theo đúng tên ở bảng trên.

### 1. Phân tích đơn
![Phân tích đơn](docs_assets/screenshots/01_phan_tich_don.png)
### 2. Giải thích (XAI)
![Rationale + key spans](docs_assets/screenshots/02_xai_rationale.png)
### 3. Đối chiếu nguồn
![Đối chiếu nguồn + tổng hợp đa nguồn](docs_assets/screenshots/03_doi_chieu_nguon.png)
### 4. Tự-kiểm sức khỏe + đổi backend
![Health check](docs_assets/screenshots/04_health_check.png)
### 5. Đăng nhập (RBAC)
![Đăng nhập](docs_assets/screenshots/05_dang_nhap.png)
### 6. Lịch sử / Hàng đợi rà soát
![Lịch sử](docs_assets/screenshots/06_lich_su_review.png)
### 7. Chế độ Người dân — không jargon
![Chế độ Người dân](docs_assets/screenshots/07_che_do_nguoi_dan.png)
### 8. Chế độ Nghiên cứu — đầy đủ ML-internals
![Chế độ Nghiên cứu](docs_assets/screenshots/08_che_do_nghien_cuu.png)
### 9. Mobile-first 360px + bottom-nav (PWA)
![Mobile 360](docs_assets/screenshots/09_mobile_360.png)
### 10. Extension Chrome MV3
![Extension MV3](docs_assets/screenshots/10_extension_mv3.png)

---

## 13. Cấu trúc thư mục

```
VaccineNLP_Clean_V1/
├── VaccineNLP_Web/              # Ứng dụng chính (kiến trúc mới)
│   ├── frontend/                # React/Vite/TS (SPA, RBAC)
│   │   └── src/{App.tsx, permissions.ts, components/}
│   ├── api_service/             # FastAPI Tầng-1
│   │   └── app/{main, hardening, semantic_norm, model_classes, database, cascade}.py
│   ├── xai_service/             # FastAPI Tầng-2 (XAI + RAG)
│   │   └── app/{main, deep_classify, evidence, embedding_index, gemini_assist, clustering, anomaly}.py
│   ├── data/                    # hardening_tables, semantic_lexicon (fact_kb ở private dataset)
│   ├── hf_space/                # Dockerfile + supervisord + deploy_hf_space.py (1-container Space)
│   ├── demo_dashboard.py        # App desktop local điều khiển demo tự-host
│   ├── run_direct_tunnel.py     # Cloudflare Quick Tunnel trực tiếp tới frontend local :5173
│   ├── run_tunnel.py            # Tunnel cũ/legacy
│   └── run_tunnel_lmstudio.py   # Cloudflare tunnel + local bridge cho HF Space dùng LM Studio trên máy cá nhân
├── src/common/xai_prompt.py     # Prompt XAI dùng chung (api/xai/gradio)
├── notebooks/                   # Train + benchmark (01 PhoBERT, 03 Gemma QLoRA, 04 benchmark)
└── datasets/05_model_ready/     # Dữ liệu train/gold
```

---

## 14. Khởi chạy nhanh

```bash
# 1. Stack local (Docker)
cd VaccineNLP_Web
cp .env.template .env            # điền GEMINI_API_KEY, JWT_SECRET, ADMIN_PASSWORD...
docker compose up -d --build

# 2. Mở app
#   Frontend: http://localhost:5173   ·   API: http://localhost:8000

# 3. (Tuỳ chọn) Demo Gemma4 local cho stack local:
#    bật LM Studio + nạp model, rồi trong app đăng nhập admin
#    → Tự-kiểm sức khỏe → bấm "Gemma4 Local (LM Studio)"

# 4. Dashboard demo tự-host (khuyến nghị)
python demo_dashboard.py
# Dashboard chạy local-only: start/stop Docker Compose, kiểm API/XAI/LM Studio,
# kiểm n8n local, mở tunnel Cloudflare tới frontend :5173, copy link public.
# KHÔNG tạo endpoint điều khiển hệ thống qua HTTP.

# 5. (Tuỳ chọn) n8n automation — import VaccineNLP_Web/n8n/workflows/*.json (4 template):
#    analyze-template (manual + alert) · webhook-analyze (cổng tự-động) ·
#    scheduled-monitor (giám sát theo lịch) · manager-batch (auth Bearer)
# API base trong n8n local:  http://localhost:8000   ·   n8n Docker: http://host.docker.internal:8000
# Đặt env trong n8n (KHÔNG nhúng vào workflow): VACCINENLP_API_BASE, VACCINENLP_MANAGER_PASSWORD, ALERT_WEBHOOK_URL

# 6. (Tuỳ chọn) Chia sẻ link test ẩn danh bằng CLI thay vì dashboard
python run_direct_tunnel.py --port 5173
# in URL https://<random>.trycloudflare.com

# 7. (Legacy/rủi ro HF) Cho HF Space dùng LM Studio local qua tunnel
cd ..
python VaccineNLP_Web/run_tunnel_lmstudio.py --skip-chat-test
# Cần ADMIN_PASSWORD local khớp Space để hot-update runtime.
# Không dùng --persist-hf-config trừ khi chấp nhận rủi ro HF flag Cloudflare URL.
# Giữ process này chạy. Muốn xem HF có gọi về máy local không:
# python VaccineNLP_Web/run_tunnel_lmstudio.py --skip-chat-test --verbose-bridge
```

**Triển khai public (Google Cloud Run — hiện hành):**
```powershell
# Từ VaccineNLP_Web/ (cần gcloud CLI + Docker, project GCP đã bật billing):
$env:GCP_PROJECT = "<project-id>"
.\hf_space\deploy_cloudrun.ps1
# rồi set secret: gcloud run services update vaccinenlp-web --update-env-vars GEMINI_API_KEY=...,HF_TOKEN=...
```

**Triển khai HF Space (legacy):**
```bash
cd VaccineNLP_Web
export HF_TOKEN=...  HF_SPACE_ID=hung2903/vaccinenlp-app-safe
python hf_space/deploy_hf_space.py    # giữ visibility public mặc định
```

> ⚠️ **Bản public phải GIỮ Gemini-only** (`XAI_BACKEND=gemini`, KHÔNG đặt
> `LMSTUDIO_URL`/`LM_STUDIO_BRIDGE_URL`, KHÔNG kèm collector/scraper). HF gắn cờ
> *abusive* nếu Space mở tunnel về máy cá nhân (bị coi là proxy, vi phạm ToS) —
> Space cũ `vaccinenlp-app` đã bị pause vì lý do này. Nguyên tắc giữ nguyên trên Cloud Run.

---

## 15. Nâng cấp Pha 8–11 (07/2026)

Bốn pha nâng cấp lớn sau đồ án gốc — toàn bộ **zero-retrain** (tri thức nằm ngoài trọng số):

| Pha | Tên | Nội dung chính |
|---|---|---|
| **8** | Trí tuệ đa chiều | Claim decomposition (tách claim phức hợp), query expansion VI→EN (glossary y khoa ~200 cặp), agentic loop 2-round + adjudication có cấu trúc khi 2 model bất đồng, hybrid retrieval BM25 (FTS5) + vector hợp nhất RRF, freshness + domain-trust scoring, fact_kb mở rộng 32→100+ mục (100% URL sống lúc merge) |
| **9** | Tai mắt real-time | `collector_service` (service compose thứ 6, :8002) + n8n scheduler: RSS ~90 báo VN, Google News keyword discovery, YouTube monitor, FB public scraper **có kiểm soát** (kill-switch `FB_SCRAPER_ENABLED` mặc định TẮT + circuit-breaker 3-challenge tự ngắt 24h), auto-analyze + alert khi spike tin giả |
| **10** | Ba khuôn mặt, mọi thiết bị | Adaptive UI 3 chế độ hiển thị (Người dân / Quản lý / Nghiên cứu — toggle localStorage, KHÔNG thêm vai RBAC), **PWA** cài được + offline shell (`/api` NetworkOnly — kết quả không bao giờ cache), mobile-first <768px (bottom-nav, touch ≥44px), **extension Chrome MV3** (bôi đen → kiểm tra → badge màu) |
| **11** | Bền vững 0đ | Tách `main.py` 2975→221 dòng thành routers/, budget Gemini theo vai (`free:2, manager:6, admin:10`), routing câu dễ → PhoBERT-only (`tier:"fast"`) + near-dup cache (−40% call LLM), deploy Google Cloud Run scale-to-zero, CONTRIBUTING + lộ trình tài trợ nonprofit |

Chi tiết ranh giới 3 chế độ hiển thị: **Người dân** = kết luận + khuyến nghị + ≤3 nguồn (không jargon); **Quản lý** = + đối chiếu nguồn/verdict + nhãn 3-trục + cờ nhất quán (hỗ trợ quyết định); **Nghiên cứu** = + RiskRadar + phân phối softmax + Captum IG (ML-internals).

---

<div align="center">

*VaccineNLP — Đồ án tốt nghiệp HUPH 2026. Hệ thống phát hiện thông tin sai lệch vaccine tiếng Việt với liêm chính nhận thức, đối chiếu bằng chứng và kháng nhiễu đối kháng.*

</div>
