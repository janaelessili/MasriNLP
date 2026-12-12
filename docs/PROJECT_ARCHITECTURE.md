# MasriNLP — Complete System & NLP Pipeline Architecture

MasriNLP is a modular, locally hosted Egyptian Arabic and Franco-Arabic (Arabizi) natural language understanding system. Every inference request executes deterministic linguistic preprocessing followed by real, locally fine-tuned neural and classical ML models without external LLM API calls.

---

## 1. Complete MasriNLP System Architecture

```mermaid
flowchart LR
    U["User Browser (React 18 + Vite UI)"] -->|REST JSON over localhost| API["FastAPI Backend (:8000 /api/v1)"]
    CLI["Local Interactive CLI (scripts/demo_*.py)"] -->|Direct Python Call| ENG["MasriEngine Orchestrator (src/engine)"]
    API -->|Bounded Thread Pool Max 4+4| ENG
    ENG --> REG["ModelRegistry Singleton Cache"]
    ENG --> RM["ResourceManager (CUDA / CPU Guard)"]
    ENG --> PIPE["MasriNLPPipeline v2 (Detect -> CS -> Translit -> Norm)"]
    ENG --> SENT["SentimentClassifier (AraBERT / LogReg)"]
    ENG --> INT["IntentClassifier + ScopeEvaluator (AraBERT / LogReg)"]
    REG -.->|local_files_only=True| BYT5["models/byt5_short_expanded_v1"]
    REG -.->|local_files_only=True| SAR["models/sentiment/arabert_twitter"]
    REG -.->|local_files_only=True| IAR["models/intent/arabert_intent"]
    REG -.->|Optional Classical| SK["sklearn .joblib Pipelines"]
```

---

## 2. Unified NLP Processing Pipeline (`MasriEngine.analyze`)

```mermaid
flowchart TD
    IN["Raw Input Text (Max 2,000 Chars)"] --> VAL["Input Validation & NFC Code-Point Mapping"]
    VAL --> DET["LanguageDetector v2 (Token & Sentence Categories + Uncertainty)"]
    DET --> ROUTE{"Has Transliteratable Franco Spans?"}
    ROUTE -- Yes --> CS["CodeSwitchingHandler v2 (Protect English, URLs, Emails, Numbers, Emojis)"]
    ROUTE -- No (Arabic / English / Protected Only) --> SKIP["Skip ByT5 (Save ~165 ms CUDA Latency)"]
    CS --> BY["ByT5Transliterator (Chunked <= 180 Chars per Franco Span)"]
    CS --> PROCL["Attach Egyptian Proclitics (el- -> الـ, fel -> في الـ, lel -> للـ, bel -> بـالـ)"]
    BY --> MERGE["Order-Preserving Span Reconstruction"]
    PROCL --> MERGE
    SKIP --> NORM["EgyptianNormalizer (Conservative Display Mode)"]
    MERGE --> NORM
    NORM --> PAR{"Downstream Tasks Requested"}
    PAR -- sentiment --> S_BRANCH["Sentiment Pipeline"]
    PAR -- intent --> I_BRANCH["Intent + Scope Pipeline"]
    S_BRANCH --> OUT["Structured MasriEngine Response (schema_version 1.0.0)"]
    I_BRANCH --> OUT
```

---

## 3. Franco-to-Arabic Transliteration Workflow

```mermaid
flowchart LR
    T_IN["Input Text (e.g. zabat el alarm el sa3a 8)"] --> TOK["Whitespace & Punctuation Tokenizer (Original Offsets)"]
    TOK --> CLASS{"Token Classifier"}
    CLASS -->|Arabizi Digits / Franco Lexicon / Contextual Neighbors| FR["FRANCO Contiguous Chunk (<= 180 chars)"]
    CLASS -->|Valid English / Digraph Guard / Plurals| EN["ENGLISH (Protected Span)"]
    CLASS -->|URL, Email, Mention, Hashtag, Number, Emoji| ST["STRUCTURED (Protected Span)"]
    CLASS -->|Arabic Script / Ambiguous Word| PR["ARABIC / AMBIGUOUS (Preserved)"]
    FR --> PFX["Prepend Prompt: 'transliterate Franco to Egyptian Arabic: '"]
    PFX --> GEN["ByT5-small Expanded (FP32, Greedy num_beams=1, max_new_tokens=320)"]
    GEN --> RECON["Reconstruct Sentence + Proclitic Spacing (الـ alarm)"]
    EN --> RECON
    ST --> RECON
    PR --> RECON
    RECON --> FIN["Conservative Egyptian Display Normalization"]
```

---

## 4. Sentiment Classification Workflow

```mermaid
flowchart TD
    S_IN["Processed Egyptian Arabic Text (Normalized Output)"] --> BE{"Selected Backend"}
    BE -- transformer / auto (default) --> AB_PRE["AraBERT Twitter Preprocessing (Keep Negation/Contrast, [رابط]/[مستخدم]/[بريد], Isolate Emojis)"]
    BE -- classical --> CL_PRE["Classical Sentiment Preprocessing (Keep Negation/Contrast/Hashtags -> TF-IDF Word+Char)"]
    AB_PRE --> AB_FWD["AraBERTv02-Twitter 4-Class Softmax (max_len=128)"]
    CL_PRE --> CL_FWD["Logistic Regression predict_proba / Linear SVM decision_function"]
    AB_FWD --> GATE{"Uncertainty Gate (p_max >= 0.50 AND margin >= 0.12)"}
    CL_FWD --> CGATE{"Classical Margin Check (SVM margin >= 0.25 or prob/margin)"}
    GATE -- Pass --> CONF["Status: confident"]
    GATE -- Fail --> UNC["Status: uncertain (Elevates UI Advisory Banner)"]
    CGATE --> OUT_S["Emit POSITIVE / NEGATIVE / MIXED / OBJECTIVE + Raw Class Scores"]
    CONF --> OUT_S
    UNC --> OUT_S
```

---

## 5. Intent Recognition & Decoupled Scope Evaluation

```mermaid
flowchart TD
    I_IN["Processed Arabic / Code-Switched Utterance"] --> MODEL["AraBERTv02-Twitter Intent Classifier (60 MASSIVE Classes, 18 Scenarios)"]
    MODEL --> TOP3["Top-3 Candidates + Raw Softmax Scores + top1/margin Uncertainty Check"]
    TOP3 --> SCOPE["Decoupled ScopeEvaluator (OOD Regex, Negation Decline, Informational Cues, Multi-Intent Connectors)"]
    SCOPE --> DEC{"Scope Status Decision"}
    DEC -- in_scope_candidate --> ACT["is_actionable_candidate = true (Advisory Only; Zero External Execution)"]
    DEC -- possible_out_of_scope --> BLOCK1["is_actionable_candidate = false (Elevate Out-of-Scope Card Above Raw Top-1)"]
    DEC -- non_actionable_candidate --> BLOCK2["is_actionable_candidate = false (Negated / Statement)"]
    DEC -- ambiguous / uncertain / possible_multi_intent --> WARN["Flag Ambiguity / Multi-Intent + Preserve Raw Candidates in Expandable Panel"]
```

---

## 6. Frontend–Backend Integration Architecture

```mermaid
sequenceDiagram
    participant UI as React 18 SPA (:5173)
    participant Hook as useInferenceRequest (AbortController)
    participant API as FastAPI (:8000/api/v1)
    participant Svc as InferenceService (Bounded 4+4 Gate)
    participant Eng as MasriEngine

    UI->>API: GET /api/v1/health & /ready (Poll / Banner Check)
    API-->>UI: {ready: true, components: unloaded_lazy | loaded}
    UI->>Hook: User submits Analyze (text, tasks, device, backends)
    Hook->>API: POST /api/v1/analyze (Content-Type: application/json)
    API->>Svc: Validate Pydantic Allowlists & Input <= 2,000 Chars
    alt Queue Full (> 4 Active + 4 Queued)
        API-->>UI: HTTP 503 server_overloaded
    else Slot Acquired
        Svc->>Eng: anyio.to_thread.run_sync(eng.analyze)
        Eng-->>Svc: Versioned Result + Timing + Fallbacks
        Svc-->>API: Serialized JSON Response (Zero PII Logged)
        API-->>UI: HTTP 200 Result -> 7-Tier Workspace Render
    end
```

---

## 7. Model Lifecycle & Bounded GPU Memory Execution

```mermaid
stateDiagram-v2
    [*] --> unloaded_lazy: FastAPI Lifespan Startup (~0.2 ms, 0 VRAM)
    unloaded_lazy --> loading: First Request Needing Component (Thread RLock)
    loading --> loaded_cuda: CUDA Available & Free VRAM >= 700 MiB (Singletons Kept Warm)
    loading --> loaded_cpu: device="cpu" OR CUDA Unavailable/Low VRAM (Fallback Event Recorded)
    loading --> failed: Missing Local Safetensors/Config
    loaded_cuda --> loaded_cuda: Reused Across All Requests (load_count = 1; Peak ~2.23 GiB Alloc / 6.14 GiB)
    loaded_cpu --> loaded_cpu: Reused Across All Requests (load_count = 1)
    loaded_cuda --> unloaded_lazy: Shutdown Release + torch.cuda.empty_cache()
    loaded_cpu --> unloaded_lazy: Shutdown Release + gc.collect()
```

For full REST schema contracts and endpoint specifications, see [API_REFERENCE.md](API_REFERENCE.md), [BACKEND_ARCHITECTURE.md](BACKEND_ARCHITECTURE.md), and [FRONTEND_ARCHITECTURE.md](FRONTEND_ARCHITECTURE.md).
