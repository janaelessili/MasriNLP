"""Linguistic and confidence-aware actionability & scope assessment separate from MASSIVE IDs."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SCOPE_STATUS_IN_SCOPE = "in_scope_candidate"
SCOPE_STATUS_UNCERTAIN = "uncertain"
SCOPE_STATUS_AMBIGUOUS = "ambiguous"
SCOPE_STATUS_OUT_OF_SCOPE = "possible_out_of_scope"
SCOPE_STATUS_MULTI_INTENT = "possible_multi_intent"
SCOPE_STATUS_NON_ACTIONABLE = "non_actionable_candidate"

ACTIONABILITY_STATUSES: Tuple[str, ...] = (
    SCOPE_STATUS_IN_SCOPE,
    SCOPE_STATUS_UNCERTAIN,
    SCOPE_STATUS_AMBIGUOUS,
    SCOPE_STATUS_OUT_OF_SCOPE,
    SCOPE_STATUS_MULTI_INTENT,
    SCOPE_STATUS_NON_ACTIONABLE,
)

# Conservative domain-general cues clearly outside AmazonScience/massive 60-intent scope
_OOD_DOMAIN_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "ood_banking_or_tax",
        re.compile(
            r"(?:حساب\s*بنك|تحويل\s*(?:أموال|بنك|فلوس)|كريدت\s*كارد|credit\s*card|billing\s*statement|"
            r"الضرايب|الإقرار\s*الضريبي|إقرار\s*ضريبي|bank\s*transfer|حسابي\s*البنكي)",
            re.IGNORECASE,
        ),
    ),
    (
        "ood_medical_dosage",
        re.compile(
            r"(?:جرعة\s*دواء|أخد\s*دواء|وصفة\s*طبية|روشتة|علاج\s+ل[ـ\s]|dosage|prescription)",
            re.IGNORECASE,
        ),
    ),
    (
        "ood_account_password_or_gov",
        re.compile(
            r"(?:كلمة\s*السر|كلمه\s*السر|باسورد|password\s*reset|reset.*password|تغيير\s*الـ?\s*password|"
            r"a8ayar\s*el\s*password|باسبور|جواز\s*سفر|الشهر\s*العقاري)",
            re.IGNORECASE,
        ),
    ),
    (
        "ood_coding_or_legal_pdf",
        re.compile(
            r"(?:كود\s*python|pandas|keyerror|stacktrace|traceback|عقد\s*الشق[ةه].*whatsapp|"
            r"eb3atly\s+pdf|write\s+python\s+code)",
            re.IGNORECASE,
        ),
    ),
)

# Explicit contrastive non-action clauses (e.g., negative opinion stating user is NOT querying)
_CONTRASTIVE_NON_REQUEST_RE = re.compile(
    r"(?:(?:بس|لكن|ولكن)\s+(?:أنا\s+)?(?:مش|ما)\s*(?:بسأل|هسأل|عايز|عايزة|محتاج|محتاجة|بدور|هبعت|هطلب|ناوي|نويت|أشتري|اشترى)|"
    r"مفيش\s+داعي\s+(?:ل|ن)|مافيش\s+داعي|مش\s+(?:عايز|عايزة|محتاج|محتاجة)\s+(?:أحجز|أسأل|وصفة|طلب|توصيات)|"
    r"bas\s+(?:msh|mesh)\s+(?:3ayez|3ayza|me7tag|hab3at|bas2al|ashtery)|"
    r"خلاص\s+وصلت\s+البيت\s+ومش\s+محتاج)",
    re.IGNORECASE,
)

# Casual social chitchat / reflections lacking assistant tool verbs
_CASUAL_CHITCHAT_RE = re.compile(
    r"(?:صباح\s*الفل|تصبح\s*على\s*خير|الحمد\s*لله\s+يا\s+صاحبي|شكرا\s+جدا\s+على\s+تعبك|"
    r"كان\s+يوم\s+طويل|الواحد\s+تعبان\s+من\s+كتر|ezayak\s+ya\s+sa7by|mabsoot\s+awy\s+eny\s+khalast)",
    re.IGNORECASE,
)

# Imperative / interrogative action markers to avoid falsely rejecting real short commands
_COMMAND_OR_QUERY_TOKENS = frozenset(
    {
        "صحيني", "صحينى", "اضبط", "الغي", "امسح", "احذف", "وريني", "ورينى", "ابعت", "ابعتي",
        "ضيف", "ضيفلي", "سجل", "شغل", "افتح", "افتحلي", "طفي", "اطفي", "اقفل", "علي", "وطي",
        "اكتم", "وقف", "احجز", "احجزلي", "اطلب", "اطلبلي", "حط", "اقرالي", "قولي", "احسبلي",
        "اقترحلي", "رشحلي", "ترجم", "حول", "شيكلي", "نزل", "اعمل", "اعملي",
        "كم", "كام", "متى", "إمتى", "امتى", "أين", "فين", "إيه", "ايه", "هل", "كيف", "عامل",
        "alarm", "set", "cancel", "play", "open", "turn", "book", "order", "check", "send", "add",
        "remove", "dim", "mute", "weather", "time", "news",
        "sa7eeny", "elghy", "emsa7", "eb3at", "shaghal", "efta7", "efta7ly", "a2fel", "tafy",
        "3aly", "waty", "ektem", "e7gezly", "otlobly", "wareeny", "e2raly", "olly", "7awel", "zabot",
    }
)

# Coordinated multi-action domains (`pattern_group_name`, `regex`)
_ACTION_CLAUSE_GROUPS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("alarm", re.compile(r"(?:صحيني|منبه|alarm|sa7eeny|monabeh)", re.IGNORECASE)),
    ("lights_iot", re.compile(r"(?:طفي\s+النور|افتح\s+النور|اقفل\s+النور|dim\s+.*light|lights?|اللمبة)", re.IGNORECASE)),
    ("weather", re.compile(r"(?:الطقس|الجو\s+عامل|weather|gaw\s+bokra)", re.IGNORECASE)),
    ("email", re.compile(r"(?:ابعت(?:ي)?\s*(?:الـ?\s*)?(?:إيميل|ايميل|email)|eb3at\s+email)", re.IGNORECASE)),
    ("music_radio", re.compile(r"(?:شغل\s*(?:أغاني|راديو|spotify|موسيقى)|shaghal\s+(?:spotify|aghany))", re.IGNORECASE)),
    ("volume", re.compile(r"(?:علي\s+الصوت|وطي\s+الصوت|اكتم\s+الصوت|اعلي\s+الصوت)", re.IGNORECASE)),
    ("lists", re.compile(r"(?:ضيف\s+.*قايم|حط\s+.*قايم)", re.IGNORECASE)),
    ("taxi", re.compile(r"(?:احجزلي\s*(?:أوبر|تاكسي)|e7gezly\s+uber)", re.IGNORECASE)),
    ("calendar", re.compile(r"(?:امسح\s+اجتماع|ضيف\s+.*meeting|calendar)", re.IGNORECASE)),
    ("news", re.compile(r"(?:اقرالي\s+آخر\s+الأخبار|أخبار)", re.IGNORECASE)),
    ("coffee", re.compile(r"(?:قهوة|coffee)", re.IGNORECASE)),
    ("takeaway", re.compile(r"(?:اطلب(?:لي)?\s+بيتزا|otlobly\s+pizza)", re.IGNORECASE)),
    ("datetime", re.compile(r"(?:الساعة\s+كام)", re.IGNORECASE)),
    ("traffic", re.compile(r"(?:الطريق.*زحمة|traffic)", re.IGNORECASE)),
)


@dataclass(frozen=True)
class ScopeAssessment:
    """Structured actionability/scope evaluation decoupled from MASSIVE class IDs."""

    scope_status: str
    is_actionable_candidate: bool
    evidence: Tuple[str, ...]
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scope_status": self.scope_status,
            "is_actionable_candidate": self.is_actionable_candidate,
            "evidence": list(self.evidence),
            "warnings": list(self.warnings),
        }


def assess_intent_scope(
    *,
    original_text: str,
    processed_text: str,
    detected_language: str,
    token_spans: Sequence[Dict[str, Any]] | Sequence[Any],
    top_intents: Sequence[Dict[str, Any]],
    score_type: str,
    model_prediction_status: str,
    conf_threshold: float,
    margin_threshold: float,
) -> ScopeAssessment:
    """Assess whether an utterance is a likely single-intent actionable query, ambiguous,
    multi-intent, non-actionable, or possible out-of-scope — never executing external actions.
    """
    combined = f"{original_text} {processed_text}".strip()
    evidence: List[str] = []
    warnings: List[str] = []

    top1_score = float(top_intents[0]["score"]) if top_intents else 0.0
    top2_score = float(top_intents[1]["score"]) if len(top_intents) > 1 else 0.0
    margin = top1_score - top2_score
    top1_scenario = str(top_intents[0]["scenario"]) if top_intents else ""
    top2_scenario = str(top_intents[1]["scenario"]) if len(top_intents) > 1 else ""

    # 1. Explicit language/script support gate
    if detected_language in {"english", "structured_only", "unknown", "empty"}:
        evidence.append(f"detected_language:{detected_language}")
        warnings.append(
            f"Unsupported or non-Arabic language profile '{detected_language}'; MASSIVE model trained on ar-SA only."
        )
        return ScopeAssessment(
            scope_status=SCOPE_STATUS_OUT_OF_SCOPE,
            is_actionable_candidate=False,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    # 2. High-precision unsupported domain markers (bank, medical, coding, government/password)
    for ev_tag, pat in _OOD_DOMAIN_PATTERNS:
        if pat.search(combined):
            evidence.append(ev_tag)
            warnings.append(
                "Input references a topic/task outside the 60-intent assistant taxonomy; closed-set top intent may not apply."
            )
            return ScopeAssessment(
                scope_status=SCOPE_STATUS_OUT_OF_SCOPE,
                is_actionable_candidate=False,
                evidence=tuple(evidence),
                warnings=tuple(warnings),
            )

    # 3. Contrastive non-actionable statements & casual chitchat
    if _CONTRASTIVE_NON_REQUEST_RE.search(original_text) or _CONTRASTIVE_NON_REQUEST_RE.search(processed_text):
        evidence.append("contrastive_non_request_negation")
        warnings.append(
            "Statement expresses a sentiment/comment or explicitly declines an assistant request (`non_actionable_candidate`)."
        )
        return ScopeAssessment(
            scope_status=SCOPE_STATUS_NON_ACTIONABLE,
            is_actionable_candidate=False,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    if _CASUAL_CHITCHAT_RE.search(original_text) or (
        top1_scenario == "general" and not any(w.lower() in _COMMAND_OR_QUERY_TOKENS for w in processed_text.split())
    ):
        if _CASUAL_CHITCHAT_RE.search(original_text) or top1_scenario == "general":
            evidence.append(
                "casual_chitchat_marker" if _CASUAL_CHITCHAT_RE.search(original_text) else "general_non_tool_scenario"
            )
            warnings.append(
                "Input resembles conversational chitchat or commentary without an executable single assistant command."
            )
            return ScopeAssessment(
                scope_status=SCOPE_STATUS_NON_ACTIONABLE,
                is_actionable_candidate=False,
                evidence=tuple(evidence),
                warnings=tuple(warnings),
            )

    # 4. Multi-intent coordination detection (`و` / `,` + distinct scenario clauses)
    has_coord_conj = bool(re.search(r"(?:\sو\s|\s+و(?=[أ-ي])|\sw\s|\band\b|\bthen\b|،)", f" {combined} ", re.IGNORECASE))
    matched_groups = [name for name, pat in _ACTION_CLAUSE_GROUPS if pat.search(combined)]
    if has_coord_conj and len(matched_groups) >= 2:
        evidence.append(f"multi_domain_action_cues:{'+'.join(matched_groups[:3])}")
        if len(top_intents) > 1 and top2_scenario != top1_scenario and top2_score >= 0.04:
            evidence.append(f"secondary_scenario_candidate:{top_intents[1]['intent']}")
        warnings.append(
            "Utterance appears to contain multiple distinct requested actions; closed-set Top-1 captures at most one intent. Inspect top_intents."
        )
        return ScopeAssessment(
            scope_status=SCOPE_STATUS_MULTI_INTENT,
            is_actionable_candidate=True,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    # 5. Ambiguity check: short underspecified fragments OR tight Top-1/Top-2 margin
    word_tokens: List[str] = []
    for sp in token_spans:
        if isinstance(sp, dict):
            cat = sp.get("category", "")
            txt = sp.get("text", "")
        else:
            cat = getattr(getattr(sp, "category", None), "value", "")
            txt = getattr(sp, "text", "")
        if cat not in {"PUNCTUATION", "EMOJI"} and txt:
            word_tokens.append(txt)
    if not word_tokens:
        word_tokens = processed_text.split()

    lower_words = {w.lower().strip("؟?!.,") for w in word_tokens}
    has_command_or_query = bool(lower_words & _COMMAND_OR_QUERY_TOKENS)

    if model_prediction_status == "ambiguous" or (
        score_type in {"softmax_probability", "predict_proba", "decision_function"} and margin < margin_threshold
    ):
        evidence.append(f"small_score_margin:{margin:.4f}<{margin_threshold:.2f}")
        warnings.append("Top-2 candidate intents have a narrow score margin; request may be ambiguous.")
        return ScopeAssessment(
            scope_status=SCOPE_STATUS_AMBIGUOUS,
            is_actionable_candidate=False,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    # Single bare noun / non-command fragment without imperative/question word
    non_det_words = [w for w in lower_words if w not in {"el", "wel", "ال", "في", "من", "على", "please"}]
    if len(non_det_words) <= 2 and not has_command_or_query:
        evidence.append(f"underspecified_short_fragment:{len(non_det_words)}_words_no_command")
        warnings.append("Short fragment without an explicit verb or question word; intent is underspecified (`ambiguous`).")
        return ScopeAssessment(
            scope_status=SCOPE_STATUS_AMBIGUOUS,
            is_actionable_candidate=False,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    # 6. Low-confidence model score (uncalibrated threshold check)
    if model_prediction_status == "low_confidence" or (
        score_type in {"softmax_probability", "predict_proba"} and top1_score < conf_threshold
    ):
        evidence.append(f"low_uncalibrated_score:{top1_score:.4f}<{conf_threshold:.2f}")
        warnings.append(
            "Model confidence score is below threshold (scores are uncalibrated); treat predicted intent cautiously."
        )
        return ScopeAssessment(
            scope_status=SCOPE_STATUS_UNCERTAIN,
            is_actionable_candidate=False,
            evidence=tuple(evidence),
            warnings=tuple(warnings),
        )

    evidence.append("actionable_single_intent_cues")
    return ScopeAssessment(
        scope_status=SCOPE_STATUS_IN_SCOPE,
        is_actionable_candidate=True,
        evidence=tuple(evidence),
        warnings=tuple(warnings),
    )
