"""MasriNLP Egyptian Arabic, Franco, and code-switched intent classification package."""

from __future__ import annotations

from src.intent.intent_classifier import (
    DEFAULT_CLASSICAL_INTENT_DIR,
    DEFAULT_TRANSFORMER_INTENT_DIR,
    IntentClassifier,
    IntentResult,
    create_intent_classifier,
    resolve_auto_intent_policy,
)
from src.intent.preprocessing import (
    make_intent_dedup_keys,
    normalize_for_intent_arabert,
    normalize_for_intent_classical,
)
from src.intent.scope_evaluator import (
    ACTIONABILITY_STATUSES,
    SCOPE_STATUS_AMBIGUOUS,
    SCOPE_STATUS_IN_SCOPE,
    SCOPE_STATUS_MULTI_INTENT,
    SCOPE_STATUS_NON_ACTIONABLE,
    SCOPE_STATUS_OUT_OF_SCOPE,
    SCOPE_STATUS_UNCERTAIN,
    ScopeAssessment,
    assess_intent_scope,
)
from src.intent.taxonomy import (
    ID_TO_INTENT,
    ID_TO_SCENARIO,
    INTENT_METADATA,
    INTENT_TO_ID,
    MASSIVE_INTENTS,
    MASSIVE_SCENARIOS,
    PREDICTION_STATUSES,
    PREDICTION_STATUS_AMBIGUOUS,
    PREDICTION_STATUS_CONFIDENT,
    PREDICTION_STATUS_LOW_CONFIDENCE,
    PREDICTION_STATUS_UNSUPPORTED,
    get_intent_spec,
)
from src.intent.transformer_classifier import TransformerIntentClassifier

__all__ = [
    "ACTIONABILITY_STATUSES",
    "DEFAULT_CLASSICAL_INTENT_DIR",
    "DEFAULT_TRANSFORMER_INTENT_DIR",
    "ID_TO_INTENT",
    "ID_TO_SCENARIO",
    "INTENT_METADATA",
    "INTENT_TO_ID",
    "IntentClassifier",
    "IntentResult",
    "MASSIVE_INTENTS",
    "MASSIVE_SCENARIOS",
    "PREDICTION_STATUSES",
    "PREDICTION_STATUS_AMBIGUOUS",
    "PREDICTION_STATUS_CONFIDENT",
    "PREDICTION_STATUS_LOW_CONFIDENCE",
    "PREDICTION_STATUS_UNSUPPORTED",
    "SCOPE_STATUS_AMBIGUOUS",
    "SCOPE_STATUS_IN_SCOPE",
    "SCOPE_STATUS_MULTI_INTENT",
    "SCOPE_STATUS_NON_ACTIONABLE",
    "SCOPE_STATUS_OUT_OF_SCOPE",
    "SCOPE_STATUS_UNCERTAIN",
    "ScopeAssessment",
    "TransformerIntentClassifier",
    "assess_intent_scope",
    "create_intent_classifier",
    "get_intent_spec",
    "make_intent_dedup_keys",
    "normalize_for_intent_arabert",
    "normalize_for_intent_classical",
    "resolve_auto_intent_policy",
]
