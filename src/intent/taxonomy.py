"""Official AmazonScience/massive 60-intent & 18-scenario taxonomy with bilingual labels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

MASSIVE_SCENARIOS: Tuple[str, ...] = (
    "social",
    "transport",
    "calendar",
    "play",
    "news",
    "datetime",
    "recommendation",
    "email",
    "iot",
    "general",
    "audio",
    "lists",
    "qa",
    "cooking",
    "takeaway",
    "music",
    "alarm",
    "weather",
)

MASSIVE_INTENTS: Tuple[str, ...] = (
    "datetime_query",
    "iot_hue_lightchange",
    "transport_ticket",
    "takeaway_query",
    "qa_stock",
    "general_greet",
    "recommendation_events",
    "music_dislikeness",
    "iot_wemo_off",
    "cooking_recipe",
    "qa_currency",
    "transport_traffic",
    "general_quirky",
    "weather_query",
    "audio_volume_up",
    "email_addcontact",
    "takeaway_order",
    "email_querycontact",
    "iot_hue_lightup",
    "recommendation_locations",
    "play_audiobook",
    "lists_createoradd",
    "news_query",
    "alarm_query",
    "iot_wemo_on",
    "general_joke",
    "qa_definition",
    "social_query",
    "music_settings",
    "audio_volume_other",
    "calendar_remove",
    "iot_hue_lightdim",
    "calendar_query",
    "email_sendemail",
    "iot_cleaning",
    "audio_volume_down",
    "play_radio",
    "cooking_query",
    "datetime_convert",
    "qa_maths",
    "iot_hue_lightoff",
    "iot_hue_lighton",
    "transport_query",
    "music_likeness",
    "email_query",
    "play_music",
    "audio_volume_mute",
    "social_post",
    "alarm_set",
    "qa_factoid",
    "calendar_set",
    "play_game",
    "alarm_remove",
    "lists_remove",
    "transport_taxi",
    "recommendation_movies",
    "iot_coffee",
    "music_query",
    "play_podcasts",
    "lists_query",
)

INTENT_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(MASSIVE_INTENTS)}
ID_TO_INTENT: Dict[int, str] = {idx: name for idx, name in enumerate(MASSIVE_INTENTS)}
SCENARIO_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(MASSIVE_SCENARIOS)}
ID_TO_SCENARIO: Dict[int, str] = {idx: name for idx, name in enumerate(MASSIVE_SCENARIOS)}

# Prediction status flags kept strictly separate from the 60 official MASSIVE intent IDs
PREDICTION_STATUS_CONFIDENT = "confident"
PREDICTION_STATUS_LOW_CONFIDENCE = "low_confidence"
PREDICTION_STATUS_AMBIGUOUS = "ambiguous"
PREDICTION_STATUS_UNSUPPORTED = "unsupported_language"
PREDICTION_STATUSES: Tuple[str, ...] = (
    PREDICTION_STATUS_CONFIDENT,
    PREDICTION_STATUS_LOW_CONFIDENCE,
    PREDICTION_STATUS_AMBIGUOUS,
    PREDICTION_STATUS_UNSUPPORTED,
)

# Phase 06 decoupled actionability / scope statuses (orthogonal to the 60 MASSIVE label IDs)
from src.intent.scope_evaluator import (
    ACTIONABILITY_STATUSES,
    SCOPE_STATUS_AMBIGUOUS,
    SCOPE_STATUS_IN_SCOPE,
    SCOPE_STATUS_MULTI_INTENT,
    SCOPE_STATUS_NON_ACTIONABLE,
    SCOPE_STATUS_OUT_OF_SCOPE,
    SCOPE_STATUS_UNCERTAIN,
)


@dataclass(frozen=True)
class IntentLabelSpec:
    intent_id: int
    intent: str
    scenario_id: int
    scenario: str
    intent_english: str
    intent_arabic: str


SCENARIO_BILINGUAL_LABELS: Dict[str, Tuple[str, str]] = {
    "social": ("Social Media", "التواصل الاجتماعي"),
    "transport": ("Transport & Mobility", "المواصلات والتنقل"),
    "calendar": ("Calendar & Events", "التقويم والمواعيد"),
    "play": ("Media Playback", "تشغيل الوسائط"),
    "news": ("News & Current Affairs", "الأخبار"),
    "datetime": ("Date & Time", "التاريخ والوقت"),
    "recommendation": ("Recommendations", "الاقتراحات والتوصيات"),
    "email": ("Email & Contacts", "البريد الإلكتروني وجهات الاتصال"),
    "iot": ("Smart Home (IoT)", "المنزل الذكي"),
    "general": ("General Conversation", "المحادثة العامة"),
    "audio": ("Audio & Volume Control", "التحكم في الصوت"),
    "lists": ("To-Do & Shopping Lists", "القوائم والمهام"),
    "qa": ("Question Answering", "الأسئلة والمعلومات"),
    "cooking": ("Cooking & Recipes", "الطبخ والوصفات"),
    "takeaway": ("Takeaway & Food Delivery", "طلبات الطعام"),
    "music": ("Music Preferences & Control", "الموسيقى"),
    "alarm": ("Alarms", "المنبهات"),
    "weather": ("Weather Forecast", "الطقس"),
}

# Verified 1-to-1 intent -> (scenario, english_label, arabic_label) matching MASSIVE ar-SA
_RAW_INTENT_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("datetime_query", "datetime", "Query Date or Time", "استعلام عن الوقت أو التاريخ"),
    ("iot_hue_lightchange", "iot", "Change Smart Light Color", "تغيير لون الإضاءة الذكية"),
    ("transport_ticket", "transport", "Book Transport Ticket", "حجز تذكرة مواصلات"),
    ("takeaway_query", "takeaway", "Check Food Delivery Status", "استعلام عن طلب الطعام"),
    ("qa_stock", "qa", "Query Stock Prices", "استعلام عن أسعار الأسهم"),
    ("general_greet", "general", "Greeting", "تحية عامة"),
    ("recommendation_events", "recommendation", "Event Recommendations", "اقتراح فعاليات وأحداث"),
    ("music_dislikeness", "music", "Dislike Song or Music", "عدم الإعجاب بالأغنية"),
    ("iot_wemo_off", "iot", "Turn Off Smart Plug", "إطفاء المقبس الذكي"),
    ("cooking_recipe", "cooking", "Find Cooking Recipe", "البحث عن وصفة طبخ"),
    ("qa_currency", "qa", "Currency Exchange & Conversion", "تحويل واستعلام العملات"),
    ("transport_traffic", "transport", "Check Traffic Conditions", "استعلام عن حالة المرور"),
    ("general_quirky", "general", "General Small Talk", "محادثة عامة أو تعليق عابر"),
    ("weather_query", "weather", "Weather Forecast Query", "استعلام عن حالة الطقس"),
    ("audio_volume_up", "audio", "Increase Volume", "رفع مستوى الصوت"),
    ("email_addcontact", "email", "Add Email Contact", "إضافة جهة اتصال بريدية"),
    ("takeaway_order", "takeaway", "Order Takeaway Food", "طلب طعام دليفري"),
    ("email_querycontact", "email", "Search Contacts", "البحث في جهات الاتصال"),
    ("iot_hue_lightup", "iot", "Increase Light Brightness", "زيادة سطوع الإضاءة"),
    ("recommendation_locations", "recommendation", "Place & Restaurant Recommendations", "اقتراح أماكن ومطاعم"),
    ("play_audiobook", "play", "Play Audiobook", "تشغيل كتاب صوتي"),
    ("lists_createoradd", "lists", "Create or Add to List", "إنشاء قائمة أو إضافة عنصر"),
    ("news_query", "news", "News Headlines Query", "استعلام عن الأخبار"),
    ("alarm_query", "alarm", "Query Active Alarms", "استعلام عن المنبهات"),
    ("iot_wemo_on", "iot", "Turn On Smart Plug", "تشغيل المقبس الذكي"),
    ("general_joke", "general", "Tell a Joke", "طلب نكتة"),
    ("qa_definition", "qa", "Word or Concept Definition", "تعريف كلمة أو مصطلح"),
    ("social_query", "social", "Check Social Media Updates", "استعلام عن منشورات التواصل"),
    ("music_settings", "music", "Adjust Music Settings", "ضبط إعدادات الموسيقى"),
    ("audio_volume_other", "audio", "Other Audio & Volume Settings", "إعدادات صوت أخرى"),
    ("calendar_remove", "calendar", "Remove Calendar Event", "حذف موعد من التقويم"),
    ("iot_hue_lightdim", "iot", "Dim Smart Lights", "خفض سطوع الإضاءة"),
    ("calendar_query", "calendar", "Query Calendar Events", "استعلام عن المواعيد والتقويم"),
    ("email_sendemail", "email", "Send Email", "إرسال بريد إلكتروني"),
    ("iot_cleaning", "iot", "Start Smart Vacuum / Cleaning", "تشغيل التنظيف الذكي"),
    ("audio_volume_down", "audio", "Decrease Volume", "خفض مستوى الصوت"),
    ("play_radio", "play", "Play Radio Station", "تشغيل الراديو"),
    ("cooking_query", "cooking", "Cooking Question", "سؤال عن الطبخ"),
    ("datetime_convert", "datetime", "Convert Timezone or Date", "تحويل الوقت أو المنطقة الزمنية"),
    ("qa_maths", "qa", "Math Calculation", "عملية حسابية"),
    ("iot_hue_lightoff", "iot", "Turn Off Smart Lights", "إطفاء الإضاءة الذكية"),
    ("iot_hue_lighton", "iot", "Turn On Smart Lights", "تشغيل الإضاءة الذكية"),
    ("transport_query", "transport", "Query Public Transit & Routes", "استعلام عن المواصلات والطريق"),
    ("music_likeness", "music", "Like or Favorite Music", "الإعجاب بالموسيقى"),
    ("email_query", "email", "Check or Search Emails", "قراءة أو البحث في البريد"),
    ("play_music", "play", "Play Music or Song", "تشغيل موسيقى أو أغنية"),
    ("audio_volume_mute", "audio", "Mute Audio", "كتم الصوت"),
    ("social_post", "social", "Publish Social Media Post", "نشر منشور على التواصل"),
    ("alarm_set", "alarm", "Set Alarm", "ضبط منبه"),
    ("qa_factoid", "qa", "General Knowledge Question", "سؤال معلومات عامة"),
    ("calendar_set", "calendar", "Add Calendar Event or Reminder", "إضافة موعد أو تذكير في التقويم"),
    ("play_game", "play", "Play a Game", "تشغيل لعبة"),
    ("alarm_remove", "alarm", "Cancel or Remove Alarm", "إلغاء أو حذف منبه"),
    ("lists_remove", "lists", "Remove Item from List", "حذف عنصر من قائمة"),
    ("transport_taxi", "transport", "Book Taxi or Ride", "حجز تاكسي أو رحلة"),
    ("recommendation_movies", "recommendation", "Movie Recommendations", "اقتراح أفلام"),
    ("iot_coffee", "iot", "Brew Coffee (Smart Maker)", "تحضير القهوة بالماكينة الذكية"),
    ("music_query", "music", "Query Current Song or Artist", "استعلام عن الأغنية أو الموسيقى"),
    ("play_podcasts", "play", "Play Podcast Episode", "تشغيل بودكاست"),
    ("lists_query", "lists", "View or Query Lists", "عرض أو استعلام القوائم"),
)

assert tuple(x[0] for x in _RAW_INTENT_SPECS) == MASSIVE_INTENTS

INTENT_METADATA: Dict[str, IntentLabelSpec] = {
    intent: IntentLabelSpec(
        intent_id=INTENT_TO_ID[intent],
        intent=intent,
        scenario_id=SCENARIO_TO_ID[scenario],
        scenario=scenario,
        intent_english=en_label,
        intent_arabic=ar_label,
    )
    for intent, scenario, en_label, ar_label in _RAW_INTENT_SPECS
}


def get_intent_spec(intent_name: str) -> IntentLabelSpec:
    """Return verified official MASSIVE intent metadata and bilingual labels."""
    if intent_name not in INTENT_METADATA:
        raise ValueError(f"Unknown MASSIVE intent label: {intent_name!r}")
    return INTENT_METADATA[intent_name]
