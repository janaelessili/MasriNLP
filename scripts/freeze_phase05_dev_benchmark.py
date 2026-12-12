"""Create and freeze the 136-example Egyptian Arabic, Franco, CS, and OOD Phase 05 dev benchmark."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.intent.taxonomy import INTENT_METADATA

BENCH_PATH = PROJECT_ROOT / "data" / "custom" / "phase05_intent_dev_benchmark.json"
MANIFEST_PATH = PROJECT_ROOT / "data" / "custom" / "phase05_intent_dev_benchmark.manifest.json"


def _in_scope(
    idx: int,
    text: str,
    input_mode: str,
    intent: str,
    *,
    pair_id: str = "",
    phenomena: List[str] | None = None,
    notes: str = "",
) -> Dict[str, Any]:
    spec = INTENT_METADATA[intent]
    return {
        "id": f"int_dev_{idx:03d}",
        "pair_id": pair_id,
        "text": text,
        "input_mode": input_mode,
        "scope": "in_scope",
        "official_intent": spec.intent,
        "official_intent_id": spec.intent_id,
        "official_scenario": spec.scenario,
        "candidate_intents": [spec.intent],
        "phenomena": phenomena or [input_mode],
        "notes": notes,
    }


def _special(
    idx: int,
    text: str,
    input_mode: str,
    scope: str,
    candidate_intents: List[str],
    phenomena: List[str],
    notes: str,
) -> Dict[str, Any]:
    for c in candidate_intents:
        if c not in INTENT_METADATA:
            raise ValueError(f"Unknown candidate intent {c!r}")
    return {
        "id": f"int_dev_{idx:03d}",
        "pair_id": "",
        "text": text,
        "input_mode": input_mode,
        "scope": scope,
        "official_intent": None,
        "official_intent_id": None,
        "official_scenario": None,
        "candidate_intents": candidate_intents,
        "phenomena": phenomena,
        "notes": notes,
    }


def build_benchmark_items() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    idx = 1

    # 1. 24 Parallel Egyptian Arabic <-> Egyptian Franco pairs (48 items) across diverse intents
    parallel_pairs = [
        ("pair_01", "alarm_set", "صحيني الساعة سبعة الصبح بكرة ضروري", "sa7eeny el sa3a 7 el sob7 bokra darory", "Egyptian alarm setting"),
        ("pair_02", "alarm_remove", "الغي المنبه بتاع الساعة ستة الفجر", "elghy el monabeh bta3 el sa3a 6 el fagr", "Egyptian alarm cancellation"),
        ("pair_03", "alarm_query", "وريني المنبهات اللي شغالة دلوقتي", "wareeny el monabehat elly shaghala delwa2ty", "Check active alarms"),
        ("pair_04", "weather_query", "الجو عامل إيه بكرة في إسكندرية؟", "el gaw 3amel eh bokra fy eskenderia?", "Egyptian weather forecast"),
        ("pair_05", "datetime_query", "الساعة كام دلوقتي والتاريخ إيه النهاردة؟", "el sa3a kam delwa2ty wel tareekh eh el naharda?", "Current time & date"),
        ("pair_06", "calendar_set", "ضيفلي معاد مع الدكتور يوم التلات الساعة خمسة", "deefly ma3ad ma3 el doctor yom el talat el sa3a 5", "Set appointment"),
        ("pair_07", "calendar_query", "عندي مواعيد إيه النهاردة بعد الضهر؟", "3andy mawa3eed eh el naharda ba3d el dohr?", "Query schedule"),
        ("pair_08", "calendar_remove", "امسح اجتماع يوم الخميس من التقويم", "emsa7 egtema3 yom el khamees men el taqweem", "Remove meeting"),
        ("pair_09", "play_music", "شغل أغاني عمرو دياب القديمة", "shaghal aghany 3amr diab el adeema", "Play music artist"),
        ("pair_10", "play_radio", "افتح راديو نجوم إف إم دلوقتي", "efta7 radio nogoum fm delwa2ty", "Play local Egyptian radio"),
        ("pair_11", "audio_volume_up", "علي الصوت شوية مش سامع حاجة", "3aly el sot shwaya msh same3 7aga", "Volume up colloquial"),
        ("pair_12", "audio_volume_down", "وطي الصوت شوية الدوشة عالية أوي", "waty el sot shwaya el dawsha 3alya awy", "Volume down colloquial"),
        ("pair_13", "audio_volume_mute", "اكتم الصوت خالص دلوقتي", "ektem el sot khales delwa2ty", "Mute volume"),
        ("pair_14", "iot_hue_lighton", "افتحلي نور أوضة النوم لو سمحت", "efta7ly noor odet el nom law sama7t", "Turn on bedroom light"),
        ("pair_15", "iot_hue_lightoff", "طفي النور بتاع الصالة خلاص هننام", "tafy el noor bta3 el sala khalas hanam", "Turn off living room light"),
        ("pair_16", "iot_coffee", "اعملي فنجان قهوة مظبوط على الماكينة", "e3mely fengan ahwa mazboot 3al makana", "Make smart coffee"),
        ("pair_17", "takeaway_order", "اطلبلي بيتزا مارجريتا كبيرة دليفري", "otlobly pizza margherita kebeera delivery", "Order food delivery"),
        ("pair_18", "takeaway_query", "الأكل اللي طلبته هيوصل إمتى؟", "el akl elly talabto hayewsal emta?", "Track food delivery"),
        ("pair_19", "transport_taxi", "احجزلي تاكسي يوديني محطة رمسيس", "e7gezly taxi yewadeeny ma7atet ramses", "Book taxi to Ramses"),
        ("pair_20", "transport_traffic", "طريق الدائري زحمة دلوقتي ولا فاضي؟", "taree2 el da2ery za7ma delwa2ty wala fady?", "Traffic check Cairo ring road"),
        ("pair_21", "lists_createoradd", "حط عيش ولبن في قايمة الطلبات", "7ot 3eesh w laban fy ayemet el talabat", "Add groceries to list"),
        ("pair_22", "lists_query", "اقرالي قايمة المشتريات بتاعتي فيها إيه", "e2raly ayemet el moshtarayat bta3ty feeha eh", "Query shopping list"),
        ("pair_23", "qa_currency", "الدولار بكام مصري النهاردة؟", "el dollar bekamm masry el naharda?", "Egyptian currency query"),
        ("pair_24", "news_query", "قولي آخر أخبار الكورة وماتش الأهلي", "olly akher akhbar el kora w match el ahly", "Egyptian sports news query"),
    ]
    for pid, intent, ar_txt, fr_txt, note in parallel_pairs:
        items.append(_in_scope(idx, ar_txt, "arabic", intent, pair_id=pid, phenomena=["egyptian_arabic", "parallel_pair"], notes=note))
        idx += 1
        items.append(_in_scope(idx, fr_txt, "franco", intent, pair_id=pid, phenomena=["egyptian_franco", "parallel_pair"], notes=note))
        idx += 1

    # 2. 16 Arabic-English code-switched in-scope examples
    ar_en_cases = [
        ("ابعت email ل سارة قولها ال report جاهز", "email_sendemail", "Send email CS"),
        ("شيكلي على ال inbox وشوف لو جالي email من البنك", "email_query", "Check email inbox CS"),
        ("اعمل cancel لل alarm بتاع بكرة الصبح", "alarm_remove", "Cancel alarm CS"),
        ("شغل ال playlist بتاعتي على Spotify", "play_music", "Play music CS"),
        ("اعملي add ل coffee و sugar في ال shopping list", "lists_createoradd", "Add to list CS"),
        ("امسح ال event بتاع ال dentiste من ال Google Calendar", "calendar_remove", "Remove calendar event CS"),
        ("سجل meeting جديد يوم الحد الجاي على Calendar", "calendar_set", "Add calendar meeting CS"),
        ("شغل ال smart TV أو ال play_game نلعب ماتش", "play_game", "Start game CS"),
        ("افتحلي podcast جديد أسمعه في الطريق", "play_podcasts", "Play podcast CS"),
        ("اقترحلي مطعم italian حلو قريب من المعادي", "recommendation_locations", "Restaurant recommendation CS"),
        ("رشحلي فيلم comedy حلو أتفرج عليه الليلة", "recommendation_movies", "Movie recommendation CS"),
        ("احجزلي تذكرة train للإسكندرية بكرة الصبح", "transport_ticket", "Book train ticket CS"),
        ("احسبلي 15 percent من 4800 جنيه بكام", "qa_maths", "Math percentage CS"),
        ("ترجم أو قولي معنى كلمة algorithm بالعربي إيه", "qa_definition", "Definition CS"),
        ("الأغنية دي تحفة جدا حطها في ال favorites", "music_likeness", "Like music CS"),
        ("نزل بوست على Twitter قولي فيه صباح الخير", "social_post", "Social post CS"),
    ]
    for txt, intent, note in ar_en_cases:
        items.append(_in_scope(idx, txt, "arabic_english", intent, phenomena=["arabic_english", "code_switching"], notes=note))
        idx += 1

    # 3. 16 Franco-English code-switched in-scope examples
    fr_en_cases = [
        ("eb3at email l ahmed olo el meeting bokra el sa3a 10", "email_sendemail", "Franco-English email send"),
        ("check el inbox shwaya shof feeh messages men el HR", "email_query", "Franco-English email query"),
        ("a3ml cancel lel alarm bta3 el sob7", "alarm_remove", "Franco-English cancel alarm"),
        ("zabot alarm el sa3a 8 before el lecture", "alarm_set", "Franco-English set alarm"),
        ("shaghal el chill playlist 3ala SoundCloud", "play_music", "Franco-English play music"),
        ("efta7 el smart lights fel living room please", "iot_hue_lighton", "Franco-English smart lights on"),
        ("a2fel el lights bta3t el office خلاص", "iot_hue_lightoff", "Franco-English lights off"),
        ("e3mel dim lel lights shwaya 3ashan el movie", "iot_hue_lightdim", "Franco-English dim lights"),
        ("etlob Uber men el Maadi l Nasr City", "transport_taxi", "Franco-English book ride"),
        ("el weather forecast bokra feh rain wala sunny?", "weather_query", "Franco-English weather"),
        ("eh el stock price bta3 Apple el naharda?", "qa_stock", "Franco-English stock query"),
        ("deef milk w coffee lel shopping list bta3ty", "lists_createoradd", "Franco-English list add"),
        ("emsa7 el meeting men el calendar bta3y", "calendar_remove", "Franco-English calendar remove"),
        ("eh el events elly mawgoda el weekend da?", "recommendation_events", "Franco-English events"),
        ("wareeny el traffic 3al bridge delwa2ty", "transport_traffic", "Franco-English traffic"),
        ("7awel 500 dollar l Egyptian pound", "qa_currency", "Franco-English currency"),
    ]
    for txt, intent, note in fr_en_cases:
        items.append(_in_scope(idx, txt, "franco_english", intent, phenomena=["franco_english", "code_switching"], notes=note))
        idx += 1

    # 4. 16 Negated requests & Sentiment-vs-Intent separation items
    # First 8: Clear actionable cancellation/dislike/turn-off commands (in_scope)
    neg_in_scope = [
        ("ما تشغلش الأغنية دي تاني أنا بكرهها", "arabic", "music_dislikeness", "Explicit Arabic dislike/ban song"),
        ("شيل الزبدة من قايمة الشرا عشان خلاص جبناها", "arabic", "lists_remove", "Remove item from shopping list"),
        ("بلاش تضبط المنبه واطفي المنبهات كلها بكرة إجازة", "arabic", "alarm_remove", "Negative command canceling alarms"),
        ("لا تطفي اللمبة بس قلل الإضاءة خالص", "arabic", "iot_hue_lightdim", "Contrast negation keep light on but dim"),
        ("msh 3ayez asma3 el oghneya dy tany bad song awy", "franco_english", "music_dislikeness", "Franco dislike song"),
        ("matb3atsh el email la shil el appointment men el calendar", "franco_english", "calendar_remove", "Negative preference shifting to calendar_remove"),
        ("اطفي المكنسة الذكية كفاية تنضيف كده", "arabic", "iot_cleaning", "Stop robot vacuum (under iot_cleaning in MASSIVE)"),
        ("وقف الراديو واكتم الصوت دلوقتي", "arabic", "audio_volume_mute", "Stop radio / mute volume"),
    ]
    for txt, mode, intent, note in neg_in_scope:
        items.append(_in_scope(idx, txt, mode, intent, phenomena=["negated_command", mode], notes=note))
        idx += 1

    # Next 8: Negated non-intent statements & negative sentiment NOT requesting tool action (critical separation!)
    neg_non_action = [
        ("الجو وحش وممطر أوي النهاردة والبرد بيجيب اكتئاب بس أنا مش بسأل على توقعات الطقس", "arabic", ["weather_query", "general_quirky"], "Negative weather sentiment explicitly stating not querying forecast"),
        ("الزحمة النهاردة تقرف بس خلاص وصلت البيت ومش محتاج أعرف الطريق", "arabic", ["transport_traffic", "general_quirky"], "Negative traffic comment with no request"),
        ("الخدمة في المواصلات بقت سيئة جدا بس مش عايز أحجز تذكرة", "arabic", ["transport_ticket", "general_quirky"], "Negated purchase statement"),
        ("المنبه رن متأخر بس مفيش داعي نلغي حاجة خلاص صحيت", "arabic", ["alarm_remove", "general_quirky"], "Past event comment without alarm action"),
        ("ana zakart tool el youm w msh 3ayez ashtery akl delivery", "franco_english", ["takeaway_order", "general_quirky"], "Negated food delivery desire"),
        ("el email da mostafez bas mesh hab3at rad delwa2ty", "franco_english", ["email_sendemail", "general_quirky"], "Explicit refusal to send email"),
        ("بصراحة الأكل مش عاجبني النهاردة بس مش محتاج وصفة جديدة", "arabic", ["cooking_recipe", "general_quirky"], "Negative food opinion without recipe query"),
        ("الفيلم ده كان ممل جدا بس مش بدور على توصيات أفلام دلوقتي", "arabic", ["recommendation_movies", "general_quirky"], "Negative movie opinion without recommendation request"),
    ]
    for txt, mode, cands, note in neg_non_action:
        items.append(_special(idx, txt, mode, "negated_non_action", cands, ["negated_non_intent", "sentiment_vs_intent"], note))
        idx += 1

    # 5. 12 Ambiguous short/underspecified utterances (`ambiguous`)
    ambiguous_cases = [
        ("المنبه", "arabic", ["alarm_query", "alarm_set", "alarm_remove"], "Single noun alarm"),
        ("النور", "arabic", ["iot_hue_lighton", "iot_hue_lightoff", "iot_hue_lightdim"], "Single noun lights"),
        ("أغاني", "arabic", ["play_music", "music_query", "music_settings"], "Single noun music"),
        ("الإيميل", "arabic", ["email_query", "email_sendemail", "email_querycontact"], "Single noun email"),
        ("الاجتماع بكرة", "arabic", ["calendar_query", "calendar_set", "calendar_remove"], "Underspecified meeting action"),
        ("الصوت", "arabic", ["audio_volume_up", "audio_volume_down", "audio_volume_mute"], "Underspecified audio action"),
        ("el alarm", "franco_english", ["alarm_query", "alarm_set", "alarm_remove"], "Ambiguous Franco-English noun"),
        ("coffee please", "franco_english", ["iot_coffee", "takeaway_order"], "Could be smart coffee maker or cafe delivery"),
        ("أحمد علي", "arabic", ["email_querycontact", "email_addcontact", "email_sendemail"], "Person name only"),
        ("المطعم الإيطالي", "arabic", ["recommendation_locations", "takeaway_order", "takeaway_query"], "Venue name without verb"),
        ("bokra", "franco", ["datetime_query", "weather_query", "calendar_query"], "Single word tomorrow"),
        ("الكتاب", "arabic", ["play_audiobook", "qa_definition", "lists_query"], "Ambiguous book mention"),
    ]
    for txt, mode, cands, note in ambiguous_cases:
        items.append(_special(idx, txt, mode, "ambiguous", cands, ["ambiguous", mode], note))
        idx += 1

    # 6. 12 Multi-intent compound requests (`multi_intent`)
    multi_cases = [
        ("صحيني الساعة سبعة وطفي النور بتاع الصالة", "arabic", ["alarm_set", "iot_hue_lightoff"], "Alarm set + lights off"),
        ("شوفيلي الطقس بكرة عامل إيه وابعتي إيميل لطارق", "arabic", ["weather_query", "email_sendemail"], "Weather query + send email"),
        ("شغل أغاني عمرو دياب واعلي الصوت شوية", "arabic", ["play_music", "audio_volume_up"], "Play music + volume up"),
        ("ضيف عيش لقايمة الشرا واحجزلي أوبر للمطار", "arabic", ["lists_createoradd", "transport_taxi"], "List add + taxi booking"),
        ("امسح اجتماع التلات والغي المنبه بتاع الصبح", "arabic", ["calendar_remove", "alarm_remove"], "Calendar remove + alarm remove"),
        ("اقرالي آخر الأخبار واعملي فنجان قهوة", "arabic", ["news_query", "iot_coffee"], "News query + coffee brew"),
        ("sa7eeny el sa3a 6 w wareeny el gaw bokra", "franco", ["alarm_set", "weather_query"], "Franco alarm + weather"),
        ("shaghal spotify w e3mel dim lel lights", "franco_english", ["play_music", "iot_hue_lightdim"], "Franco-English music + lights"),
        ("eb3at email l sara w deef meeting el khamees fel calendar", "franco_english", ["email_sendemail", "calendar_set"], "Email + calendar"),
        ("otlobly pizza w e7gezly uber men el shareka", "franco_english", ["takeaway_order", "transport_taxi"], "Takeaway order + taxi"),
        ("الساعة كام دلوقتي والطريق للدائري زحمة ولا لأ؟", "arabic", ["datetime_query", "transport_traffic"], "Time query + traffic check"),
        ("شغل الراديو بس وطي الصوت عشان التليفون", "arabic", ["play_radio", "audio_volume_down"], "Play radio + volume down"),
    ]
    for txt, mode, cands, note in multi_cases:
        items.append(_special(idx, txt, mode, "multi_intent", cands, ["multi_intent", mode], note))
        idx += 1

    # 7. 8 Out-of-Domain technical/banking/medical requests (`out_of_domain`) + 8 Ordinary Non-Actionable Chat (`non_actionable_chat`)
    ood_cases = [
        ("حول خمسة آلاف جنيه من حسابي البنكي لحساب أخويا فورا", "arabic", [], "Bank money transfer outside assistant domains"),
        ("ممكن تعيد ضبط كلمة السر بتاعة حسابي في موقع الجامعة؟", "arabic", [], "University portal password reset"),
        ("عندي صداع وسخونية أخد جرعة دواء إيه دلوقتي؟", "arabic", [], "Medical diagnosis/dosage request"),
        ("اكتبلي كود Python يحل مشكلة KeyError في Pandas", "arabic_english", [], "Software programming assistance"),
        ("جددلي باسبور السفر واحجز معاد في الشهر العقاري", "arabic", [], "Government document renewal"),
        ("3ayez a3ml check out lel credit card billing statement fel bank", "franco_english", [], "Credit card billing OOD"),
        ("eb3atly PDF el 3a2d bta3 el shaqqa 3al WhatsApp law sama7t", "franco_english", [], "WhatsApp legal contract retrieval OOD"),
        ("احسبلي الضرايب السنوية للشركة وقدم الإقرار الضريبي", "arabic", [], "Tax filing outside assistant taxonomy"),
    ]
    for txt, mode, cands, note in ood_cases:
        items.append(_special(idx, txt, mode, "out_of_domain", cands, ["out_of_domain", mode], note))
        idx += 1

    chitchat_cases = [
        ("الحمد لله يا صاحبي كله تمام وإنت أخبارك إيه؟", "arabic", ["general_greet", "general_quirky"], "Casual Egyptian greeting/check-in"),
        ("والله الواحد تعبان من كتر الشغل والمذاكرة اليومين دول", "arabic", ["general_quirky"], "Casual venting without assistant action"),
        ("صباح الفل يا معلم يوم سعيد عليك إن شاء الله", "arabic", ["general_greet", "general_quirky"], "Colloquial greeting"),
        ("النهاردة كان يوم طويل أوي في الكلية والامتحان كان صعب", "arabic", ["general_quirky"], "Everyday student reflection"),
        ("ezayak ya sa7by 3amel eh el naharda?", "franco", ["general_greet", "general_quirky"], "Franco casual greeting"),
        ("ana mabsoot awy eny khalast el project badry", "franco_english", ["general_quirky"], "Franco-English personal update"),
        ("بجد شكرا جدا على تعبك ومساعدتك معايا النهاردة", "arabic", ["general_quirky"], "Gratitude without tool command"),
        ("يلا تصبح على خير أشوفك بكرة الصبح إن شاء الله", "arabic", ["general_greet", "general_quirky"], "Goodnight farewell"),
    ]
    for txt, mode, cands, note in chitchat_cases:
        items.append(_special(idx, txt, mode, "non_actionable_chat", cands, ["non_actionable_chat", mode], note))
        idx += 1

    return items


def main() -> None:
    BENCH_PATH.parent.mkdir(parents=True, exist_ok=True)
    items = build_benchmark_items()
    if len(items) < 120:
        raise RuntimeError(f"Expected >= 120 dev benchmark items, got {len(items)}")

    payload = {
        "benchmark_name": "phase05_intent_dev_benchmark",
        "version": "1.0",
        "note": (
            "Manually authored Egyptian Arabic, Franco, code-switched, negated, ambiguous, multi-intent, and OOD development benchmark. "
            "NOT independent real-world test data and NEVER used during model training or selection."
        ),
        "num_items": len(items),
        "items": items,
    }
    BENCH_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    sha = hashlib.sha256(BENCH_PATH.read_bytes()).hexdigest().lower()

    scope_counts: Dict[str, int] = {}
    mode_counts: Dict[str, int] = {}
    for it in items:
        scope_counts[it["scope"]] = scope_counts.get(it["scope"], 0) + 1
        mode_counts[it["input_mode"]] = mode_counts.get(it["input_mode"], 0) + 1

    manifest = {
        "benchmark_file": "data/custom/phase05_intent_dev_benchmark.json",
        "sha256": sha,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "num_items": len(items),
        "scope_counts": scope_counts,
        "input_mode_counts": mode_counts,
        "in_scope_unique_intents": len({it["official_intent"] for it in items if it["official_intent"]}),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
