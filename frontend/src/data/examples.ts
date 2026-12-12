export interface ExampleInput {
  id: string;
  labelEn: string;
  labelAr: string;
  category: "franco" | "arabic" | "code_switching" | "structured" | "scope_edge" | "english";
  text: string;
}

export const CURATED_EXAMPLES: ExampleInput[] = [
  {
    id: "franco_basic",
    labelEn: "Franco — Daily Expression",
    labelAr: "فرانكو — تعبير يومي",
    category: "franco",
    text: "ana msh fahma 7aga",
  },
  {
    id: "cs_meeting",
    labelEn: "Franco + English — Calendar",
    labelAr: "فرانكو + إنجليزي — تقويم",
    category: "code_switching",
    text: "ana 3andy meeting bokra",
  },
  {
    id: "franco_alarm",
    labelEn: "Franco + Proclitic — Alarm",
    labelAr: "فرانكو + أداة تعريف — منبه",
    category: "code_switching",
    text: "zabot el alarm el sa3a 8",
  },
  {
    id: "cs_app_down",
    labelEn: "Franco + English — App Issue",
    labelAr: "فرانكو + إنجليزي — مشكلة تطبيق",
    category: "code_switching",
    text: "el app msh sha8al",
  },
  {
    id: "franco_happy",
    labelEn: "Franco — Positive Emotion",
    labelAr: "فرانكو — مشاعر إيجابية",
    category: "franco",
    text: "ana far7ana awy",
  },
  {
    id: "arabic_positive",
    labelEn: "Egyptian Arabic — Positive",
    labelAr: "عربي مصري — إيجابي",
    category: "arabic",
    text: "أنا مبسوطة أوي بالنتيجة",
  },
  {
    id: "arabic_mixed",
    labelEn: "Egyptian Arabic — Mixed Review",
    labelAr: "عربي مصري — تقييم مختلط",
    category: "arabic",
    text: "الموبايل حلو بس البطارية ضعيفة",
  },
  {
    id: "cs_email",
    labelEn: "Franco + English — Email Action",
    labelAr: "فرانكو + إنجليزي — إرسال بريد",
    category: "code_switching",
    text: "eb3at el report lel manager 3al email",
  },
  {
    id: "structured_tokens",
    labelEn: "Structured — URL / Email / Number",
    labelAr: "رموز مهيكلة — رابط وبريد ورقم",
    category: "structured",
    text: "eb3at el file 3ala sara@masrinlp.eg aw https://masrinlp.eg/v1 el sa3a 9",
  },
  {
    id: "negated_non_action",
    labelEn: "Edge Case — Negated Non-Action",
    labelAr: "حالة حدية — نفي غير إجرائي",
    category: "scope_edge",
    text: "الجو وحش النهاردة بس أنا مش بسأل على توقعات الطقس دلوقتي",
  },
  {
    id: "ood_banking",
    labelEn: "Edge Case — Unsupported Domain",
    labelAr: "حالة حدية — خارج نطاق النظام",
    category: "scope_edge",
    text: "عايز أحول 2000 جنيه من حسابي البنكي لكريدت كارد تاني",
  },
  {
    id: "english_only",
    labelEn: "English — Unvalidated Dialect Scope",
    labelAr: "إنجليزي — خارج نطاق التدريب العربي",
    category: "english",
    text: "Please cancel my meeting tomorrow.",
  },
  {
    id: "ambiguous_short",
    labelEn: "Edge Case — Ambiguous Short Fragment",
    labelAr: "حالة حدية — كلمة قصيرة غامضة",
    category: "scope_edge",
    text: "بكرة",
  },
];
