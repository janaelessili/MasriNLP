export type Locale = "en" | "ar";

export const TRANSLATIONS = {
  en: {
    brandName: "MasriNLP",
    tagline: "Understanding Egyptian Arabic, Beyond Words.",
    positioning:
      "Locally executed Egyptian Arabic, Franco-Arabic, and code-switched NLP platform built on classical ML baselines and fine-tuned Transformers.",
    nav: {
      overview: "Overview",
      workspace: "NLP Workspace",
      franco: "Franco Converter",
      textProcessing: "Text Processing",
      sentiment: "Sentiment Analysis",
      intent: "Intent Recognition",
      laboratory: "Model Laboratory",
      settings: "System Settings",
    },
    header: {
      connected: "Backend Online",
      degraded: "Backend Degraded",
      offline: "Backend Offline",
      checking: "Checking API...",
      lazyReady: "Lazy / Ready",
      deviceLabel: "Device",
      deviceCuda: "CUDA GPU",
      deviceCpuPref: "CPU (Pref)",
      deviceCpu: "CPU",
      deviceOffline: "Offline",
      cudaAvailableHero: "NVIDIA CUDA Available",
      cpuModeHero: "CPU Execution Mode",
      coverageSummary: "4 Sentiment • 60 Intents",
      domainsMaxNote: "domains • max",
      toggleLang: "العربية",
      openMenu: "Open navigation menu",
      closeMenu: "Close navigation menu",
      toggleTheme: "Toggle light or dark theme",
    },
    common: {
      analyze: "Analyze Text",
      running: "Running inference...",
      coldLoadHint:
        "If this is the first Franco or Transformer call since server start, lazy weight loading into GPU/RAM may add a brief delay.",
      cancel: "Cancel",
      clear: "Clear",
      paste: "Paste",
      copy: "Copy",
      copied: "Copied",
      downloadJson: "Download JSON",
      charCount: "characters",
      examples: "Example Inputs",
      device: "Device",
      profile: "Pipeline Profile",
      sentimentModel: "Sentiment Backend",
      intentModel: "Intent Backend",
      tasks: "Tasks",
      shortcutHint: "Ctrl + Enter to submit",
      emptyWarning: "Please enter text (1–2,000 characters) before analyzing.",
      oversizedWarning: "Input exceeds the maximum limit of 2,000 characters.",
      offlineTitle: "FastAPI Backend Is Offline",
      offlineHelp:
        "Start the local server using .\\scripts\\start_backend.ps1 in PowerShell, then retry.",
      retryHealth: "Retry Connection",
      skipped: "Skipped",
      failed: "Failed",
      completed: "Completed",
      warningsTitle: "Engine & Model Warnings",
      fallbacksTitle: "Execution Fallbacks",
      technicalDetails: "Technical Execution Telemetry & JSON",
      latency: "Latency",
      model: "Model",
      scoreType: "Score Type",
      noDataYet: "Run an analysis above to inspect real local model outputs.",
      uncalibratedNote:
        "Raw model scores are uncalibrated and do not represent calibrated correctness probabilities.",
      decisionScoreNote:
        "Linear SVM outputs decision margins rather than probability estimates.",
      noExternalActionsNotice:
        "Read-only NLP prediction: MasriNLP never executes alarms, emails, bookings, or external user actions.",
    },
    devices: {
      auto: "Auto (Prefer CUDA)",
      cpu: "CPU",
      cuda: "CUDA GPU",
    },
    backends: {
      auto: "Auto (Selected Default)",
      transformer: "Transformer (AraBERT)",
      classical: "Classical (Logistic Regression)",
    },
    profiles: {
      improved: "Improved (Phase 06 v2)",
      legacy: "Legacy (Phase 03 v1)",
    },
    states: {
      unloaded_lazy: "Unloaded (Lazy)",
      loaded: "Loaded in Memory",
      missing: "Missing Artifact",
      failed: "Load Failed",
    },
    sentimentLabels: {
      POSITIVE: "Positive",
      NEGATIVE: "Negative",
      MIXED: "Mixed",
      OBJECTIVE: "Objective",
    },
    scopeLabels: {
      in_scope_candidate: "In-Scope Candidate",
      uncertain: "Uncertain Confidence",
      ambiguous: "Ambiguous Intent",
      possible_out_of_scope: "Possible Out-of-Scope",
      possible_multi_intent: "Possible Multi-Intent",
      non_actionable_candidate: "Non-Actionable Statement",
    },
    pages: {
      overviewTitle: "Overview Dashboard",
      overviewSubtitle: "Live local inference health, model lifecycle states, and historical research capabilities.",
      workspaceTitle: "Unified NLP Workspace",
      workspaceSubtitle: "Single-pass execution across detection, ByT5 transliteration, normalization, sentiment, and intent.",
      francoTitle: "Franco Converter",
      francoSubtitle: "Transliterate Egyptian Franco-Arabic (Arabizi) into Egyptian Arabic while preserving embedded English and URLs.",
      textProcTitle: "Language Detection & Normalization",
      textProcSubtitle: "Inspect token-level code-point spans without loading neural weights, and verify conservative Egyptian display rules.",
      sentimentTitle: "Sentiment Analysis",
      sentimentSubtitle: "Four-class ASTD polarity analysis (Positive, Negative, Mixed, Objective) with optional Transformer vs. Classical comparison.",
      intentTitle: "Intent Recognition",
      intentSubtitle: "Official MASSIVE 60-intent / 18-scenario taxonomy classification paired with decoupled actionability & scope evaluation.",
      labTitle: "Model Laboratory",
      labSubtitle: "Verified validation curves, confusion matrices, and classical-to-Transformer benchmarks from Phases 01–07.",
      settingsTitle: "System Settings & Diagnostics",
      settingsSubtitle: "Configure local interface preferences and default inference selectors stored locally without retaining user text.",
    },
  },
  ar: {
    brandName: "MasriNLP",
    tagline: "فهم أعمق للعامية المصرية والفرانكو، ما وراء الكلمات.",
    positioning:
      "منصة ذكاء اصطناعي محلية لمعالجة العربية المصرية والفرانكو والنصوص المختلطة، تجمع بين النماذج التقليدية ومحولات اللغة المدرّبة محليًا.",
    nav: {
      overview: "نظرة عامة",
      workspace: "مساحة التحليل الشاملة",
      franco: "محوّل الفرانكو",
      textProcessing: "معالجة النصوص واللغة",
      sentiment: "تحليل المشاعر",
      intent: "التعرف على النوايا",
      laboratory: "مختبر النماذج والبحث",
      settings: "إعدادات النظام",
    },
    header: {
      connected: "الخادم متصل",
      degraded: "الخادم متأثر",
      offline: "الخادم غير متصل",
      checking: "جارٍ فحص الخادم...",
      lazyReady: "جاهز (تحميل كسول)",
      deviceLabel: "المعالج",
      deviceCuda: "معالج CUDA الرسومي",
      deviceCpuPref: "المعالج المركزي (تفضيل)",
      deviceCpu: "المعالج المركزي",
      deviceOffline: "غير متصل",
      cudaAvailableHero: "بطاقة NVIDIA CUDA متاحة",
      cpuModeHero: "وضع المعالج المركزي (CPU)",
      coverageSummary: "4 فئات للمشاعر • 60 نية",
      domainsMaxNote: "مجالًا • الحد الأقصى",
      toggleLang: "English",
      openMenu: "فتح القائمة",
      closeMenu: "إغلاق القائمة",
      toggleTheme: "تبديل المظهر الفاتح أو الداكن",
    },
    common: {
      analyze: "تحليل النص",
      running: "جارٍ تشغيل النماذج...",
      coldLoadHint:
        "إذا كان هذا أول طلب للفرانكو أو للمحول منذ بدء الخادم، فقد يستغرق تحميل الأوزان للذاكرة لحظات إضافية.",
      cancel: "إلغاء",
      clear: "مسح",
      paste: "لصق",
      copy: "نسخ",
      copied: "تم النسخ",
      downloadJson: "تنزيل JSON",
      charCount: "حرف",
      examples: "أمثلة جاهزة",
      device: "جهاز المعالجة",
      profile: "إصدار خط المعالجة",
      sentimentModel: "نموذج المشاعر",
      intentModel: "نموذج النوايا",
      tasks: "المهام المطلوبة",
      shortcutHint: "Ctrl + Enter للإرسال",
      emptyWarning: "يرجى إدخال نص (من 1 إلى 2000 حرف) قبل البدء.",
      oversizedWarning: "يتجاوز النص الحد الأقصى المسموح به (2000 حرف).",
      offlineTitle: "خادم FastAPI المحلي غير متصل",
      offlineHelp:
        "قم بتشغيل الخادم عبر .\\scripts\\start_backend.ps1 في PowerShell ثم أعد المحاولة.",
      retryHealth: "إعادة فحص الاتصال",
      skipped: "تم التخطي",
      failed: "تعذّر التنفيذ",
      completed: "مكتمل",
      warningsTitle: "تنبيهات المحرك والنماذج",
      fallbacksTitle: "تغييرات جهاز التشغيل التلقائية",
      technicalDetails: "التفاصيل التقنية والاستجابة بصيغة JSON",
      latency: "زمن الاستجابة",
      model: "النموذج",
      scoreType: "نوع الدرجة",
      noDataYet: "أدخل نصًا واضغط تحليل لعرض النتائج الفعلية من النماذج.",
      uncalibratedNote:
        "درجات النموذج الأولية غير مُعايَرة ولا تمثل احتمالية يقين قطعية.",
      decisionScoreNote:
        "نموذج Linear SVM ينتج هوامش قرار خطية وليست احتمالات.",
      noExternalActionsNotice:
        "تصنيف لغوي فقط: لا يقوم MasriNLP بتنفيذ أي منبهات أو رسائل أو حجوزات خارجية فعليًا.",
    },
    devices: {
      auto: "تلقائي (يفضل CUDA)",
      cpu: "المعالج المركزي CPU",
      cuda: "بطاقة الرسوميات CUDA",
    },
    backends: {
      auto: "تلقائي (الافتراضي المختار)",
      transformer: "محوّل AraBERT",
      classical: "نموذج تقليدي (Logistic Regression)",
    },
    profiles: {
      improved: "المحسّن (Phase 06 v2)",
      legacy: "التقليدي (Phase 03 v1)",
    },
    states: {
      unloaded_lazy: "غير محمّل (جاهز كسولًا)",
      loaded: "محمّل بالذاكرة",
      missing: "ملف مفقود",
      failed: "فشل التحميل",
    },
    sentimentLabels: {
      POSITIVE: "إيجابي",
      NEGATIVE: "سلبي",
      MIXED: "مختلط",
      OBJECTIVE: "محايد / موضوعي",
    },
    scopeLabels: {
      in_scope_candidate: "طلب مرشح ضمن النطاق",
      uncertain: "ثقة منخفضة / غير مؤكد",
      ambiguous: "نية غامضة",
      possible_out_of_scope: "احتمال خارج نطاق النوايا",
      possible_multi_intent: "احتمال تعدد النوايا",
      non_actionable_candidate: "جملة وصفية / غير إجرائية",
    },
    pages: {
      overviewTitle: "لوحة النظرة العامة",
      overviewSubtitle: "حالة الخادم الفعلي ودورة حياة النماذج والملخص البحثي التاريخي.",
      workspaceTitle: "مساحة العمل الموحدة",
      workspaceSubtitle: "تشغيل موحّد لكشف اللغة وتحويل الفرانكو والتطبيع وتحليل المشاعر والنية في تمريرة واحدة.",
      francoTitle: "محوّل الفرانكو إلى العربية المصرية",
      francoSubtitle: "تحويل الفرانكو (Arabizi) إلى عربية مصرية مع الحفاظ على الكلمات الإنجليزية والروابط والأرقام.",
      textProcTitle: "كشف اللغة وتطبيع النص المصري",
      textProcSubtitle: "فحص المقاطع على مستوى الكلمة دون تحميل نماذج عصبية، واستعراض التطبيع التحفظي للعرض.",
      sentimentTitle: "تحليل المشاعر المصرية",
      sentimentSubtitle: "تصنيف رباعي (إيجابي، سلبي، مختلط، موضوعي) مع مقارنة اختيارية حقيقية بين المحول والنموذج التقليدي.",
      intentTitle: "التعرف على النوايا والمجال",
      intentSubtitle: "تصنيف 60 نية و18 مجالًا رسميًا من MASSIVE مع تقييم منفصل لقابلية التنفيذ ونطاق الطلب.",
      labTitle: "مختبر النماذج والبحث الأكاديمي",
      labSubtitle: "مقارنات دقيقة ومنحنيات تدريب ومصفوفات التباس مستخلصة من ملفات التجارب الموثقة في المراحل 01–07.",
      settingsTitle: "إعدادات النظام والتفضيلات",
      settingsSubtitle: "إدارة اللغة والمظهر والتفضيلات الافتراضية للنوايا والمشاعر محليًا دون تخزين نصوص المستخدمين.",
    },
  },
} as const;

export function getFriendlyModelName(rawKeyOrName: string | null | undefined, locale: Locale): string {
  if (!rawKeyOrName) return locale === "ar" ? "غير مُشغَّل" : "Not invoked";
  const k = rawKeyOrName.toLowerCase();
  if (k.includes("byt5")) {
    return locale === "ar" ? "ByT5 — تحويل الفرانكو إلى العربية" : "ByT5 — Franco Transliteration";
  }
  if (k === "intent_transformer" || (k.includes("arabert") && k.includes("intent"))) {
    return locale === "ar" ? "AraBERT — تصنيف النوايا" : "AraBERT — Intent Recognition";
  }
  if (k === "sentiment_transformer" || k.includes("exp_b") || k.includes("exp_a") || (k.includes("arabert") && k.includes("twitter"))) {
    return locale === "ar" ? "AraBERT — تحليل المشاعر" : "AraBERT — Sentiment Analysis";
  }
  if (k === "sentiment_classical" || k.includes("lr_char")) {
    return locale === "ar" ? "مصنف المشاعر التقليدي (LR)" : "Classical Sentiment Classifier";
  }
  if (k === "intent_classical" || k.includes("lr_word_char")) {
    return locale === "ar" ? "مصنف النوايا التقليدي (LR)" : "Classical Intent Classifier";
  }
  return rawKeyOrName;
}
