# دليل إعداد وجلب كل قيم ملف `.env.example` (بالخطوات)

أول خطوة: انسخ ملف `.env.example` لملف `.env` جوا مجلد `medguard-clinical-agent`:

```powershell
Copy-Item medguard-clinical-agent\.env.example medguard-clinical-agent\.env
```

> **ملاحظة مهمة:** لو سبت كل مفاتيح الـ LLM فاضية، المشروع برضه هيشتغل عادي جداً في وضع **Deterministic Evidence Mode** (هيشغل أدوات الـ MCP والـ RAG والحسابات ويرجع تقرير أدلة حقيقي من غير نص مولد من AI). عشان يرد بصياغة ذكاء اصطناعي، محتاج تختار **مزود واحد بس** وتحط الـ API Key بتاعه.

---

## 1. إعدادات الـ LLM (مزود الذكاء الاصطناعي)

### `LLM_PROVIDER`
- **القيمة الافتراضية:** `openai`
- **القيم المتاحة:** `openai` | `gemini` | `groq` | `openrouter`
- **تجيبها إزاي:** ده اختيارك أنت للمزود اللي هتجيب منه الـ API Key في الخطوات اللي جاية. بتحط اسم المزود اللي هتستخدمه بس (مثلاً `LLM_PROVIDER=gemini` لو هتحط مفتاح جوجل).

### `LLM_MODEL`
- **القيمة الافتراضية:** فاضية (بيستخدم الموديل الافتراضي للمزود المختار)
- **الموديلات الافتراضية لو سيبته فاضي:**
  - مع `openai` ← `gpt-4.1-mini`
  - مع `gemini` ← `gemini-2.5-flash-lite`
  - مع `groq` ← `openai/gpt-oss-120b`
  - مع `openrouter` ← `openai/gpt-4.1-mini`
- **تجيب القيمة إزاي لو عايز تغيره:** بتجيب اسم الموديل (Model ID) من صفحة الموديلات الخاصة بالمزود اللي اخترته (أو من جدول الأسعار المدمج في `backend/llm_factory.py` زي `gpt-4o-mini`, `gpt-5-mini`, `gemini-3-flash-preview`, `openai/gpt-oss-20b`...).

### `LLM_TEMPERATURE`
- **القيمة الافتراضية:** `0.1`
- **معناها:** درجة العشوائية في رد الموديل (من `0.0` لـ `1.0`). في الاستخدام الطبي يفضل تفضل قريبة من الصفر (`0.0` – `0.2`) عشان الرد يكون دقيق ومش بيألف.

---

### مفاتيح الـ API (محتاج واحد منهم فقط حسب `LLM_PROVIDER`)

#### أ. `OPENAI_API_KEY` (لو اخترت `LLM_PROVIDER=openai`)
1. ادخل على [platform.openai.com](https://platform.openai.com/) وسجّل دخول بحسابك.
2. افتح صفحة المفاتيح مباشرة: [platform.openai.com/api-keys](https://platform.openai.com/api-keys).
3. اضغط على **Create new secret key**.
4. اكتب أي اسم للمفتاح (مثلاً `medguard`) واضغط **Create secret key**.
5. انسخ المفتاح فوراً (بيبدأ بـ `sk-...`) وحطه قدام `OPENAI_API_KEY=` في `.env`.
   - *ملحوظة:* OpenAI بيحتاج يكون في حسابك رصيد (Billing / Credits) عشان الطلبات تشتغل.

#### ب. `GOOGLE_API_KEY` (لو اخترت `LLM_PROVIDER=gemini`)
1. ادخل على **Google AI Studio**: [aistudio.google.com](https://aistudio.google.com/) وسجّل بحساب Google.
2. افتح صفحة المفاتيح: [aistudio.google.com/apikey](https://aistudio.google.com/apikey) (أو اضغط **Get API key** من القائمة).
3. اضغط **Create API key** واختار مشروع Google Cloud (أو اعمل مشروع جديد من جوا النافذة).
4. انسخ المفتاح اللي ظهر وحطه قدام `GOOGLE_API_KEY=` في `.env`.
   - *ملحوظة:* جوجل بتوفر Free Tier للتجربة بحدود استخدام يومية مجانية.

#### ج. `GROQ_API_KEY` (لو اخترت `LLM_PROVIDER=groq`)
1. ادخل على **Groq Console**: [console.groq.com](https://console.groq.com/) وسجّل دخول.
2. افتح صفحة المفاتيح: [console.groq.com/keys](https://console.groq.com/keys).
3. اضغط **Create API Key**، اكتب اسم المفتاح واضغط **Submit**.
4. انسخ المفتاح (بيبدأ بـ `gsk_...`) وحطه قدام `GROQ_API_KEY=` في `.env`.
   - *ملحوظة:* Groq فيه باقة مجانية (Free Tier) وسريعة جداً للتجربة.

#### د. `OPENROUTER_API_KEY` (لو اخترت `LLM_PROVIDER=openrouter`)
1. ادخل على [openrouter.ai](https://openrouter.ai/) وسجّل دخول.
2. افتح صفحة المفاتيح: [openrouter.ai/keys](https://openrouter.ai/keys).
3. اضغط **Create Key**، اكتب اسم للمفتاح واضغط **Create**.
4. انسخ المفتاح (بيبدأ بـ `sk-or-...`) وحطه قدام `OPENROUTER_API_KEY=` في `.env`.

---

### `LLM_PRICE_INPUT_PER_1M` و `LLM_PRICE_OUTPUT_PER_1M` (اختياري)
- **القيمة الافتراضية:** فاضية.
- **تجيبهم إزاي:** لو اخترت موديل جديد في `LLM_MODEL` مش موجود في جدول الأسعار اللي جوا `backend/llm_factory.py`، بتدخل على صفحة التسعير بتاعة المزود:
  - OpenAI: `https://developers.openai.com/api/docs/pricing`
  - Gemini: `https://aistudio.google.com/docs/pricing`
  - Groq: `https://console.groq.com/docs/models`
  - OpenRouter: صفحة الموديل على `openrouter.ai`
  وبتاخد سعر كل **1 مليون توكن** للإدخال (Input) وتكتبه في `LLM_PRICE_INPUT_PER_1M`، وسعر كل **1 مليون توكن** للإخراج (Output) وتكتبه في `LLM_PRICE_OUTPUT_PER_1M` (بالدولار، مثلاً `0.15` و `0.60`). لو بتستخدم الموديلات الافتراضية سيبه فاضي.

---

## 2. إعدادات OpenFDA و RxNorm

### `OPENFDA_API_KEY` (اختياري)
- **القيمة الافتراضية:** فاضية — و**المشروع شغال تماماً من غيره** (حد الاستخدام بدون مفتاح هو 240 طلب/دقيقة وبحد أقصى 1,000 طلب في اليوم، و NIH RxNorm مش محتاج مفتاح أصلاً).
- **تجيبه إزاي لو عايز ترفع الحد لـ 120,000 طلب يومياً:**
  1. ادخل على صفحة التوثيق الرسمية: [open.fda.gov/apis/authentication](https://open.fda.gov/apis/authentication/).
  2. انزل لفورم طلب المفتاح (**Get an API key**) واكتب الإيميل بتاعك.
  3. افتح إيميلك، هتلاقي رسالة فيها الـ API Key فوراً — انسخه وحطه قدام `OPENFDA_API_KEY=`.

### `API_CACHE_TTL_SECONDS`
- **القيمة الافتراضية:** `604800` (يعني `7 × 24 × 3600` = أسبوع كامل بالثواني).
- **تجيبها إزاي:** دي مدة حفظ ردود OpenFDA و RxNorm في قاعدة الكاش المحلية `data/api_cache.db` بالثواني. سيبه `604800` زي ما هو (أو زوّده لو عايز الكاش يعيش أطول).

---

## 3. إعدادات LangSmith Tracing (اختياري للمراقبة والتتبع)

### `LANGCHAIN_TRACING_V2`
- **القيمة الافتراضية:** `false`
- **القيمة:** خليها `false` لو مش هتستخدم LangSmith، أو `true` لو عايز تشوف كل خطوات الـ LangGraph والنداءات على موقع LangSmith.

### `LANGCHAIN_API_KEY`
- **القيمة الافتراضية:** فاضية.
- **تجيبه إزاي (لو خليت `LANGCHAIN_TRACING_V2=true`):**
  1. ادخل على [smith.langchain.com](https://smith.langchain.com/) وسجّل دخول.
  2. اضغط على علامة الترس (**Settings**) في الشمال تحت، وبعدها اختار **API Keys**.
  3. اضغط **Create API Key**، اختار **Personal Access Token**، اكتب اسم للمفتاح واضغط **Create**.
  4. انسخ المفتاح (بيبدأ بـ `lsv2_pt_...`) وحطه قدام `LANGCHAIN_API_KEY=`.

### `LANGCHAIN_PROJECT`
- **القيمة الافتراضية:** `medguard-clinical-agent`
- **تجيبها إزاي:** ده مجرد اسم للمشروع هيظهر بيه التتبع جوا لوحة تحكم LangSmith. سيبه زي ما هو أو اكتب أي اسم تحبه.

---

## 4. إعدادات الـ RAG (قاعدة المعرفة ChromaDB)

كل القيم دي إعدادات داخلية جاهزة مش بتتجيب من مواقع خارجية، والافتراضي بتاعها مظبوط للمشروع:

| المتغير | القيمة الافتراضية | معناه وإمتى تغيره |
|---|---|---|
| `EMBEDDING_BACKEND` | `auto` | طريقة تشغيل موديل `all-MiniLM-L6-v2` محلياً: `auto` بيجرب `sentence-transformers` (ولو النت مقفول أو مش متحمل بينزل أوتوماتيك على نسخة **ONNX** المدمجة في ChromaDB). تقدر تكتب `sentence-transformers` لإجباره. |
| `RAG_TOP_K` | `5` | عدد القطع النصية (Chunks) اللي بيجيبها البحث الدلالي في المرة الواحدة (من 1 لـ 20). |
| `RAG_SCORE_THRESHOLD` | `0.30` | أقل درجة تشابه (Cosine similarity من 0 لـ 1) عشان النتيجة تتقبل. لو زودتها النتائج بتكون أدق بس أقل، ولو قللتها بتجيب نتائج أكتر. |

---

## 5. إعدادات سلوك الـ Agent وميزانية السياق

برضه قيم داخلية جاهزة وتقدر تسيبها زي ما هي:

| المتغير | القيمة الافتراضية | معناه |
|---|---|---|
| `SAFETY_THRESHOLD` | `75` | أقل درجة أمان/أدلة مطلوبة (من 0 لـ 100) في عقدة `clinical_safety_evaluator`. لو الدرجة أقل من 75 الـ Agent بيلف تاني يجمع أدلة ناقصة. |
| `MAX_SAFETY_LOOPS` | `2` | أقصى عدد لفات إضافية يقدر يعملها الـ Agent عشان يكمل الأدلة الناقصة (عشان ما يدخلش في Infinite Loop). |
| `CONTEXT_HISTORY_BUDGET_TOKENS` | `6000` | أقصى حد للتوكنز في تاريخ المحادثة قبل ما `ContextWindowGuard` يضغط ويلخص الرسائل القديمة. |
| `CONTEXT_KEEP_RECENT_MESSAGES` | `6` | عدد آخر رسائل في المحادثة اللي بيفضلوا زي ما هما من غير تلخيص لما السياق يتضغط. |
| `EVIDENCE_BUDGET_TOKENS` | `5000` | أقصى حد للتوكنز المخصصة للأدلة ونتائج الأدوات والمصادر قبل إرسالها للـ LLM في الخطوة النهائية. |
| `LOG_LEVEL` | `INFO` | مستوى تسجيل الـ Logs في التيرمينال (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

---

## الخلاصة: أقل حاجة محتاج تعملها عشان تشغل بالـ AI

لو عايز تشغل بسرعة وبشكل مجاني للتجربة، اعمل الآتي بس في ملف `.env` وسيب باقي القيم على وضعها الافتراضي:

1. اختار **Gemini** أو **Groq** (الاتنين ليهم Free Tier):
   - لـ Gemini: غيّر `LLM_PROVIDER=gemini` وحط مفتاح `aistudio.google.com/apikey` في `GOOGLE_API_KEY=...`
   - أو لـ Groq: غيّر `LLM_PROVIDER=groq` وحط مفتاح `console.groq.com/keys` في `GROQ_API_KEY=...`
2. احفظ ملف `.env` وشغّل السيرفر عادي.
