# ملخص مشروع MedGuard (بالعربي المصري)

**MedGuard** هو نظام ذكاء اصطناعي متكامل (Autonomous Clinical Pharmacy & Medical Decision-Support Agent) بيشتغل كمساعد صيدلي إكلينيكي لدعم القرار الطبي. فكرته ببساطة إنه يراجع الوصفات الطبية والأسئلة الدوائية بنفس الطريقة المنهجية اللي بيشتغل بيها الصيدلي الإكلينيكي: يبص في ملف المريض، يحسب وظائف الكلى، يكشف عن التداخلات الدوائية والحساسيات، يدور في الإرشادات الطبية ونشرات هيئة الدواء الأمريكية (FDA)، يقيّم قوة الأدلة اللي جمعها، ولو لقى نقص يلف ويجيب أدلة تانية، وفي الآخر يرد عليك بالعربي أو الإنجليزي مع ذكر كل المصادر.

> **تنبيه مهم:** النظام ده أداة لدعم القرار الطبي للصيادلة والأطباء المرخصين ومش بديل عن القرار الطبي البشري. كل بيانات المرضى الـ 20 الموجودة في قاعدة البيانات هي بيانات تخيلية (Synthetic) ومفيش أي بيانات مرضى حقيقية.

---

## 1. المشروع بيعمل إيه بالظبط؟

1. **تدقيق سلامة الوصفات الطبية (Prescription Safety Audit):** لو سألته ينفع ندي دواء معين لمريض معين (مثلاً مريض `P003` ياخد `ibuprofen 400 mg` ثلاث مرات يومياً؟)، بيدخل على ملف المريض، يفحص الحساسية (بما فيها الحساسية التصالبية زي البنسلين والأموكسيسيلين)، التداخلات مع كل الأدوية اللي بياخدها، وظائف الكلى (`CrCl` / `eGFR`)، قواعد الحمل والأطفال وكبار السن (`Beers Criteria`)، التكرار العلاجي، وتوفر الدواء في الصيدلية — ويطلع حكم واضح: `SAFE` أو `CAUTION` أو `UNSAFE` مع شرح السبب والتوصية.
2. **فحص التداخلات الدوائية (Drug–Drug Interactions):** يكشف التداخلات بين دوائين أو أكتر سواء على مستوى اسم الدواء أو على مستوى الفئة الدوائية (Class-level، زي `warfarin × NSAID`) مع الآلية والتأثير السريري وطريقة التعامل.
3. **الحسابات السريرية الدقيقة:**
   - حساب تصفية الكرياتينين للبالغين بمعادلة **Cockcroft-Gault** وتصنيف حالة الكلى وإظهار قواعد الجرعات اللي بتنطبق عليها.
   - حساب جرعة الأطفال بالوزن (`mg/kg/day`) مع تطبيق الحد الأقصى للجرعة اليومية (`max_daily_dose_mg`) وإطلاق تنبيه لو الجرعة اتقصت عند الحد الأقصى.
   - حساب مؤشر كتلة الجسم (**BMI**) وتصنيف منظمة الصحة العالمية (WHO) ومساحة سطح الجسم (**BSA** بمعادلة Mosteller).
4. **جلب بيانات حقيقية ومباشرة من FDA و NIH RxNorm:** بيسحب النشرات الدوائية الرسمية (Boxed Warnings، موانع الاستعمال، الجرعات، التداخلات)، وبلاغات الأعراض الجانبية الحقيقية من نظام **FAERS**، وتقارير سحب الأدوية (**Recalls**)، وكمان بيوحّد الأسماء التجارية والعلمية عن طريق **NIH RxNorm (RxCUI)** — وبيخزن كل ده في كاش محلي عشان يشتغل أوفلاين بعد أول مرة.
5. **البحث الدلالي في الإرشادات الطبية (RAG):** بيدور في قاعدة معرفة محلية مبنية على ChromaDB فيها إرشادات سريرية ونشرات FDA حقيقية، وبيرجع الأدلة برقم تشابه (Similarity) واقتباس واضح `[S1]`, `[S2]`...
6. **دعم ثنائي اللغة (عربي / إنجليزي):** بيفهم السؤال بالعربي (زي: *"هل يوجد تداخل دوائي بين الوارفارين والأميودارون؟"*)، بيترجم أسماء الأدوية والكلمات الطبية العربية لإنجليزي داخلياً عشان يقدر يشغل الأدوات ويبحث، وبيرد عليك بالعربي مع واجهة تدعم RTL.
7. **العمل بدون مفتاح LLM (Deterministic Evidence Mode):** ميزة قوية جداً في المشروع: لو مفيش أي API Key في ملف `.env`، المشروع مش بيعطل! بيشغل كل أدوات الـ MCP والـ RAG والحسابات الحقيقية وبيطلعلك **تقرير أدلة حتمي ومنظم (Verified Evidence Report)** من غير أي نص مولد أو تأليف.
8. **تسجيل التدخلات الصيدلانية (Audit Trail):** يقدر يسجل تدخلات الصيدلي وتوصياته بشكل دائم في قاعدة البيانات.

---

## 2. التقنيات والأدوات المستخدمة في المشروع

### أ. الـ Backend والـ AI
- **FastAPI + Uvicorn + sse-starlette:** لعمل السيرفر وواجهات الـ REST API والبث المباشر للأحداث (SSE Streaming) للواجهة.
- **LangGraph (`1.2.25`):** لبناء الـ Agent كـ State Machine (عقد وتدفق مشروط وحلقة تقييم ذاتي)، مع ذاكرة محادثات دائمة لكل `thread_id` باستخدام `AsyncSqliteSaver` في `data/checkpoints.db` (و `InMemorySaver` كبديل لو حصل مشكلة).
- **LangChain (`1.5.2`) & Pydantic v2:** لتنسيق الـ Prompts والـ LCEL Chains (`prompt | llm | parser`) وإخراج ردود منظمة (`ClinicalAssessment` و `IntentDecision`).
- **دعم متعدد لمزودي الـ LLM (`backend/llm_factory.py`):** تقدر تبدل المزود بمتغير واحد فقط هو `LLM_PROVIDER` في `.env`:
  - `openai` (الافتراضي: `gpt-4.1-mini`)
  - `gemini` (الافتراضي: `gemini-2.5-flash-lite`)
  - `groq` (الافتراضي: `openai/gpt-oss-120b`)
  - `openrouter` (الافتراضي: `openai/gpt-4.1-mini`)
- **MCP (Model Context Protocol):** مكتبة `fastmcp` (`3.4.13`) + `mcp` (`1.30.0`) + `langchain-mcp-adapters` (`0.3.2`) عن طريق `MultiServerMCPClient` بنظام `stdio` وبجلسات مفتوحة ومستمرة (Persistent Sessions) عشان السرعة.
- **ChromaDB + Embeddings (`backend/rag_store.py`):**
  - قاعدة متجهات دائمة في `data/chroma_db` باستخدام Cosine distance.
  - موديل التضمين `sentence-transformers/all-MiniLM-L6-v2` (384 بُعد).
  - لو Hugging Face غير متاح ومفيش كاش، النظام بينزل أوتوماتيك على نفس الموديل بنسخة **ONNX** المدمجة جوا ChromaDB (`onnxruntime`).
- **tiktoken (`cl100k_base`):** لحساب التوكنز وضغط تاريخ المحادثة والأدلة قبل إرسالها للـ LLM.
- **LangSmith (اختياري):** للتتبع والمراقبة لما تفعل `LANGCHAIN_TRACING_V2=true` وتحط `LANGCHAIN_API_KEY`.

### ب. قواعد البيانات (`SQLite` في مجلد `data/`)
1. `data/clinic.db`: قاعدة بيانات العيادة والصيدلية (بتتنشئ من ملفات `data/seed/*.json`).
2. `data/api_cache.db`: كاش HTTP لردود OpenFDA و RxNorm (صلاحيته الافتراضية 7 أيام = `604800` ثانية).
3. `data/checkpoints.db`: حفظ حالة المحادثات متعددة الأدوار (Multi-turn Memory) في LangGraph.

### ج. الـ Frontend
- **React 19 + TypeScript + Vite 8 + Tailwind CSS v4** مع `lucide-react` للأيقونات و `react-markdown` + `remark-gfm` لعرض الردود والجداول.
- بعد `npm run build` بيتحط في `frontend/dist` و FastAPI بيقدمه مباشرة على نفس الرابط `http://localhost:8000`.

---

## 3. المشروع بيشتغل إزاي من جوه؟ (خطوة بخطوة)

### أولاً: دورة حياة السؤال جوا الـ LangGraph (`backend/graph_agent.py`)

المسار ماشي بالشكل ده:

```
START → context_guard
          ├─(لو Guardrail: انتحار أو برا المجال)─────────────────────────→ final_synthesizer → END
          └─→ intent_router
                ├─(knowledge)──→ rag_retriever ───────────┐
                ├─(tools)──────→ mcp_tool_agent ──────────┼→ clinical_safety_evaluator
                └─(hybrid)─────→ hybrid_clinical_pipeline ┘        │
                       ▲                                           │
                       └──(لو الدرجة < 75 و loops < 2 وفيه نقص)────┘
                                                                   │ (غير كده)
                                                                   ▼
                                                           final_synthesizer → END
```

تفاصيل كل عقدة (Node):

1. **`context_guard` (حارس السياق واللغة):**
   - بيكتشف اللغة (`detect_language`) من نسبة الحروف العربية (لو ≥ 30% يبقى `ar`).
   - بيعمل `normalize_arabic`: يضيف مكافئات إنجليزية في نهاية النص للأسماء العربية (زي: `وارفارين → warfarin`، `تداخل → interaction`) من غير ما يغير النص الأصلي.
   - بيستخرج الكيانات (`extract_entities`): رقم المريض (`P003`)، الأدوية (من قاموس الصيدلية/التداخلات أو باللواحق الدوائية زي `-statin`, `-pril`, `-xaban`)، الجرعات، والـ `mg/kg/day` والتكرار. ولو سؤال قصير متابعة بدون ذكر دواء، بيورث الدواء من الرسالة السابقة.
   - بيفحص حواجز الأمان (`check_guardrails`): لو السؤال فيه مؤشر لإيذاء النفس أو الانتحار بيوقف كل حاجة ويرجع رسالة طوارئ ودعم نفسي، ولو سؤال إنجليزي خارج النطاق الطبي تماماً بيرجع رسالة توضيح للنطاق.
   - بيشغل `ContextWindowGuard`: لو تاريخ المحادثة عدى ميزانية `6000` توكن، بيحتفظ بآخر `6` رسائل كاملة ويلخص الأقدم (عن طريق الـ LLM أو تلخيص استخراجي حتمي `extractive_summary` لو مفيش LLM).

2. **`intent_router` (موجه النية):**
   - لو فيه LLM بيستخدم `with_structured_output(IntentDecision)`، ولو مفيش بيستخدم قواعد الكلمات المفتاحية (`TOOL_KEYWORDS` و `KNOWLEDGE_KEYWORDS`) عشان يختار بين:
     - `knowledge`: أسئلة إرشادية وعلمية → `rag_retriever`.
     - `tools`: أسئلة عن مريض معين، حسابات، تداخلات، فحص FDA، أو مخزون → `mcp_tool_agent`.
     - `hybrid`: محتاج الاتنين → `hybrid_clinical_pipeline`.

3. **عقد جمع الأدلة (`rag_retriever` / `mcp_tool_agent` / `hybrid_clinical_pipeline`):**
   - **`rag_retriever`:** بيبحث في ChromaDB بـ `k=5` و `threshold=0.30` (وكل ما يرجع في loop تاني بيزود `k` ويقلل الـ threshold لحد `0.20` عشان يوسّع البحث).
   - **`mcp_tool_agent`:** لو فيه `patient_id` بينادي `get_patient_profile` الأول. بعدين لو فيه LLM بيشغل حلقة استدعاء أدوات (`_llm_tool_loop` بحد أقصى 4 خطوات)، وكمان دايماً بيشغل المخطط الحتمي `plan_tool_calls` عشان يضمن إن الفحوصات الأساسية (زي `audit_prescription_safety` أو `check_drug_interactions`) تتنفذ حتى لو الـ LLM نسي أداة.
   - **`hybrid_clinical_pipeline`:** بينفذ الـ RAG وأدوات الـ MCP مع بعض بالتوازي (`asyncio.gather`).

4. **`clinical_safety_evaluator` (مقيّم السلامة والأدلة):**
   - بيحسب درجة من `100` اسمها `safety_score` متقسمة لـ 4 أجزاء:
     - **جودة الأدلة المسترجعة (`evidence_relevance`):** `30` نقطة (3 مستندات فأكثر في حالة knowledge/hybrid، أو نجاح الأدوات في حالة tools).
     - **اعتمادية الأدوات (`tool_reliability`):** `25` نقطة (نسبة الأدوات اللي نجحت `ok: true`).
     - **تغطية الأدوية (`drug_coverage`):** `30` نقطة (كل دواء اتذكر في السؤال لازم يتغطى بمصدر RAG أو أداة ناجحة).
     - **سياق المريض (`patient_context`):** `15` نقطة (لو فيه مريض، لازم ملفه يكون اتحمل بنجاح).
   - بيجمع التنبيهات عالية الخطورة (`contraindicated` و `major`) ويرتبها الأخطر أولاً.
   - بيحدد الفجوات (`evidence_gaps`): دواء مش متغطي؟ أداة فشلت؟ ملف مريض متحملش؟ مستندات أقل من 3؟
   - لو الدرجة `< 75` وعدد المحاولات الإضافية `< 2` وفيه فجوات، بيرجع تاني (`loop_requested = True`) للعقدة المسؤولة عن النقص.

5. **`final_synthesizer` (صانع الإجابة النهائية):**
   - بيحزم كل الأدلة في حدود `5000` توكن (`ContextWindowGuard.pack_evidence`) بتوزيع عادل بين البلوكات.
   - لو فيه LLM: بيشغل الـ Prompt المناسب حسب اختيارك (`zero_shot` / `one_shot` / `few_shot` / `cot`) ويرجع كائن `ClinicalAssessment` متنسق فيه: الإجابة، مستوى الخطورة، النتائج الرئيسية، التوصيات، خطوات الاستدلال، ودرجة الثقة.
   - لو مفيش LLM (أو فشل النداء): بيطلع تقرير الأدلة الحتمي `render_evidence_report`.
   - بيحط في الأول تنبيهات الخطورة (لو موجودة)، ولو الدرجة `< 75` بيحط تحذير **LOW EVIDENCE**، وفي الآخر بيضيف المصادر `[S#]` وأدوات MCP المستخدمة والـ `Evidence score` وإخلاء المسؤولية الطبية باللغة المناسبة.

---

### ثانياً: سيرفرات الـ MCP الـ 3 والـ 12 أداة (`mcp_servers/`)

السيرفرات دي مستقلة وبتتواصل مع الباك إند عبر `MCPHub` (`backend/mcp_client.py`) باستخدام `stdio`:

| السيرفر | الملف | الأدوات (4 لكل سيرفر = 12 أداة) | الوظيفة |
|---|---|---|---|
| `openfda_rxnorm` | `mcp_servers/openfda_rxnorm_server.py` | `get_fda_drug_label`<br>`get_fda_adverse_events`<br>`get_fda_drug_recalls`<br>`normalize_drug_rxnorm` | بيجيب نشرة الدواء من OpenFDA، أكتر الأعراض الجانبية في FAERS، تقارير السحب، وتوحيد اسم الدواء لـ RxCUI من NIH RxNorm (بكاش SQLite). |
| `clinical_calculators` | `mcp_servers/clinical_calculators_server.py` | `calculate_creatinine_clearance`<br>`calculate_pediatric_dose`<br>`calculate_bmi_and_bsa`<br>`check_drug_interactions` | حساب CrCl (Cockcroft-Gault)، جرعات الأطفال بالوزن والحد الأقصى، BMI/BSA، وفحص التداخلات الدوائية (دواء × دواء أو فئة × فئة) من SQLite. |
| `clinic_ehr_pharmacy` | `mcp_servers/clinic_ehr_pharmacy_server.py` | `get_patient_profile`<br>`check_pharmacy_inventory`<br>`audit_prescription_safety`<br>`log_clinical_intervention` | قراءة ملف المريض وتحاليله، فحص مخزون الصيدلية وبدائل الدواء، تدقيق سلامة الوصفة بالكامل وإصدار حكم `SAFE/CAUTION/UNSAFE`، وتسجيل تدخلات الصيدلي. |

---

### ثالثاً: البيانات وتجهيزها (`scripts/seed_real_medical_data.py`)

لما بتشغل سكريبت الـ Seed بيعمل 4 مراحل بالترتيب:
1. **تعبئة `data/clinic.db`:** من ملفات `data/seed/` واللي بتحتوي على:
   - `patients.json`: **20** مريض تخيلي بحالات مختلفة (كلى، سكر، قلب، حمل، أطفال، كبار سن، حساسيات).
   - `formulary.json`: **84** دواء في صيدلية العيادة بالأسماء التجارية والكميات والأسعار.
   - `drug_classes.json`: **50** فئة دوائية (زي `nsaid`, `ssri`, `ace_inhibitor`, `statin`, `doac`...).
   - `interactions.json`: **114** قاعدة تداخل دوائي، **24** قاعدة تعديل جرعات الكلى، **21** قاعدة حساسية تصالبية، **14** قاعدة حمل، **5** قواعد أطفال، و **6** قواعد كبار سن (Beers).
2. **سحب نشرات FDA (`fda_label_drugs.json`):** بيسحب النشرات الرسمية لـ **55** دواء من OpenFDA ويحفظها كملفات `.md` جوا `data/clinical_docs/fda_labels/`.
3. **الإرشادات السريرية (`data/clinical_docs/guidelines/`):** فيها **12** ملف إرشادات طبية مكتوبة وموثقة (المضادات الحيوية، مراقبة مضادات التجلط، معايير Beers لكبار السن، السكري، مبادئ التداخلات، فشل القلب، فرط البوتاسيوم و RAAS، الضغط، أمان الميتفورمين الكلوي، جرعات الأطفال، تطاول QT ومتلازمة السيروتونين، وتعديل الجرعات الكلوي).
4. **بناء فهرس ChromaDB (`data/chroma_db`):** بيقسم كل ملفات `.md` على حسب العناوين `##` بحد أقصى `600` حرف للقطعة (`CHUNK_SIZE`) وتداخل `120` حرف (`CHUNK_OVERLAP`)، وبيحفظها بالمتجهات مع الـ metadata (`drug_name`, `drug_class`, `category`, `section`).

---

### رابعاً: هندسة الأوامر (Prompt Engineering Lab) وحساب التكلفة

- **`backend/prompt_lab.py`:** فيه 4 أساليب Prompt Engineering جاهزة بنفس الـ Schema (`ClinicalAssessment`):
  1. `zero_shot`: التعليمات + صيغة الإخراج فقط.
  2. `one_shot`: التعليمات + مثال واحد محلول.
  3. `few_shot`: التعليمات + 3 أمثلة محلولة (warfarin+ibuprofen، جرعة أطفال amoxicillin، metformin مع eGFR 43).
  4. `cot` (Chain-of-Thought): تعليمات بتطلب التفكير خطوة بخطوة في 5 خطوات وكتابتهم في `reasoning_steps`.
- **`TokenCostTracker` (`backend/llm_factory.py`):** بيتتبع عدد توكنز الإدخال والإخراج الفعلي من `usage_metadata` اللي راجعة من مزود الـ LLM، وبيحسب التكلفة الحقيقية بالدولار (`cost_usd`) لكل استدعاء وبالموديل، وتقدر تعدل الأسعار من `.env` (`LLM_PRICE_INPUT_PER_1M` و `LLM_PRICE_OUTPUT_PER_1M`).

---

## 4. واجهة المستخدم (3 تبويبات) والـ API Endpoints

### التبويبات الثلاثة في الواجهة (`frontend/src/`)
1. **Clinical Agent Copilot:** شات تفاعلي مع اختيار المريض وأسلوب الـ Prompt، وأمثلة جاهزة (إنجليزي وعربي). على اليمين فيه لوحة متابعة حية بتعرض: مسار العقد في LangGraph (`NodeStepper`)، درجة الأمان والأدلة، كروت أدوات الـ MCP اللي اشتغلت والزمن بتاعها بالمللي ثانية، شارات المصادر المسترجعة، وعداد التوكنز والتكلفة وضغط السياق (`UsageMeter`).
2. **MCP Servers & Tools:** بيعرض حالة الـ 3 سيرفرات بشكل حي، وكل أداة ووصفها وجدول المعاملات (Parameters) بتاعها المستخرج مباشرة عبر بروتوكول `tools/list`.
3. **Semantic Search & Prompt Lab:** نص الشمال لتجربة البحث الدلالي في ChromaDB مع التحكم المباشر في الـ `Score threshold` و `top-k` والفئة؛ ونص اليمين لمقارنة الـ 4 أساليب Prompt جنب بعض على نفس السؤال والمريض (أو معاينة شكل الـ Prompts وعدد التوكنز التقديري من غير ما تستهلك API Key).

### أهم الـ Endpoints في `backend/main.py`
| الطريقة | المسار | الوظيفة |
|---|---|---|
| `POST` | `/api/chat/stream` | بث حي (SSE) لمراحل تنفيذ الـ Agent والأدوات والمصادر والتكلفة والرد النهائي. |
| `POST` | `/api/chat` | نفس الـ Agent بس بيرد بـ JSON مرة واحدة. |
| `POST` | `/api/prompt-lab/compare` | مقارنة الـ 4 أساليب بالتوازي (يحتاج LLM Key). |
| `POST` | `/api/prompt-lab/preview` | معاينة الـ 4 Prompts وحساب التوكنز بدون LLM Key. |
| `GET` | `/api/mcp/tools` | استكشاف كل أدوات الـ MCP المتاحة حالياً. |
| `GET` | `/api/patients` و `/api/patients/{id}` | عرض المرضى وتفاصيل ملف المريض. |
| `GET` | `/api/inventory` | عرض وبحث أدوية صيدلية العيادة. |
| `GET` | `/api/interventions` | عرض سجل تدخلات الصيادلة. |
| `GET` / `POST` | `/api/kb/stats` و `/api/kb/search` | إحصائيات ChromaDB والبحث الدلالي فيها. |
| `GET` | `/api/health` | فحص حالة الـ LLM والـ MCP والـ ChromaDB والداتابيز والـ Checkpointer. |

---

## 5. هيكل الملفات الرئيسي

```text
medguard-clinical-agent/
├── backend/
│   ├── main.py              # تطبيق FastAPI والـ Endpoints وتقديم الواجهة
│   ├── config.py            # قراءة الإعدادات من .env وإعداد LangSmith
│   ├── graph_agent.py       # بناء وتشغيل LangGraph + المخطط الحتمي + مقيّم السلامة
│   ├── graph_state.py       # تعريف State بتاع الـ Graph والـ Reducers
│   ├── clinical_nlp.py      # كشف اللغة، ترجمة الأدوية العربية، استخراج الكيانات، Guardrails
│   ├── context_manager.py   # عداد التوكنز وضغط المحادثة وتوزيع ميزانية الأدلة
│   ├── llm_factory.py       # التبديل بين OpenAI/Gemini/Groq/OpenRouter وحساب التكلفة
│   ├── mcp_client.py        # MCPHub لفتح وإدارة جلسات السيرفرات الـ 3
│   ├── prompt_lab.py        # Zero-shot / One-shot / Few-shot / CoT + PydanticOutputParser
│   └── rag_store.py         # ChromaDB + all-MiniLM-L6-v2 (SentenceTransformers / ONNX)
├── mcp_servers/
│   ├── common.py            # SQLite helper + توحيد أسماء الأدوية + CachedHttpClient
│   ├── clinical_rules.py    # المعادلات الحسابية ومحرك القواعد السريرية الحتمي
│   ├── openfda_rxnorm_server.py
│   ├── clinical_calculators_server.py
│   └── clinic_ehr_pharmacy_server.py
├── scripts/
│   └── seed_real_medical_data.py  # تهيئة clinic.db وسحب FDA وبناء ChromaDB
├── data/
│   ├── seed/                # ملفات JSON الأساسية (المرضى، الفورميولاري، الفئات، التداخلات، FDA)
│   └── clinical_docs/       # 12 ملف إرشادات طبية + نشرات FDA المسحوبة
├── frontend/                # واجهة React 19 + TypeScript + Vite + Tailwind v4
├── tests/                   # اختبارات pytest الشاملة (unit, MCP stdio, RAG, graph, API, build)
├── docs/                    # وثائق التصميم والـ PRD والمعمارية (01 إلى 06)
├── start.ps1 / start.sh     # سكريبتات التشغيل السريع (ويندوز / لينكس وماك)
├── requirements.txt         # مكتبات البايثون المثبتة بإصدارات متوافقة
└── .env.example             # نموذج ملف الإعدادات ومفاتيح الـ API
```
