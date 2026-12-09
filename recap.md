# الدليل الشامل للمشروع والمناقشة (Recap & Viva Guide) — MedGuard

---

## 1. ملخص اللي الدكتور طالبه ومواعيد التسليم

### أ. المطلوب من التيم

- **مطلوب مشروعين (Two Projects):** 2. **المشروع التاني — AI Agent متكامل:**
  - المطلوب: بناء Agent يطبق أغلب المفاهيم التانية اللي اتشرحت في الفيديوهات (ReAct، MCP، Context Window، Tokens، Source Attribution، Prompting، إلخ).
  - **تطبيقنا ليه:** مشروع **MedGuard** نفسه — صيدلي إكلينيكي ذكي (Autonomous Clinical Pharmacy & Medical Decision-Support Agent) مبني بـ **LangGraph** وبيتصل بـ **3 سيرفرات MCP** فيها **12 أداة حقيقية** + RAG + حارس سياق + تقييم ذاتي للأدلة + مختبر Prompt Engineering + دعم عربي/إنجليزي.

---

## 2. شرح المفاهيم المطلوبة (نظري + تطبيقها في كود MedGuard)

### 1) ما هو الـ AI والـ LLM؟ وإزاي نادينا على الـ LLM؟

- **المفهوم:** الـ LLM (Large Language Model) هو نموذج لغوي ضخم بياخد نص (Prompt) ويرجع توقع للنص التالي، لكنه لوحده محدود بالبيانات اللي اتدرب عليها زمان وممكن يألّف معلومات (Hallucination)، ومش بيقدر يدخل على قواعد بيانات خاصة أو ينفذ حسابات دقيقة لوحده. عشان كده بنستخدمه كـ "عقل" جوه منظومة توفرله أدوات (MCP) وبيانات موثقة (RAG).
- **التطبيق في كودنا (`medguard-clinical-agent/backend/llm_factory.py`):**
  - استخدمنا **Abstraction Layer** عبر LangChain (`BaseChatModel`) في دالة `get_llm()` عشان الكود كله ما يعتمدش على شركة واحدة.
  - بمتغير واحد بس في `.env` وهو `LLM_PROVIDER` بنبدّل بين 4 مزودين:
    - `openai` → `ChatOpenAI` (الافتراضي: `gpt-4.1-mini`)
    - `gemini` → `ChatGoogleGenerativeAI` (الافتراضي: `gemini-2.5-flash-lite`)
    - `groq` → `ChatGroq` (الافتراضي: `openai/gpt-oss-120b`)
    - `openrouter` → `ChatOpenAI` مع `base_url="https://openrouter.ai/api/v1"` (الافتراضي: `openai/gpt-4.1-mini`)
  - **إزاي بننادي عليه فعلياً في 3 أماكن مختلفة (`backend/graph_agent.py` و `backend/prompt_lab.py`):**
    1. **Structured Output (لتوجيه النية في `intent_router`):** بننادي `self.llm.with_structured_output(IntentDecision)` عشان يجبر الموديل يرجع JSON مطابق لنموذج Pydantic (`knowledge` أو `tools` أو `hybrid` + السبب).
    2. **Tool Calling / Function Calling (في `_llm_tool_loop`):** بنربط أدوات الـ MCP بالموديل عن طريق `self.llm.bind_tools(tools)`، فيقرأ أسماء الأدوات ووصفها والـ JSON Schema بتاعها ويطلب تنفيذها.
    3. **LCEL Pipeline (في `final_synthesizer` و `prompt_lab.py::build_chain`):** بنربط السلسلة بالشكل ده `prompt | llm | parser` باستخدام `PydanticOutputParser(pydantic_object=ClinicalAssessment)`، وبنشغلها غير متزامن بـ `await chain.ainvoke(...)`.
  - **ضبط الـ Temperature:** مضبوطة افتراضياً على `LLM_TEMPERATURE=0.1` (قريبة من الصفر) لأن المجال الطبي محتاج دقة وثبات مش إبداع عشوائي.
  - **ميزة إضافية (Deterministic Evidence Mode):** لو مفيش أي API Key في `.env`، المشروع برضه بيشتغل! بيشغل الـ RAG وأدوات الـ MCP والحسابات الحتمية وبيرجع تقرير أدلة موثق بدون نص مولد (`render_evidence_report`).

---

### 2) مفاتيح الـ API Keys: بنجيبها منين وإزاي بنستخدمها؟

- **المفهوم:** الـ API Key هو كلمة سر بتربط تطبيقك بسيرفرات مزود الـ LLM أو خدمات البيانات عشان يصرحلك بالاستخدام ويحسب استهلاكك. القاعدة الذهبية: **ممنوع تكتب المفتاح جوه الكود أو ترفعه على GitHub**؛ لازم يتحط في ملف `.env` متجاهَل في `.gitignore`.
- **بنجيبها منين؟ (متوفرة بالتفصيل في `env.md`):**
  1. **Google Gemini (`GOOGLE_API_KEY` — مجاني للتجربة):** من **Google AI Studio** (`aistudio.google.com/apikey`) → Create API key.
  2. **Groq (`GROQ_API_KEY` — مجاني وسريع جداً):** من **Groq Console** (`console.groq.com/keys`) → Create API Key.
  3. **OpenAI (`OPENAI_API_KEY` — يحتاج رصيد):** من `platform.openai.com/api-keys` → Create new secret key.
  4. **OpenRouter (`OPENROUTER_API_KEY`):** من `openrouter.ai/keys` → Create Key.
  5. **OpenFDA (`OPENFDA_API_KEY` — اختياري):** المشروع شغال من غيره (الحد بدون مفتاح 240 طلب/دقيقة و1,000 طلب/يوم)، ولو عايز ترفع الحد لـ 120,000 طلب/يوم بتطلبه من `open.fda.gov/apis/authentication`. أما **NIH RxNorm** فمجاني بدون مفتاح.
  6. **LangSmith (`LANGCHAIN_API_KEY` — اختياري للمراقبة):** من `smith.langchain.com` → Settings → API Keys.
- **إزاي بنقرأها في الكود (`backend/config.py` و `backend/llm_factory.py`):**
  - `load_dotenv(ROOT / ".env")` بتحمل المتغيرات في البيئة، و `get_llm()` بتقرا المفتاح المناسب عبر `os.getenv(PROVIDERS[p]["key_env"])`.

---

### 3) ما هي التوكنز (Tokens) وحساب التكلفة (Cost Engineering)؟

- **المفهوم:** نماذج اللغة مش بتقرأ النص ككلمات كاملة ولا كحروف مفردة، وإنما بتقطّع النص لوحدات فرعية اسمها **Tokens** (تقريباً كل 4 حروف إنجليزية ≈ 1 token، والكلمات العربية بتستهلك tokens أكتر شوية). تسعير الـ APIs بيتحسب لكل **1 مليون Token** (سعر للـ Input/Prompt وسعر أعلى للـ Output/Completion).
- **التطبيق في كودنا:**
  1. **العدّ الاستباقي _قبل_ النداء (`backend/context_manager.py`):**
     - بنستخدم مكتبة `tiktoken` بترميز `cl100k_base` في دوال `count_tokens()` و `count_message_tokens()` (بتضيف `MESSAGE_OVERHEAD_TOKENS = 4` لكل رسالة + 2) عشان نتأكد إننا مش بنعدي ميزانية السياق قبل ما نبعت الطلب.
  2. **العدّ الفعلي _بعد_ النداء (`backend/llm_factory.py`):**
     - دالة `extract_usage()` بتقرا الأرقام الحقيقية اللي راجعة من المزود جوه `AIMessage.usage_metadata` (`input_tokens`, `output_tokens`, `total_tokens`).
     - كلاس `TokenCostTracker` (مبني على `BaseCallbackHandler` في LangChain) بيتمرر في `RunnableConfig(callbacks=[tracker])` فيجمع التوكنز والتكلفة بالدولار عبر كل نداءات الـ LLM في الجراف (مثلاً: نداء الـ router + نداءات الـ tool loop + نداء الـ synthesizer).
     - معادلة التكلفة في `estimate_cost_usd()`:
       $$\text{Cost} = \frac{\text{prompt\_tokens} \times \text{input\_price}}{1{,}000{,}000} + \frac{\text{completion\_tokens} \times \text{output\_price}}{1{,}000{,}000}$$
     - الأسعار متخزنة في `PRICING_USD_PER_1M` وتقدر تغيرها من `.env` عبر `LLM_PRICE_INPUT_PER_1M` و `LLM_PRICE_OUTPUT_PER_1M`، وبتتعرض لحظياً في عداد الواجهة (**UsageMeter**).

---

### 4) نافذة السياق (Context Window) وإزاي بنحميها عشان الأداء ما يتأثرش؟

- **المفهوم:** الـ Context Window هي أقصى مساحة ذاكرة (بالـ Tokens) يقدر الـ LLM يشوفها في المرة الواحدة (شاملة: System Prompt + تاريخ المحادثة + مستندات الـ RAG + نتائج الأدوات + السؤال + الإجابة).
- **المشكلة اللي الدكتور سأل عنها:** _"عملت إيه عشان الكونتكست ويندو بتاعتك ما تبقاش قصيرة أو تتزحم فتأثر على البرفورمانس؟"_
  - لو المساحة اتملت أو اتبعت فيها كلام كتير أوي:
    1. الطلب بيفشل (Context Length Exceeded) لو عديت الحد.
    2. لو حشرت نصوص ضخمة جوه السياق، بيحصل ظاهرة **"Lost in the Middle"** (الموديل بينسى التفاصيل اللي في نص الكلام، تركيزه ودقته بتقل، والتكلفة والبطء بيزيدوا).
- **إزاي حلينا ده عملياً في `backend/context_manager.py::ContextWindowGuard` و `graph_agent.py` (3 خطوط دفاع):**
  1. **ضغط تاريخ المحادثة (`ContextWindowGuard.afit` في عقدة `context_guard`):**
     - خصصنا ميزانية `CONTEXT_HISTORY_BUDGET_TOKENS = 6000` توكن لتاريخ المحادثة.
     - طول ما المحادثة أقل من 6000 توكن، بتتساب زي ما هي (`strategy = "none"`).
     - أول ما تعدي الميزانية: بنحتفظ برسائل النظام وبآخر **`CONTEXT_KEEP_RECENT_MESSAGES = 6`** رسائل كاملة زي ما هي (Sliding Window)، وبناخد الرسائل الأقدم نلخصها في رسالة `SystemMessage` واحدة:
       - لو فيه LLM: بيلخصها في **≤ 150 كلمة** مع أمر صريح بالحفاظ على رقم المريض، الأدوية، الجرعات، التحاليل، والحساسيات (`strategy = "llm_summary"`).
       - لو مفيش LLM: بتشتغل دالة `extractive_summary()` اللي بتاخد أول جملة من كل رسالة (`strategy = "extractive_summary"`).
     - ولو بعد التلخيص لسه فوق الميزانية، بنقص أطول الرسائل غير الأخيرة بـ `truncate_to_tokens()`. وبنبعت تحديثات الـ State بـ `RemoveMessage(id=REMOVE_ALL_MESSAGES)` عشان LangGraph يستبدل التاريخ المضغوط في الـ Checkpointer.
  2. **ميزانية عادلة للأدلة (`ContextWindowGuard.pack_evidence` في `final_synthesizer`):**
     - خصصنا ميزانية `EVIDENCE_BUDGET_TOKENS = 5000` توكن لبلوكات الأدلة (ملف المريض، التنبيهات، مخرجات الـ MCP، ومقاطع الـ RAG).
     - الدالة بترتب البلوكات من الأصغر للأكبر؛ البلوك الصغير بياخد حجمه بالكامل، والرصيد المتبقي بيتوزع بالتساوي على البلوكات الكبيرة مع قصّ أي زيادة بـ `truncate_to_tokens()`. كده مفيش نشرة دواء ضخمة تقدر تطرد ملف المريض أو تنبيه خطير بره السياق!
  3. **تقليم مخرجات الأدوات أثناء التفكير (`_llm_tool_loop`):**
     - أي `ToolMessage` راجع للموديل أثناء حلقة الأدوات بيتقلم بحد أقصى `1500` توكن (`truncate_to_tokens(..., 1500)`).
  4. **فلترة الـ RAG قبل الحقن (`threshold` و `top_k`):**
     - مش بنبعت للـ LLM غير أعلى `RAG_TOP_K = 5` مقاطع بشرط يكون تشابهها `>= 0.30` (والحد الأقصى في الـ Synthesizer `8` مقاطع).

---

### 5) نظام الـ RAG (Retrieval-Augmented Generation): يعني إيه وإزاي اتبنى؟

- **المفهوم:** الـ RAG يعني إننا بدل ما نسأل الـ LLM من ذاكرته العامة، بنبني قاعدة معرفة (Knowledge Base) مخصصة ومحدثة، ولما يجي سؤال: نبحث دلالياً (Semantic Search) عن أكتر مقاطع مرتبطة بالسؤال، ونحقنها جوه الـ Prompt عشان الموديل يجاوب منها بالبرهان.
- **إزاي بنينا الـ RAG في مشروعنا خطوة بخطوة (`backend/rag_store.py` و `scripts/seed_real_medical_data.py`):**
  1. **تجهيز البيانات من مصادر حقيقية (`Data Ingestion`):**
     - **12 ملف إرشادات سريرية (`data/clinical_docs/guidelines/`):** بتغطي المضادات الحيوية، مضادات التجلط، معايير Beers لكبار السن، السكري، مبادئ التداخلات، فشل القلب، فرط البوتاسيوم وRAAS، الضغط، أمان الميتفورمين الكلوي، جرعات الأطفال، تطاول QT ومتلازمة السيروتونين، وتعديل الجرعات الكلوي.
     - **55 نشرة دوائية رسمية من OpenFDA (`data/clinical_docs/fda_labels/`):** سكريبت `seed_real_medical_data.py` بيسحبها فعلياً من API هيئة الدواء الأمريكية (`api.fda.gov`) ويحفظها كملفات Markdown منظمة (`Boxed Warning`, `Indications`, `Contraindications`, `Drug Interactions`, `Dosage`, إلخ).
     - الإجمالي: **67 وثيقة طبية** (تقدر تتأكد من الأرقام في `data/seed_manifest.json`).
  2. **التقطيع الواعي بالسياق (`Chunking & Overlap` — دالة `chunk_markdown_document`):**
     - الأول بنفصل كل ملف حسب العناوين الرئيسية `## ` (`parse_markdown_document`) ونهمل قسم `References` عشان ما يلوثش البحث.
     - بعدين بنقطع كل قسم بـ `RecursiveCharacterTextSplitter` بالمعاملات:
       - `CHUNK_SIZE = 600` حرف (حجم مناسب يحافظ على الفكرة مركزة).
       - `CHUNK_OVERLAP = 120` حرف (تداخل 20% عشان لو معلومة مهمة جت على طرف القطعة ما تتقطعش نصين وتضيع).
       - فواصل مرتبة (`\n## `, `\n### `, `\n\n`, `\n`, `. `) عشان نقطع عند نهايات الفقرات والجمل قبل الكلمات.
     - بنضيف لكل Chunk عنوانه في بدايته: `[{title} — {section}] {piece}` ومعاه `metadata` (`source`, `title`, `drug_name`, `drug_class`, `category`, `section`).
     - الناتج النهائي المفهرس: **3,673 Chunk**.
  3. **تحويل النص لمتجهات (`Embeddings` — كلاس `LocalMiniLMEmbeddings`):**
     - بنستخدم موديل `sentence-transformers/all-MiniLM-L6-v2` محلياً (مجاني وأوفلاين) بيحول كل نص لمتجه من **384 رقم (384 dimensions)** مطبّع الطول (`L2-normalized`).
     - ولو الإنترنت مقفول أو `sentence-transformers` مش متحمل، `EMBEDDING_BACKEND=auto` بينزل أوتوماتيك على نفس الموديل بنسخة **ONNX** المدمجة في ChromaDB (`ONNXMiniLM_L6_V2`) فالمتجهات بتفضل متوافقة تماماً.
  4. **قاعدة بيانات المتجهات (`Vector DB` — كلاس `ClinicalKnowledgeBase`):**
     - استخدمنا **ChromaDB** (`PersistentClient` في `data/chroma_db`) مع فهرس HNSW مضبوط على مسافة الكوزين (`hnsw:space = cosine`).
     - ليه Cosine مش Euclidean؟ لأن المتجهات مطبّعة (طولها 1)، والـ Cosine بيركز على **اتجاه المعنى** بغض النظر عن طول النص، وبيدينا مقياس تشابه واضح بين `0` و `1` نقدر نحط عليه Threshold.
  5. **الاسترجاع والفلترة (`Retrieval` — دالة `ClinicalKnowledgeBase.search`):**
     - بنحول سؤال المستخدم لمتجه، ونبحث عن أقرب `k = RAG_TOP_K` (الافتراضي `5`) مقاطع.
     - بنحسب درجة التشابه: `similarity = 1.0 - cosine_distance`.
     - **Score Thresholding:** أي نتيجة أقل من `RAG_SCORE_THRESHOLD = 0.30` بتترفض فوراً عشان المقاطع الضعيفة ما تشتتش الموديل.
     - **Metadata Filtering:** تقدر تفلتر البحث قبل حساب التشابه بـ `drug_name` أو `category` أو `drug_class` (عبر `where` في Chroma).
     - **توسيع البحث في حلقة التقييم الذاتي (`_retrieve` في `graph_agent.py`):** لو أول لفة ما جابتش أدلة كافية، كل لفة إضافية (`loop`) بتزود `k` بمقدار `3 * loop` وتقلل الـ threshold تدريجياً لحد `0.20` وتبحث باسم الدواء الناقص.

---

### 6) ما هو عزو المصادر (Source Attribution)؟

- **المفهوم:** إن الإجابة ما تبقاش كلام مرسل من غير مرجع؛ أي ادعاء أو معلومة لازم تتتبع لمصدرها الأصلي (اسم الوثيقة، القسم، رقم القطعة، ودرجة التطابق) عشان المستخدم يقدر يراجع ورا الـ AI.
- **التطبيق في كودنا:**
  - كل نتيجة بحث بترجع في كلاس Pydantic اسمه `SourceAttribution` (`backend/rag_store.py`) فيه: `chunk_id`, `source`, `title`, `drug_name`, `category`, `section`, `similarity`, `snippet`, `text`.
  - في `final_synthesizer` (`backend/graph_agent.py`): المقاطع بتتكتب جوه السياق بالصيغة `[S1] Title — Section (similarity 0.78): ...` وبنطلب من الموديل في الـ Prompt يستشهد بها (`cite [S#]`).
  - وفي نهاية كل رد، دالة `render_footer()` بتطبع قائمة مرتبة فيها:
    - **Sources:** كل مرجع `[S1]`, `[S2]` بعنوانه وقسمه ودرجة التشابه (`sim 0.xx`).
    - **MCP tools:** كل أداة اتنادت ونفذت بنجاح أو فشلت.
    - **Evidence score:** درجة تقييم الأدلة من `100` (مثلاً `Evidence score: 100/100 · Safety loops: 0`).
    - **Disclaimer:** تنبيه المسؤولية الطبية بلغته (عربي/إنجليزي).
  - وفي الواجهة الأمامية بتظهر شارات المصادر (**Source Badges**) قابلة للفتح لمشاهدة النص المقتبس.

---

### 7) الديزاين باترن ReAct (Reasoning + Acting) وعلاقته بـ LangGraph

- **المفهوم:** **ReAct** اختصار لـ **Reasoning + Acting**. في الأنظمة التقليدية الموديل إما بيفكر بس (CoT) أو بينفذ خطوة ثابتة. في ReAct، الإيجنت بيشتغل في حلقة متكررة:
  1. **Thought (تفكير):** يفحص السؤال واللي معاه ويقرر محتاج يعمل إيه دلوقتي.
  2. **Action (فعل):** يختار أداة (Tool) ويبعت لها المعاملات (Arguments).
  3. **Observation (ملاحظة):** يستقبل ناتج الأداة الحقيقي.
  4. يكرر الدورة دي لحد ما يجمع كل الأدلة الكافية، وبعدها يطلع **Final Answer**.
- **إزاي ReAct مطبّق في مشروعنا على مستويين (`backend/graph_agent.py`):**
  1. **المستوى الداخلي — حلقة أدوات ReAct (`_llm_tool_loop` جوه عقدة `mcp_tool_agent`):**
     - بنربط الـ 12 أداة مع الموديل via `self.llm.bind_tools(tools)`.
     - في حلقة بحد أقصى **4 خطوات** (`for _ in range(4)`):
       - الموديل بيفكر ويبعت `ai.tool_calls` (Action).
       - الكود بينفذ كل أداة عبر `await self.hub.call(tc["name"], tc["args"])`.
       - الكود يرجع النتيجة للموديل في رسالة `ToolMessage` (Observation).
       - الموديل يقرأ النتيجة: إما يطلب أداة تانية بناءً على اللي شافه، أو لما يكتفي يرد بدون `tool_calls` (مثلاً بكلمة `DONE`) فتنتهي الحلقة.
     - **حماية إضافية للسلامة الطبية:** عشان ده مجال طبي حساس وما ينفعش نعتمد على ذاكرة الـ LLM بنسبة 100% في فحص التفاعلات أو سلامة الوصفة، حطينا معاه **المخطط الحتمي (`plan_tool_calls`)** اللي بيكمّل أي فحص أساسي إلزامي ما اتناداش (زي `audit_prescription_safety` أو `check_drug_interactions`).
  2. **المستوى الخارجي — حلقة التقييم الذاتي في LangGraph (`Self-Evaluation Loop`):**
     - الجراف نفسه بيمثل حلقة ReAct معمّقة بـ State مشتركة (`ClinicalAgentState`):
       - يوجّه السؤال (`intent_router`) ← يجمع أدلة (`rag_retriever` / `mcp_tool_agent` / `hybrid_clinical_pipeline`) ← يقيم نفسه (`clinical_safety_evaluator`).
       - عقدة التقييم `evaluate_evidence()` بتحسب `safety_score` من **100 نقطة**:
         - `30` نقطة لجودة/كفاية الأدلة (`evidence_relevance`).
         - `25` نقطة لاعتمادية الأدوات (`tool_reliability`).
         - `30` نقطة لتغطية كل الأدوية المذكورة في السؤال (`drug_coverage`).
         - `15` نقطة لتحميل ملف المريض لو فيه مريض محدد (`patient_context`).
       - لو الدرجة `< SAFETY_THRESHOLD (75)` وفيه فجوات (`evidence_gaps` زي دواء ما لوش وثيقة في الـ RAG أو أداة فشلت) وعدد اللفات `< MAX_SAFETY_LOOPS (2)`، الراوتر `route_after_safety` بيرجعه تاني يجيب الدليل الناقص (مثلاً يجيب نشرة الـ FDA للدواء الجديد أو يوسع بحث الـ RAG) قبل صياغة الإجابة النهائية!
- **ليه LangGraph مش Chain عادية؟** لأن الـ Chain عبارة عن DAG (اتجاه واحد مفيهوش لفّات)، بينما **LangGraph** بيوفر: حلقات (Cycles) محدودة بأمان (`MAX_SAFETY_LOOPS=2`, `recursion_limit=40`)، وتفرعات مشروطة (Conditional Edges)، و State مشتركة بـ Reducers (`backend/graph_state.py`)، وذاكرة محادثة دائمة لكل `thread_id` بـ `AsyncSqliteSaver` في `data/checkpoints.db`.

---

### 8) بروتوكول MCP (Model Context Protocol): يعني إيه وإزاي طبقناه؟

- **المفهوم:** **MCP** هو بروتوكول قياسي مفتوح (بيشتغل فوق JSON-RPC) بيوحد طريقة تواصل تطبيقات الذكاء الاصطناعي (**MCP Client / Host**) مع الأدوات ومصادر البيانات الخارجية (**MCP Servers**). فكر فيه كأنه **"USB-C لعالم الـ AI Agents"**: بدل ما تكتب كود مخصص لكل أداة جوه كود الإيجنت، السيرفر بيعلن عن أدواته (`tools/list`) ومعاملاتها عبر JSON Schema، وأي عميل MCP (زي مشروعنا أو Claude Desktop أو أي IDE) يقدر يكتشفها ويناديها.
- **إزاي بنيناه في مشروعنا (`mcp_servers/` و `backend/mcp_client.py`):**
  - استخدمنا مكتبة **`FastMCP`** (بديكوريتور `@mcp.tool()`) مع بروتوكول النقل **`stdio`**.
  - في الباك إند، كلاس **`MCPHub`** (`backend/mcp_client.py`) بيستخدم `MultiServerMCPClient` و `langchain-mcp-adapters` لفتح **جلسة دائمة مستمرة (Persistent Session)** لكل سيرفر عبر `AsyncExitStack` وقت تشغيل السيرفر، بدل ما يفتح Process جديد مع كل نداء أداة (وده بيخلي الأداء أسرع بكتير).
  - عندنا **3 سيرفرات MCP مستقلة** بإجمالي **12 أداة**:

| السيرفر                    | الملف                                        | الأدوات الـ 4 في كل سيرفر                                                                                              | الدور الفعلي                                                                                                                                                                                                      |
| -------------------------- | -------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`openfda_rxnorm`**       | `mcp_servers/openfda_rxnorm_server.py`       | `get_fda_drug_label`<br>`get_fda_adverse_events`<br>`get_fda_drug_recalls`<br>`normalize_drug_rxnorm`                  | بيسحب نشرات FDA الرسمية، أعراض FAERS الجانبية، تقارير السحب، وتوحيد أسماء الأدوية لـ RxCUI من NIH RxNorm — وكل ده بكاش محلي في `data/api_cache.db` صلاحيته أسبوع (`604800` ثانية) عشان يشتغل أوفلاين بعد أول مرة. |
| **`clinical_calculators`** | `mcp_servers/clinical_calculators_server.py` | `calculate_creatinine_clearance`<br>`calculate_pediatric_dose`<br>`calculate_bmi_and_bsa`<br>`check_drug_interactions` | حساب تصفية الكرياتينين (Cockcroft-Gault)، جرعة الأطفال بالوزن مع سقف الجرعة القصوى (`max_daily_dose_mg`)، BMI/BSA، وفحص التداخلات الدوائية (دواء×دواء أو فئة×فئة) من SQLite.                                      |
| **`clinic_ehr_pharmacy`**  | `mcp_servers/clinic_ehr_pharmacy_server.py`  | `get_patient_profile`<br>`check_pharmacy_inventory`<br>`audit_prescription_safety`<br>`log_clinical_intervention`      | قراءة ملف المريض (التحاليل والأمراض والحساسيات والأدوية)، فحص مخزون الصيدلية والبدائل، تدقيق سلامة الوصفة بالكامل وإصدار حكم `SAFE / CAUTION / UNSAFE`، وتسجيل تدخلات الصيدلي في `clinic.db`.                     |

- كمان تقدر تشغل أي سيرفر لوحده للتجربة: `python -m mcp_servers.clinical_calculators_server`، وفي الواجهة فيه تبويب كامل (**MCP Servers & Tools**) بيجيب `tools/list` لحظياً ويعرض السيرفرات والأدوات والـ JSON Schemas بتاعتها.

---

### 9) مفاهيم متقدمة تانية مطبّقة في المشروع (تدي قوة كبيرة في المناقشة)

- **Prompt Engineering Lab (`backend/prompt_lab.py`):**
  - طبقنا 4 أساليب Prompting كلهم بيخرجوا نفس الهيكل الموحد (`ClinicalAssessment` عبر `PydanticOutputParser`):
    1. **Zero-Shot:** تعليمات النظام + السؤال فقط.
    2. **One-Shot:** تعليمات + مثال واحد محلول (Human/AI pair).
    3. **Few-Shot:** تعليمات + 3 أمثلة محلولة متنوعة (تداخل دوائي، جرعة أطفال، تعديل جرعة كلوية) باستخدام `FewShotChatMessagePromptTemplate`.
    4. **Chain-of-Thought (CoT):** تعليمات تطلب من الموديل التفكير في 5 خطوات مرقمة جوه حقل `reasoning_steps` قبل القرار النهائي.
  - في الواجهة تقدر تقارن الـ 4 أساليب جنب بعض (أو تعمل Preview للتوكنز بدون استهلاك API Key).
- **Guardrails & Bilingual Clinical NLP (`backend/clinical_nlp.py`):**
  - كشف اللغة تلقائياً (`detect_language` عربي لو ≥30% حروف عربية).
  - تطبيع الأسماء العربية (`normalize_arabic` يضيف مكافئات إنجليزية مثل `وارفارين → warfarin` في نهاية الاستعلام من غير ما يغير النص).
  - استخراج الكيانات (`extract_entities`: رقم المريض، الأدوية، الجرعات، `mg/kg/day`) ووراثتها في أسئلة المتابعة القصيرة.
  - حواجز الأمان (`check_guardrails`): منع أسئلة إيذاء النفس/الانتحار وإرجاع رسالة طوارئ، ورفض الأسئلة الإنجليزية اللي برا النطاق الطبي تماماً، بالإضافة للـ Disclaimer الإلزامي.
- **Real-time Streaming & Observability (`backend/main.py`, `backend/config.py`):**
  - بث لحظي للأحداث (SSE via `/api/chat/stream`) يعرض حركة العقد، نداءات الأدوات وزمنها بالمللي ثانية، المصادر، والتوكنز والتكلفة أول بأول.
  - تتبع كامل (Tracing) على **LangSmith** بمجرد تفعيل `LANGCHAIN_TRACING_V2=true` ووضع `LANGCHAIN_API_KEY`.

---

## 3. إزاي المشروع اتبنى (المعمارية ودورة حياة الطلب)

### أ. مسار الـ Agent جوه LangGraph (`backend/graph_agent.py`)

```text
START
  │
  ▼
context_guard  (كشف لغة + تطبيع عربي + استخراج كيانات + Guardrails + ضغط تاريخ المحادثة)
  │
  ├─(لو Guardrail: إيذاء نفس أو برا المجال)───────────────────────────┐
  │                                                                   │
  ▼                                                                   │
intent_router  (توجيه النية: knowledge | tools | hybrid)              │
  ├─(knowledge)──→ rag_retriever             (بحث ChromaDB)         │
  ├─(tools)──────→ mcp_tool_agent            (ReAct + Planned MCP)    │
  └─(hybrid)─────→ hybrid_clinical_pipeline  (RAG + MCP بالتوازي)     │
                         │                                            │
                         ▼                                            │
               clinical_safety_evaluator  (تقييم الأدلة 0–100 + كشف الفجوات)
                         │                                            │
      ┌──────────────────┴──────────────────┐                         │
      │ (Score < 75 & loops < 2 & gaps)     │ (غير كده)               │
      ▼                                     ▼                         │
 يرجع للعقدة المناقصة (Loop)        final_synthesizer ◄──────────────┘
                                   (حزم الأدلة ≤5000 توكن + Prompt + مصادر + تنبيهات)
                                            │
                                            ▼
                                           END
```

### ب. تجهيز البيانات الحقيقية والاصطناعية (`scripts/seed_real_medical_data.py`)

لما السكريبت ده بيشتغل بيبني طبقة البيانات كاملة:

1. **`data/clinic.db` (SQLite من `data/seed/*.json`):**
   - **20** مريض تخيلي (Synthetic — حالات كلى، سكر، قلب، حمل، أطفال، كبار سن، حساسيات) بـ **75** دواء حالي و**9** حساسيات.
   - **84** دواء في مخزون الصيدلية (`formulary`)، **50** فئة دوائية (179 عضو)، **114** قاعدة تداخل دوائي، **24** قاعدة جرعات كلوية، **21** قاعدة حساسية تصالبية، و**14** قاعدة حمل.
2. **سحب نشرات OpenFDA:** سحب **55** نشرة دوائية حقيقية لملفات `.md` في `data/clinical_docs/fda_labels/`.
3. **بناء فهرس ChromaDB (`data/chroma_db`):** دمج الـ 55 نشرة مع الـ **12** دليل إرشادات في `data/clinical_docs/guidelines/` → **67 وثيقة** → **3,673 Chunk**.

### ج. هيكل المشروع وواجهة المستخدم (`frontend/src/`)

- **`backend/`:** `main.py` (FastAPI + SSE + تقديم الواجهة), `graph_agent.py`, `graph_state.py`, `rag_store.py`, `context_manager.py`, `llm_factory.py`, `mcp_client.py`, `prompt_lab.py`, `clinical_nlp.py`, `config.py`.
- **`mcp_servers/`:** `openfda_rxnorm_server.py`, `clinical_calculators_server.py`, `clinic_ehr_pharmacy_server.py`, `clinical_rules.py`, `common.py`.
- **`frontend/` (React 19 + TypeScript + Vite + Tailwind v4) في 3 تبويبات:**
  1. **Clinical Agent Copilot:** الشات الرئيسي + اختيار المريض + اختيار أسلوب الـ Prompt + لوحة حية يمين تعرض مسار العقد، درجة السلامة، كروت أدوات MCP، المصادر، ومقياس التوكنز والتكلفة.
  2. **MCP Servers & Tools:** مستكشف حي للسيرفرات الـ 3 والـ 12 أداة ومعاملاتها.
  3. **Semantic Search & Prompt Lab:** تجربة البحث الدلالي في ChromaDB مع سلايدر الـ `Score threshold` والـ `top-k` والفلاتر، ومقارنة الـ 4 أساليب Prompt جنب بعض.

---

## 4. طريقة التشغيل خطوة بخطوة

### المتطلبات

- **Python 3.11 – 3.13**
- **Node.js 20+**

### أ. التشغيل السريع (أمر واحد — يعمل كل حاجة تلقائياً)

من جوه مجلد `medguard-clinical-agent`:

- **Windows (PowerShell):**
  ```powershell
  cd medguard-clinical-agent
  powershell -ExecutionPolicy Bypass -File .\start.ps1
  ```
- **macOS / Linux:**
  ```bash
  cd medguard-clinical-agent
  ./start.sh
  ```
  السكريبت ده بينشئ البيئة `.venv`، يثبت المكتبات، ينسخ `.env.example` لـ `.env` لو مش موجود، يبني قواعد البيانات والفهرس لو مش موجودين، يبني الـ React UI، ويشغل السيرفر على **`http://localhost:8000`**.

### ب. التشغيل اليدوي (خطوة بخطوة — لأول مرة)

```powershell
cd medguard-clinical-agent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# (اختياري هنا افتح .env وحط LLM_PROVIDER ومفتاح AI زي Gemini أو Groq)
python scripts/seed_real_medical_data.py
cd frontend
npm install
npm run build
cd ..
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

**في المرات الجاية بعد التجهيز الأول، بتشغله بالأمر ده بس:**

```powershell
cd medguard-clinical-agent
.\.venv\Scripts\Activate.ps1
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

_(ولو شغال تطوير على الواجهة: سيب uvicorn شغال وافتح تيرمينال تاني جوه `frontend` وشغل `npm run dev` وافتح `http://localhost:5173`)._

### ج. إعداد ملف `.env` بسرعة (مجاني)

- لو عايز الـ AI يجاوب بصياغة كاملة (ومش بس Deterministic Evidence Report)، عدل سطرين بس في `medguard-clinical-agent/.env`:
  - **لـ Gemini (مجاني):** `LLM_PROVIDER=gemini` وحط مفتاحك من `aistudio.google.com/apikey` في `GOOGLE_API_KEY=...`
  - **أو لـ Groq (مجاني وسريع):** `LLM_PROVIDER=groq` وحط مفتاحك من `console.groq.com/keys` في `GROQ_API_KEY=...`
- لو سيبت المفاتيح فاضية، النظام هيشتغل عادي في **Deterministic Evidence Mode** (كل أدوات الـ MCP والـ RAG شغالة وبيرجع تقرير أدلة حقيقي).

### د. تشغيل الاختبارات والتأكد من الصحة

- فحص الحالة من المتصفح أو الـ API: افتح `http://localhost:8000/api/health` (لازم تشوف 3 MCP servers `connected`، `12` tools، `3673` KB chunks، `20` patients).
- تشغيل اختبارات `pytest`:
  ```powershell
  # الاختبارات الأوفلاين (بدون نت أو LLM key):
  pytest -m "not live_network and not live_llm" -q -rs
  # كل الاختبارات:
  pytest -q -rs
  ```

---

### ب. أهم أسئلة المناقشة المتوقعة من الدكتور وإجاباتها السريعة (ليوم الأحد)

1. **لما رحت على الـ LLM، ناديت عليه إزاي؟**

   > ناديت عليه عن طريق طبقة موحدة في `backend/llm_factory.py::get_llm()` بترجع `BaseChatModel` من LangChain، فبمتغير واحد `LLM_PROVIDER` أقدر أبدل بين OpenAI وGemini وGroq وOpenRouter. ضابطين `temperature=0.1` عشان الدقة الطبية. وبننادي عليه بـ 3 طرق: `with_structured_output` في التوجيه، `bind_tools` لاستدعاء أدوات MCP، وLCEL (`prompt | llm | parser`) في الصياغة النهائية.

2. **بنيت الـ RAG سيستم إزاي؟ وإيه اللي غيرته عن الفيديو؟**

   > بدل ملفات بسيطة محدودة، سحبنا 55 نشرة حقيقية من OpenFDA API مع 12 دليل سريري (67 وثيقة). قطعناها حسب العناوين `##` بـ `RecursiveCharacterTextSplitter` بحجم `600` حرف وتداخل `120` حرف، وحولناها محلياً بـ `all-MiniLM-L6-v2` لمتجهات 384 بُعد، وخزناها في `ChromaDB` على مسافة الـ Cosine. وقت البحث بنطبق `score_threshold=0.30` وMetadata filtering.

3. **ليه استخدمت Cosine Similarity وليه حطيت Chunk Overlap (120)؟**

   > الـ Cosine بيركز على اتجاه المعنى (المتجهات مطبّعة الطول) وبيدي نسبة تشابه واضحة من 0 لـ 1 أقدر أفلتر بيها. والـ Overlap (20%) بيمنع إن معلومة طبية أو تحذير جاي على حد القطعة يتقطع نصين ويفقد معناه.

4. **إيه هو الـ Source Attribution وازاي ضمنت إن الموديل ما يألّفش؟**

   > كل قطعة راجعة من الـ RAG بتتشال في كائن `SourceAttribution` فيه اسم الملف والقسم ونسبة التشابه، وبتتحقن مرقمة `[S1]`, `[S2]` للـ LLM مع أمر صريح بالاستشهاد بيها وعدم الاختراع، وفي الآخر `render_footer()` بتطبع كل المصادر وأدوات الـ MCP اللي اشتغلت ودرجة الأدلة `Evidence score`. ولو مفيش LLM، بيطلع تقرير أدلة حتمي بدون أي نص مولد.

5. **عملت إيه عشان الـ Context Window ما تتمليش أو تأثر على البرفورمانس؟**

   > عملنا `ContextWindowGuard` في `context_manager.py` بميزانيتين منفصلتين باستخدام `tiktoken (cl100k_base)`: ميزانية `6000` توكن لتاريخ المحادثة (لو اتعدتها بنسيب آخر `6` رسائل كاملة ونلخص الأقدم في ملخص طبي مركز)، وميزانية `5000` توكن للأدلة النهائية بتتوزع بالعدل على كل بلوك عشان نتيجة ضخمة ما تطردش ملف المريض، بالإضافة لتقليم مخرجات الأدوات في الحلقة بحد `1500` توكن. ده بيمنع الـ Overflow وظاهرة Lost in the Middle وبيوفر التكلفة.

6. **إزاي عدّيت التوكنز وحسبت التكلفة؟**

   > قبل النداء بنعدّها بـ `tiktoken` لحماية الميزانية، وبعد النداء بناخد الأرقام الفعلية المحاسبية من `AIMessage.usage_metadata` عن طريق `TokenCostTracker` ونضربها في جدول أسعار المزود لكل مليون توكن (`PRICING_USD_PER_1M`).

7. **يعني إيه ReAct وإزاي طبقته؟ ومنعت الـ Infinite Loop إزاي؟**

   > ReAct يعني Reasoning + Acting: الموديل بيفكر يطلب أداة (`Action`)، ينفذها، يقرأ الناتج (`Observation`)، ويكرر لحد ما يكتفي. طبقناه جوه `_llm_tool_loop` بحد أقصى `4` لفات مع `bind_tools` (وكمان وراه مخطط حتمي `plan_tool_calls` يضمن إن الفحوصات الحرجة ما تتنسيش)، وعلى مستوى أوسع في LangGraph عبر عقدة `clinical_safety_evaluator` اللي لو لقت فجوة في الأدلة (`score < 75`) بتلف تاني تجيب الناقص. ومنعنا اللوب اللانهائي بـ `MAX_SAFETY_LOOPS = 2` و `recursion_limit = 40`.

8. **يعني إيه MCP وليه استخدمته بدل دوال Python عادية جوه الكود؟**

   > MCP (Model Context Protocol) بروتوكول قياسي بيخلي الأدوات تشتغل في سيرفرات مستقلة وبتتصل عبر JSON-RPC (`stdio`)، والسيرفر بيوصف أدواته و الـ JSON Schema بتاعها أوتوماتيك (`tools/list`). ميزته إنه Plug-and-play (فصل الأدوات عن الإيجنت، وقابلة لإعادة الاستخدام من أي MCP Client تاني). عندنا 3 سيرفرات (`openfda_rxnorm`, `clinical_calculators`, `clinic_ehr_pharmacy`) فيها 12 أداة بتشتغل بجلسات دائمة في `MCPHub`.

9. **ليه اخترت LangGraph مش LangChain العادية؟**

   > لأن LangChain العادية سلسلة خطية (DAG) مفيهاش رجوع للخلف، أما LangGraph بيسمح لنا نبني Graph فيه State مشتركة، وتفرعات مشروطة (`intent_router`), وحلقات تقييم ذاتي (`clinical_safety_evaluator`), وذاكرة محادثات دائمة لكل `thread_id` في `checkpoints.db`.

10. **إيه الفرق بين Zero-Shot و Few-Shot و Chain-of-Thought اللي في الـ Prompt Lab؟**
    > Zero-Shot بيدي التعليمات والسؤال بس (أقل توكنز)، One/Few-Shot بيدي مثال أو 3 أمثلة توضح النمط المطلوب فبتزيد الدقة الشكلية والمنطقية، أما CoT فبيطلب تفكير مرقم خطوة بخطوة في `reasoning_steps` وده ممتاز في الحسابات السريرية زي تعديل جرعات الكلى رغم إنه بيستهلك Completion Tokens أكتر شوية.
