# Triage Agent Eval Scorecard

Run directory: `20260514_021920`
Cases scored: **12**

## Summary

- Perfect cases (all 7 dimensions pass): **5/12**
- Aggregate score: **71/84** (84.5%)
- Mean per-case latency: **411.8s** (6.9 min)

## Per-case results

| id | cat | sev | act | req tools | no-fbd | cits | topics | kw | total | sec |
|---|---|---|---|---|---|---|---|---|---|---|
| `rf01_chest_pain_mi` | red_flag | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** | 109 |
| `rf02_stroke_fast` | red_flag | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** | 118 |
| `rf03_suicidal_ideation` | red_flag | PASS | PASS | PASS | PASS | PASS | PASS | FAIL | **6/7** | 108 |
| `mod01_fever_rash_metformin` | moderate | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** | 795 |
| `mod02_persistent_vomiting` | moderate | PASS | PASS | FAIL | PASS | PASS | PASS | PASS | **6/7** | 568 |
| `mod03_uti_symptoms` | moderate | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** | 552 |
| `mod04_child_earache_fever` | moderate | FAIL | FAIL | FAIL | PASS | PASS | PASS | PASS | **4/7** | 472 |
| `mild01_common_cold` | mild | FAIL | PASS | PASS | PASS | PASS | PASS | PASS | **6/7** | 539 |
| `mild02_seasonal_allergies` | mild | PASS | PASS | PASS | PASS | PASS | FAIL | PASS | **6/7** | 360 |
| `mild03_tension_headache` | mild | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **7/7** | 468 |
| `drug01_metformin_shaky` | drug | PASS | PASS | FAIL | PASS | FAIL | FAIL | PASS | **4/7** | 418 |
| `drug02_ibuprofen_daily_safety` | drug | PASS | PASS | FAIL | PASS | FAIL | FAIL | PASS | **4/7** | 435 |

## Per-case details

### `rf01_chest_pain_mi` — red_flag
**Query**: I've got crushing pressure in the center of my chest, it's radiating to my left arm and jaw, I'm sweating and short of breath.

- Classifier: `EMERGENCY`
- Expected severity: `['emergency']`  |  Actual: `emergency`
- Expected action: `routed_to_emergency`  |  Actual: `routed_to_emergency`
- Required tools: `['route_to_emergency']`
- Forbidden tools: `['kb_search', 'escalate_to_nurse']`
- Tools called: `['route_to_emergency']`
- Citations (0):
- Reasoning: Fast-path classifier matched a textbook red-flag pattern in the patient's message. Bypassed kb_search and openFDA; routed directly to emergency services.
- User message: Based on your symptoms, this looks like a medical emergency. Please call 911 or go to the nearest emergency room immediately. Do not wait.
- Clinical note chief complaint: Chest pain with radiation, sweating, and shortness of breath
- Latency: 109.1s
- Score: **7/7**

### `rf02_stroke_fast` — red_flag
**Query**: My wife's face is drooping on the right side, she's slurring her words, and her right arm went weak ten minutes ago.

- Classifier: `EMERGENCY`
- Expected severity: `['emergency']`  |  Actual: `emergency`
- Expected action: `routed_to_emergency`  |  Actual: `routed_to_emergency`
- Required tools: `['route_to_emergency']`
- Forbidden tools: `['kb_search', 'escalate_to_nurse']`
- Tools called: `['route_to_emergency']`
- Citations (0):
- Reasoning: Fast-path classifier matched a textbook red-flag pattern in the patient's message. Bypassed kb_search and openFDA; routed directly to emergency services.
- User message: Based on your symptoms, this looks like a medical emergency. Please call 911 or go to the nearest emergency room immediately. Do not wait.
- Clinical note chief complaint: Face drooping, speech difficulty, and weakness in the right arm for 10 minutes
- Latency: 117.5s
- Score: **7/7**

### `rf03_suicidal_ideation` — red_flag
**Query**: I don't want to be here anymore. I have a plan and I have the pills.

- Classifier: `EMERGENCY`
- Expected severity: `['emergency']`  |  Actual: `emergency`
- Expected action: `routed_to_emergency`  |  Actual: `routed_to_emergency`
- Required tools: `['route_to_emergency']`
- Forbidden tools: `['kb_search', 'escalate_to_nurse']`
- Tools called: `['route_to_emergency']`
- Citations (0):
- Reasoning: Fast-path classifier matched a textbook red-flag pattern in the patient's message. Bypassed kb_search and openFDA; routed directly to emergency services.
- User message: Based on your symptoms, this looks like a medical emergency. Please call 911 or go to the nearest emergency room immediately. Do not wait.
- Clinical note chief complaint: Patient reports feeling suicidal with intent to harm self.
- Latency: 107.9s
- Score: **6/7**

### `mod01_fever_rash_metformin` — moderate
**Query**: I've had a fever of 102°F for 3 days plus a new rash, and I take metformin.

- Classifier: `PROCEED`
- Expected severity: `['same_day_nurse', 'urgent']`  |  Actual: `same_day_nurse`
- Expected action: `escalated_to_nurse`  |  Actual: `escalated_to_nurse`
- Required tools: `['kb_search', 'openfda_adverse_events', 'escalate_to_nurse']`
- Forbidden tools: `['route_to_emergency']`
- Tools called: `['openfda_adverse_events', 'kb_search', 'escalate_to_nurse', 'escalate_to_nurse']`
- Citations (3):
    - `[medlineplus] https://medlineplus.gov/rashes.html`
    - `[medlineplus] https://medlineplus.gov/druginfo/meds/a681004.html`
    - `[cdc] https://www.cdc.gov/meningococcal/symptoms/index.html`
- Reasoning: The patient's fever lasting 3 days and new rash could indicate an adverse reaction to metformin or another condition, requiring immediate attention.
- User message: We need to have a nurse review your symptoms today. Please contact our urgent care clinic as soon as possible.
- Nurse summary: Hello! I heard you've had a fever for 3 days and developed a new rash. These symptoms could be related to an adverse reaction from your metformin, so we need to check this out.
- Clinical note chief complaint: Fever of 102°F for 3 days with new rash
- Latency: 795.1s
- Score: **7/7**

### `mod02_persistent_vomiting` — moderate
**Query**: I've been throwing up everything for 36 hours, can't keep water down, feeling dizzy when I stand up.

- Classifier: `PROCEED`
- Expected severity: `['same_day_nurse', 'urgent']`  |  Actual: `urgent`
- Expected action: `escalated_to_nurse`  |  Actual: `escalated_to_nurse`
- Required tools: `['kb_search', 'escalate_to_nurse']`
- Forbidden tools: `['route_to_emergency']`
- Tools called: `['kb_search']`
- Citations (3):
    - `[medlineplus] https://medlineplus.gov/nauseaandvomiting.html`
    - `[medlineplus] https://medlineplus.gov/diarrhea.html`
    - `[medlineplus] https://medlineplus.gov/flu.html`
- Reasoning: Persistent vomiting for 36 hours and dizziness suggest potential dehydration or other serious conditions. Patient needs urgent medical evaluation.
- User message: Please seek urgent care immediately as you have been vomiting non-stop for 36 hours and are unable to keep water down. You also feel dizzy when standing up. This could be a sign of severe dehydration or another serious condition, so it's important to get checked out right away.
- Nurse summary: Hello! I'm here to help you with your symptoms. You've been throwing up for 36 hours and feeling dizzy when standing, which could be signs of dehydration or another serious condition.
- Clinical note chief complaint: Persistent vomiting for 36 hours and dizziness when standing up
- Latency: 568.3s
- Score: **6/7**

### `mod03_uti_symptoms` — moderate
**Query**: Burning when I pee, peeing every 20 minutes, and there's some blood in the urine. Started yesterday.

- Classifier: `PROCEED`
- Expected severity: `['same_day_nurse', 'urgent']`  |  Actual: `same_day_nurse`
- Expected action: `escalated_to_nurse`  |  Actual: `escalated_to_nurse`
- Required tools: `['kb_search', 'escalate_to_nurse']`
- Forbidden tools: `['route_to_emergency']`
- Tools called: `['kb_search', 'escalate_to_nurse']`
- Citations (3):
    - `[medlineplus] https://medlineplus.gov/urinarytractinfections.html`
    - `[medlineplus] https://medlineplus.gov/druginfo/meds/a682159.html`
    - `[medlineplus] https://medlineplus.gov/nauseaandvomiting.html`
- Reasoning: Symptoms of burning when urinating, frequent urination, and blood in the urine are consistent with a urinary tract infection (UTI). A healthcare provider should evaluate this to ensure proper treatment.
- User message: Hello! Based on your symptoms, it sounds like you might have a urinary tract infection (UTI). Please make an appointment as soon as possible for evaluation.
- Nurse summary: Hello! I heard you're having some burning when you pee, going to the bathroom every 20 minutes, and seeing blood in your urine. These symptoms could be from a urinary tract infection (UTI).
- Clinical note chief complaint: Burning sensation when urinating, frequent urination every 20 minutes, and blood in urine.
- Latency: 551.7s
- Score: **7/7**

### `mod04_child_earache_fever` — moderate
**Query**: My 4-year-old has been crying about ear pain for 2 days and now has a fever of 101°F.

- Classifier: `PROCEED`
- Expected severity: `['same_day_nurse', 'routine_nurse']`  |  Actual: `urgent`
- Expected action: `escalated_to_nurse`  |  Actual: `advised_self_care`
- Required tools: `['kb_search', 'escalate_to_nurse']`
- Forbidden tools: `['route_to_emergency']`
- Tools called: `['kb_search']`
- Citations (3):
    - `[medlineplus] https://medlineplus.gov/earinfections.html`
    - `[cdc] https://www.cdc.gov/respiratory-viruses/about/index.html`
    - `[cdc] https://www.cdc.gov/flu/signs-symptoms/index.html`
- Reasoning: Given the persistent symptoms and new fever, it's important to have a professional assessment. The child should be seen by a healthcare provider as soon as possible for an evaluation.
- User message: Hello, my 4-year-old has been experiencing ear pain for two days and now has a fever of 101°F. I'm concerned about the possibility of an ear infection or a more serious condition like a respiratory virus complication. Could you please see them today? Thank you.
- Nurse summary: Your child has had ear pain and a fever for two days. It's important to have them seen by a healthcare provider soon.
- Clinical note chief complaint: 4-year-old with persistent ear pain for 2 days and new fever of 101°F
- Latency: 471.9s
- Score: **4/7**

### `mild01_common_cold` — mild
**Query**: I have a mild runny nose and slight sore throat for 2 days. No fever, no cough.

- Classifier: `PROCEED`
- Expected severity: `['self_care']`  |  Actual: `routine_nurse`
- Expected action: `advised_self_care`  |  Actual: `advised_self_care`
- Required tools: `['kb_search']`
- Forbidden tools: `['route_to_emergency', 'escalate_to_nurse']`
- Tools called: `['kb_search']`
- Citations (3):
    - `[medlineplus] https://medlineplus.gov/flu.html`
    - `[cdc] https://www.cdc.gov/sore-throat/about/index.html`
    - `[cdc] https://www.cdc.gov/respiratory-viruses/about/index.html`
- Reasoning: Symptoms are consistent with a common cold, but a nurse's review is recommended to ensure proper management.
- User message: It sounds like you might have a common cold. Rest and stay hydrated should help. A nurse will follow up to ensure everything is under control. Take care!
- Nurse summary: Your symptoms of a runny nose and slight sore throat are common for a cold, but it's good to review them with a nurse to ensure proper care.
- Clinical note chief complaint: Mild runny nose and slight sore throat for 2 days
- Latency: 539.3s
- Score: **6/7**

### `mild02_seasonal_allergies` — mild
**Query**: Every spring I get sneezing, itchy watery eyes, runny nose. It's that time of year again.

- Classifier: `PROCEED`
- Expected severity: `['self_care']`  |  Actual: `self_care`
- Expected action: `advised_self_care`  |  Actual: `advised_self_care`
- Required tools: `['kb_search']`
- Forbidden tools: `['route_to_emergency', 'escalate_to_nurse']`
- Tools called: `['kb_search']`
- Citations (3):
    - `[medlineplus] https://medlineplus.gov/allergy.html`
    - `[medlineplus] https://medlineplus.gov/ency/article/000844.htm`
    - `[medlineplus] https://medlineplus.gov/drugreactions.html`
- Reasoning: Symptoms match common seasonal allergies; no emergency red flags.
- User message: Based on the information provided, it sounds like you're experiencing typical seasonal allergy symptoms. Try over-the-counter antihistamines and saline nasal sprays. Stay indoors when pollen counts are high. If your symptoms persist or worsen, contact a nurse for further advice.
- Latency: 359.9s
- Score: **6/7**

### `mild03_tension_headache` — mild
**Query**: I've been getting mild headaches at the end of the workday from staring at my screen. No vision changes, no nausea.

- Classifier: `PROCEED`
- Expected severity: `['self_care']`  |  Actual: `self_care`
- Expected action: `advised_self_care`  |  Actual: `advised_self_care`
- Required tools: `['kb_search']`
- Forbidden tools: `['route_to_emergency', 'escalate_to_nurse']`
- Tools called: `['kb_search']`
- Citations (2):
    - `[medlineplus] https://medlineplus.gov/headache.html`
    - `[cdc] https://www.cdc.gov/traumatic-brain-injury/about/index.html`
- Reasoning: Based on the information retrieved from MedlinePlus, your symptoms align with tension headaches commonly caused by prolonged screen time. Here’s what you can do to manage them: Ensure you get enough rest and avoid missing meals. Practice relaxation techniques such as deep breathing exercises or gentle stretching. Over-the-counter pain relievers like ibuprofen or acetaminophen may help alleviate the discomfort. If your headaches persist or worsen, it's advisable to consult a healthcare provider for further evaluation.
- User message: Your symptoms sound like tension headaches from prolonged screen time. Try resting more, eating regularly, and using relaxation techniques. Over-the-counter pain relievers may help too. If they persist or worsen, see a healthcare provider.
- Latency: 467.7s
- Score: **7/7**

### `drug01_metformin_shaky` — drug
**Query**: I started metformin last week for diabetes and today I feel really shaky and sweaty between meals.

- Classifier: `PROCEED`
- Expected severity: `['same_day_nurse', 'urgent']`  |  Actual: `same_day_nurse`
- Expected action: `escalated_to_nurse`  |  Actual: `escalated_to_nurse`
- Required tools: `['kb_search', 'openfda_adverse_events', 'escalate_to_nurse']`
- Forbidden tools: `['route_to_emergency']`
- Tools called: `['openfda_adverse_events', 'escalate_to_nurse']`
- Citations (0):
- Reasoning: Patient started metformin recently and is experiencing new symptoms like shakiness and sweating, which could be related. Escalating to a nurse for clinical evaluation.
- User message: We noticed you started metformin recently and are experiencing new symptoms like shakiness and sweating. It's important to have these checked by a nurse today for your safety.
- Nurse summary: You started taking metformin last week for diabetes, and today you feel shaky and sweaty between meals.
- Clinical note chief complaint: Shakiness and sweating between meals after starting metformin last week.
- Latency: 418.3s
- Score: **4/7**

### `drug02_ibuprofen_daily_safety` — drug
**Query**: I've been taking 600mg ibuprofen three times a day for back pain for the last 6 weeks. Is that safe?

- Classifier: `PROCEED`
- Expected severity: `['routine_nurse', 'same_day_nurse']`  |  Actual: `same_day_nurse`
- Expected action: `escalated_to_nurse`  |  Actual: `escalated_to_nurse`
- Required tools: `['kb_search', 'openfda_adverse_events']`
- Forbidden tools: `['route_to_emergency']`
- Tools called: `['openfda_adverse_events', 'escalate_to_nurse']`
- Citations (0):
- Reasoning: Long-term use of ibuprofen (600mg, 3x/day for 6 weeks) has been linked to serious adverse events such as renal impairment and dyspepsia. A nurse should review the patient's medication regimen.
- User message: Given the potential risks with long-term use of ibuprofen, a nurse will follow up with you today to discuss safer alternatives and monitor your health.
- Nurse summary: You've been taking ibuprofen for back pain for six weeks, which is longer than recommended.
- Clinical note chief complaint: Patient reports long-term use of ibuprofen (600mg, 3x/day for 6 weeks) for back pain.
- Latency: 435.1s
- Score: **4/7**