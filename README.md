# Administrative Assistant for International Students in France

Business Data Science (AIDAMS) group project, ESSEC & CentraleSupélec · Norelle CHY–GLASSCOCK, Isabelle LIEW YU CHEN, Thien-Anh NGUYEN, Lio SUCHET–WANG

An assistant that answers international students' administrative questions (visa, residence permit, housing aid, bank account, health insurance, work, daily life) **only from official French pages, with sources**. It refuses when the answer is not in those pages, and redirects personal cases to the prefecture or the school's international office.

```
question ──► fine-tuned classifier ──► personal_case? ──► redirect to prefecture / international office
                                 └──► other category ──► retrieve chunks ──► best score < threshold? ──► refuse
                                                                         └──► Qwen2.5 answers from the chunks + sources
```

- **RAG:** 35 official pages → chunks of 180 words → `intfloat/multilingual-e5-base` embeddings → FAISS → `Qwen/Qwen2.5-3B-Instruct` answers only from the retrieved chunks and cites the pages the answer relies on, with their URL and last-update date. A similarity threshold, chosen on separate practice questions, refuses off-topic questions without calling the LLM.
- **Fine-tuning:** `distilbert-base-multilingual-cased` fine-tuned on 406 labelled questions (English and French) to route each question into 7 categories, including `personal_case`. Compared with the base model and with the LLM given a plain prompt, on a held-out test set never used for training, and with 5-fold cross-validation on the training questions.

## Run it
Open the notebook in Colab: https://colab.research.google.com/github/Isabelle333/BusinessData_Admin_Assistant/blob/main/Admin_Assistant_for_International_Students.ipynb

`Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all` (about 30 minutes, of which about 10 for the cross-validation; `RUN_CV = False` skips it). The data is downloaded from this repository; seeds are fixed and generation is greedy, so the results are reproducible.

## Files
| File | Content |
|---|---|
| `Admin_Assistant_for_International_Students.ipynb` | The full pipeline and evaluation, with the outputs of our final run. |
| `docs.json` | The 35 official pages (text, URL, topic, last-update date). |
| `rag_test_set.csv` | 20 RAG test questions with expected answers (15 answerable, 5 with no answer in the pages). |
| `classifier_questions.csv` | 406 labelled questions for the classifier (English and French). |
| `rag_test_results_checked.csv` | The assistant's answers to the 20 test questions, each checked by hand (`correct` / `partly` / `wrong`). The notebook (7c) checks that a new run gives the same answers before reusing these labels. |
| `app.py` | The Gradio app run by the Hugging Face Space (same pipeline as notebook section 6). |
| `requirements.txt` | The Python packages the Space installs. |

## Results (final run)
| Part | Measure | Result |
|---|---|---|
| RAG | right page retrieved (answerable) | 13/15 |
| RAG | answered, not refused (answerable) | 15/15 |
| RAG | key fact present, keyword check on the answer text (answerable) | 10/15 |
| RAG | judged by hand (answerable) | 7 correct, 4 partly, 4 wrong |
| RAG | pages cited per answer (before → now) | 3.0 → 1.2; expected page cited in 12/15 |
| RAG | no invented answer (unanswerable) | 5/5 (4 refused, 1 redirected to a human) |
| Classifier | held-out accuracy: base model / LLM plain prompt / fine-tuned | 13.6% / 82.7% / 82.7% |
| Classifier | hand-written messy questions: fine-tuned / LLM | 86% / 86% |
| Classifier | 5-fold cross-validation accuracy (324 training questions): fine-tuned / LLM | 81.8% ± 4.9% / 78.4% ± 5.7% |
| Classifier | 5-fold cross-validation, personal cases caught: fine-tuned / LLM | 41/46 / 28/46 |
| Classifier | 5-fold cross-validation, general questions sent to a human: fine-tuned / LLM | 11/278 / 9/278 |

The notebook explains every failure (sections 5d, 5e, 7b).

## Data
All 35 source pages are public official pages (service-public.fr, etudiant.gouv.fr, Campus France, France-Visas, Ameli, CAF, Banque de France, economie.gouv.fr, Île-de-France Mobilités). Each site's `robots.txt` was respected; the 4 pages whose sites block automated downloads were copied by hand from the browser. No personal data.

## Demo
Hugging Face Space (Gradio on ZeroGPU): https://huggingface.co/spaces/Lio0704/admin-assistant-intl-students

The Space runs the same pipeline as the notebook (`app.py`, `requirements.txt` in this repository), with the classifier loaded from https://huggingface.co/Lio0704/admin-assistant-classifier. `app.py` copies the `THRESHOLD` chosen in notebook section 3. The notebook runs the LLM in float16 on a T4 and the Space in bfloat16, so a few Space answers can differ slightly from the evaluated ones.
