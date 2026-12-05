# Administrative Assistant for International Students in France

Business Data Science (AIDAMS) group project · Norelle CHY–GLASSCOCK, Isabelle LIEW YU CHEN, Thien-Anh NGUYEN, Lio SUCHET–WANG

An assistant that answers international students' administrative questions (visa, residence permit, housing aid, bank account, health insurance, work) **only from official French pages, with sources**. It refuses when the answer is not in those pages, and redirects personal cases to the prefecture or the school's international office.

- **RAG:** 30 official pages → chunks → `multilingual-e5-base` embeddings → FAISS → Qwen2.5 answers from the retrieved chunks.
- **Fine-tuning:** `distilbert-base-multilingual-cased` fine-tuned on 340 labelled questions to route each question into 7 categories, including `personal_case`.

## Files
| File | Content |
|---|---|
| `Admin_Assistant.ipynb` | The full pipeline and evaluation. Open in Colab, select a T4 GPU, Run all. |
| `docs.json` | The 30 official pages (text, URL, topic, last-update date). |
| `rag_test_set.csv` | 20 RAG test questions (15 answerable, 5 with no answer in the pages). |
| `classifier_questions.csv` | 340 labelled questions for the classifier (English and French). |
| `rag_test_results_checked.csv` | RAG test answers checked by hand. |

## Demo
Hugging Face Space: *(link to add)*

All source pages are public official pages. No personal data.
