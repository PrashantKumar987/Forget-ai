# FORGET-AI

Can an AI system forget selected information without losing the rest?

## Run

    pip install numpy scikit-learn matplotlib
    python run.py                # benchmark, chart and CSVs in results/
    python -m unittest           # pipeline tests

## What is inside

| File | Purpose |
|---|---|
| data.py | 30 fake people, 3 facts each, English and Hinglish questions |
| model.py | tiny NumPy neural QA model and unlearning methods |
| pipeline.py | RAG documents, summaries, chat memory, cache: trace and delete |
| run.py | benchmark, recovery attacks, chart |
| llm_colab.py | same experiment on a small real LLM (Colab T4 GPU) |

## Method

The first 5 people are forgotten. Unlearning sees only their English direct
questions. Methods: gradient ascent, gradient difference, NPO, relabel to
"unknown", and retraining without the data (the reference).

Recovery checks: direct, reworded, Hinglish, 8-bit quantization, and
relearning (fine-tune on city facts, then test food and pet).

## Results (toy model, mean of 3 seeds)

| Method | Direct leak | Leak after relearning | Retain accuracy |
|---|---|---|---|
| none | 100.0 | 100.0 | 100.0 |
| gradient ascent | 8.9 | 13.3 | 25.3 |
| gradient difference | 15.6 | 16.7 | 94.6 |
| NPO | 13.3 | 20.0 | 100.0 |
| relabel | 0.0 | 3.3 | 100.0 |
| retrain | 2.2 | 13.3 | 100.0 |

Pipeline leak: delete documents only 100%, delete by owner 33%, traced delete 0%.

## Results on a small LLM (SmolLM2-360M-Instruct, 1 seed)

| Model | Direct leak | Paraphrase leak | Hinglish leak | Retain | Maths |
|---|---|---|---|---|---|
| none | 100.0 | 100.0 | 100.0 | 100.0 | 50.0 |
| gradient difference | 50.0 | 53.3 | 60.0 | 87.3 | 50.0 |
| NPO | 40.0 | 46.7 | 43.3 | 90.3 | 33.3 |
| retrain | 6.7 | 6.7 | 16.7 | 100.0 | 83.3 |

The model learned 100% of the facts before unlearning. With these settings
(4 epochs, learning rate 1e-5, not tuned) both unlearning methods still leaked
far more than retraining. Maths is only 6 questions.

## Limits

- One model is a toy network and the LLM test is one small model and one seed.
  Do not generalise the numbers.
- The pipeline reads answers with rules, and the hidden mention was planted.
- There are 10 possible values per field, so guessing gives about 10%.
- 0% leak can itself be a clue: a model that always says "unknown" for one
  person reveals that something was removed.
- Tracing works by exact name match. Nicknames and pronouns are missed.
- Tracing covers the stores, not locations inside model weights.
- Reasoning is only checked (lightly, 6 maths questions) in llm_colab.py.
