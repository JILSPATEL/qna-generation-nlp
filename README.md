# Understanding your question-and-answer generation project

Your project turns a passage of text into questions and answers that can be used for quizzes or study materials. It also attempts to create multiple-choice questions by adding incorrect answer options, called **distractors**.

The interactive user flow starts with a **paragraph**. The notebook automatically finds candidate answers, then generates either short question-and-answer pairs or multiple-choice questions. To choose the output type, run the corresponding notebook demo cell; there is currently no single selection menu.

Inside the question-generation step, the central idea is:

> Give a language model a passage or sentence and a selected answer, and ask it to generate a question whose answer should be that answer.

In the interactive demos, the answer is selected automatically using spaCy; the user does not need to enter it.

For example:

**Passage:** Python was created by Guido van Rossum and first released in 1991.  
**Answer:** Guido van Rossum  
**Generated question:** Who created Python?

I inspected the notebook and its saved outputs. One important detail shapes the explanation:

- The main part of the notebook fine-tunes **`google/t5-v1_1-small`** on SQuAD and evaluates it.
- The later interactive demos load a different, already fine-tuned model, **`valhalla/t5-small-qg-hl`**, and use spaCy to select answers automatically.

These are related experiments, but the interactive demos do not directly demonstrate the model trained earlier in the notebook. Keeping them distinct will help you explain the project accurately in an interview.

---

# 1. Project overview

## 1.1 What problem does it solve?

Creating good questions from educational text takes time. A teacher or learner must:

1. Read a passage.
2. Identify important facts.
3. Decide which facts can become answers.
4. Write understandable questions.
5. For MCQs, create believable incorrect options.
6. Check that the correct answer is actually correct.

Your project automates parts of this process. Its potential uses include:

- Generating revision questions from notes.
- Creating draft quizzes for teachers.
- Helping learners test their understanding.
- Converting articles into practice material.

The word **draft** is important: the saved examples show that the system can produce useful questions, but also incorrect or ambiguous ones. Human review remains necessary.

## 1.2 What is the input and output?

From a user's perspective, enter a paragraph and run the short Q&A demo or the MCQ demo. The notebook provides these as separate cells rather than a single question-type selection interface. Each interactive demo extracts possible answers automatically.

The notebook also contains a separate training and evaluation workflow that uses provided answers. Understanding both workflows helps explain how the system works.

### Mode A: Answer-aware question generation (training and direct inference)

**Input:**

- A passage.
- A selected answer from the passage.

**Output:**

- A generated question.
- Optionally, an MCQ containing the answer and distractors.

This is the mode used for training and evaluating your own T5 model.

### Mode B: Automatic answer selection and question generation (interactive demos)

**Input:**

- A passage.

**Output:**

- Several question-answer pairs or MCQs.

The interactive demos use spaCy to identify candidate answers, then pass each candidate to a separate pretrained question-generation model.

### How to run the interactive demos

1. Open `nlp-qna-project.ipynb` in Jupyter or Kaggle.
2. Install the dependencies using the notebook's installation cell. PyTorch and the spaCy English model are required; downloading the pretrained model and spaCy model initially requires internet access.
3. In **Section 16 ? User Input Demo**, run the short Q&A cell or the MCQ cell. These are cells 38 and 39 when counted from zero. Each loads its own model and prompts for a paragraph.
4. Enter your paragraph and review the generated questions and answers.

A GPU can speed up inference, but the demos select CPU if a GPU is unavailable. The earlier training section uses Kaggle-specific checkpoint paths and is separate from these demos.

## 1.3 What kind of NLP problem is this?

This project combines several NLP tasks:

| Task | What it does in your project |
|---|---|
| **Named entity recognition** | Finds possible answers such as people, places, organizations and dates. |
| **Question generation** | Writes a question based on a passage and a selected answer. |
| **Distractor selection** | Finds incorrect options for a multiple-choice question. |
| **Text generation evaluation** | Compares generated questions with reference questions. |

The main generation task is **answer-aware question generation**. It differs from ordinary question answering:

- **Question answering:** passage + question → answer.
- **Answer-aware question generation:** passage + answer → question.

That reversal is one of the most useful ways to explain the project.

---

# 2. The big picture: architecture

```mermaid
flowchart TD
    A[Passage] --> B[Select or provide an answer]
    B --> C[Passage + answer]
    C --> D[T5 question-generation model]
    D --> E[Generated question]
    B --> F[Candidate distractors from passage]
    F --> G[Rank or filter distractors]
    E --> H[Question + options + correct answer]
    G --> H
```

In the **main training pipeline**, the answer comes from the SQuAD dataset or is supplied manually.

In the **interactive demos**, spaCy selects candidate answers automatically. The demos then use the separate `valhalla/t5-small-qg-hl` model to generate questions.

A practical way to think about the architecture is:

1. **Answer selection:** What fact should the question ask about?
2. **Question generation:** How can that fact be turned into a question?
3. **Distractor selection:** What other options could appear in an MCQ?
4. **Validation:** Is the resulting question actually useful and correct?

Your notebook implements the first three to varying degrees. Validation is a major opportunity for improvement.

---

# 3. Key technologies and concepts

## 3.1 NLP: Natural language processing

NLP is the area of AI concerned with processing and generating human language.

Your project uses NLP for both **understanding** and **generation**:

- spaCy analyzes text to identify entities and sentence boundaries.
- T5 generates questions in natural language.

A useful distinction:

- **Understanding component:** identifies a possible answer such as “1991.”
- **Generation component:** produces a question such as “When was Python first released?”

## 3.2 Python and Jupyter Notebook

The project is implemented in a Jupyter notebook.

A notebook lets you organize work into cells for:

- Loading data.
- Training a model.
- Viewing outputs.
- Plotting results.
- Running demonstrations.

This format is convenient for experimentation and learning. A production application would usually separate training, inference, evaluation and user interface code into modules or services.

## 3.3 SQuAD: the training data

Your model is trained on **SQuAD v1.1**, the Stanford Question Answering Dataset.

A SQuAD example contains:

- A **context**: a paragraph.
- A **question** about that paragraph.
- An **answer** taken from the paragraph.

For question answering, the usual direction is:

```text
Context + question → answer
```

Your project rearranges the same information into:

```text
Context + answer → question
```

This is clever because an existing question-answering dataset can be reused for question generation without manually writing a new dataset.

The notebook converts SQuAD JSON data into CSV files with three main columns:

```text
context | question | answer
```

The saved notebook run reports:

- **87,596 training examples** after cleaning.
- **10,569 validation examples** after cleaning.

The conversion uses the first available answer for each question. SQuAD answers are generally spans from the context, which makes the dataset suitable for answer-aware generation.

### Trade-off

SQuAD is useful because it has many human-written questions, but it is based on Wikipedia-style passages. A model trained on it may perform differently on:

- Medical notes.
- Legal documents.
- Informal classroom notes.
- Highly technical material.
- Other languages.

Good results on one dataset do not automatically prove good performance in every domain.

## 3.4 T5: the question-generation model

**T5** stands for **Text-to-Text Transfer Transformer**.

Its main idea is that many language tasks can be expressed as:

```text
Input text → output text
```

Examples:

```text
Translate English to French → translated text
Summarize passage → summary
Generate question from passage and answer → question
```

Your training pipeline uses:

```text
google/t5-v1_1-small
```

The saved model output reports approximately **77 million parameters**. Some notebook descriptions call it “T5-small” and mention about 60 million parameters, but the actual loaded variant and printed parameter count are the more reliable details for this run.

### What is a parameter?

A parameter is a learned numerical value inside a neural network. During training, the model adjusts these values to improve its predictions.

You do not need to explain the mathematics in an interview. A practical explanation is:

> The parameters store patterns the model has learned about language and the task.

More parameters can increase a model’s capacity, but they also generally increase memory and computation requirements.

## 3.5 Transformer encoder and decoder

T5 is an **encoder-decoder Transformer**.

### Encoder

The encoder reads the input passage and answer, producing internal representations of their meaning and relationships.

For:

```text
Passage: Python was created by Guido van Rossum.
Answer: Guido van Rossum
```

the encoder processes the words and their relationships: Python, creation and the person responsible.

### Decoder

The decoder generates the question one token at a time:

```text
Who → created → Python → ?
```

At every step, it uses:

- Information from the encoder.
- The tokens it has already generated.

### Attention

Attention helps the model use relevant parts of the input when generating each token.

For example, when generating “Who,” the model can use the fact that the answer is a person. When generating “created Python,” it can use the relevant relationship from the passage.

Attention does not guarantee factual correctness. The saved outputs show that the model can still associate a question with the wrong fact or answer.

## 3.6 Tokenization

A model does not directly work with sentences as a person reads them. A **tokenizer** converts text into numerical token IDs.

Conceptually:

```text
"Who created Python?"
        ↓
Tokens / token IDs
        ↓
Model
```

A token might be a word, part of a word, punctuation or a special marker. Your project uses a T5 tokenizer compatible with the selected model.

The notebook limits:

- Input to **512 tokens**.
- Target questions to **64 tokens**.

These limits make memory use manageable, but long passages can be truncated. Since the main pipeline places the answer at the end of the formatted input, a long context can cause the answer itself to be cut off. That is a particularly important limitation for an answer-aware model.

## 3.7 Fine-tuning and transfer learning

T5 is first pretrained on large amounts of text. Your project then **fine-tunes** it on SQuAD examples for question generation.

Think of it as:

1. **Pretraining:** Learn broad language patterns.
2. **Fine-tuning:** Adapt those patterns to a specific task.

Without pretraining, training a useful language model from scratch would need much more data and computing power.

In your notebook, the model learns from many examples of:

```text
Input: passage + answer
Target: human-written question
```

During training, the model’s generated-token predictions are compared with the target question. The training process adjusts the model’s parameters to reduce prediction error, called **loss**.

## 3.8 PyTorch

**PyTorch** provides the deep learning machinery used for:

- Representing numerical data as tensors.
- Running the model on GPUs.
- Calculating loss.
- Computing gradients.
- Updating model parameters.
- Loading data in batches.

The saved run reports two Tesla T4 GPUs. The model is wrapped with PyTorch’s `DataParallel` when more than one GPU is available.

## 3.9 Hugging Face Transformers

The Transformers library supplies:

- The pretrained T5 model.
- Its tokenizer.
- Text-generation functionality.
- A learning-rate scheduler.
- Tools for saving and loading models.

It saves you from implementing a Transformer architecture from scratch.

## 3.10 spaCy and named entity recognition

**spaCy** is used to analyze text and identify entities.

For example:

```text
Guido van Rossum → person
1991              → date
Gujarat           → place
```

In the interactive demos, these entities become candidate answers.

This is a fast, practical starting point, but not every useful answer is a named entity. For example:

> Python is popular because it has readable syntax.

“Readable syntax” could be a useful answer, even though it may not be recognized as a named entity. Conversely, not every detected entity makes a good question.

## 3.11 NLTK, ROUGE and other utilities

The notebook also uses:

- **NLTK:** BLEU calculation and English stopwords.
- **`rouge-score`:** ROUGE evaluation.
- **pandas:** reading and cleaning the dataset.
- **NumPy:** numerical operations and aggregation.
- **Matplotlib:** training and evaluation charts.
- **tqdm:** progress bars.
- **scikit-learn:** imported, although its cosine similarity function is not used in the main distractor method shown.

That last point is worth remembering: an imported library is not necessarily an active part of the solution.

---

# 4. End-to-end workflow

Let’s follow the main trained-model pipeline from beginning to end.

## Step 1: Obtain and prepare the data

The notebook downloads the SQuAD training and development JSON files if needed and converts them to CSV.

Each row becomes approximately:

```text
Context: Python was created by Guido van Rossum in 1991.
Question: Who created Python?
Answer: Guido van Rossum
```

Rows missing a context, question or answer are removed.

### Why this matters

A supervised model needs examples of the behavior you want it to learn. Here, the human-written question is the target.

## Step 2: Format the model input

The main pipeline creates an answer-aware input similar to:

```text
generate question: Python was created by Guido van Rossum in 1991.
</s> answer: Guido van Rossum
```

The target is:

```text
Who created Python?
```

The prefix tells the model which task to perform. The answer tells it which part of the passage the question should focus on.

### Why provide the answer?

One passage can support many questions:

- Who created Python?
- When was Python released?
- What was created by Guido van Rossum?

Providing the answer helps select the intended fact.

## Step 3: Convert text into tokens

The tokenizer converts the formatted input and target question into token IDs.

The notebook also:

- Pads shorter sequences to a fixed length.
- Truncates sequences that exceed the limit.
- Uses an attention mask so padding can be treated appropriately.
- Ignores target padding when calculating training loss.

### Trade-off

Fixed-length padding is straightforward, but it can waste computation on short examples. Padding each batch only to the length it needs could be more efficient.

## Step 4: Train the model

The model sees batches of examples and learns to predict the target question.

The notebook uses:

| Setting | Value | Purpose |
|---|---:|---|
| Batch size | 16 | Number of examples in a training batch. |
| Gradient accumulation | 2 steps | Accumulates gradients before an update, giving an effective batch size of about 32 for a full update. |
| Maximum epochs | 10 | Maximum complete passes over training data. |
| Learning rate | 0.0003 | Controls the size of parameter updates. |
| Optimizer | AdamW | Updates parameters using gradients, with weight decay. |
| Warmup | 6% of planned steps | Gradually increases the learning rate at the start. |
| Gradient clipping | 1.0 | Limits unusually large gradients. |
| Early stopping patience | 3 epochs | Stops after three epochs without validation BLEU improvement. |

### Beginner-friendly analogy

Imagine teaching someone to write questions:

1. Show them a passage and answer.
2. Ask them to write a question.
3. Compare their attempt with an example question.
4. Give feedback.
5. Repeat many times.

Fine-tuning is the automated mathematical version of this process.

### What happened in the saved run?

The notebook records:

- Training stopped after **7 epochs**.
- Training loss decreased from about **3.30** to **1.53**.
- The best recorded validation BLEU-4 was approximately **0.1645**.

A falling training loss means the model became better at predicting training targets according to its training objective. It does **not** by itself establish that all generated questions are factually correct.

## Step 5: Generate a question

After training, the model receives a passage and answer and generates a question.

The main pipeline uses **beam search** with a beam size of 4.

### Greedy search vs. beam search

Suppose a model is generating the next word.

- **Greedy search:** Choose the most likely next token at each step.
- **Beam search:** Keep several promising partial sequences and compare how they develop.

Beam search can produce more coherent questions, but it takes more computation and does not guarantee correctness. A wider beam is not automatically better.

The notebook also blocks repeated sequences of three tokens to reduce repetitive output.

## Step 6: Generate distractors for MCQs

For the main MCQ pipeline, the notebook:

1. Runs spaCy on the passage.
2. Collects named entities as candidate distractors.
3. Removes candidates that exactly match the answer, ignoring case.
4. If there are no named entity candidates, uses noun phrases as a fallback.
5. Scores candidates using word overlap with the answer.
6. Selects candidates whose overlap score is closest to a chosen value.
7. Adds the correct answer and shuffles the options.

The similarity is based on the **Jaccard overlap** of non-stopword tokens:

```text
shared words ÷ total unique words
```

This is a simple lexical heuristic. It does not understand whether two options are semantically equivalent, the same type, or both correct.

For example, the saved output includes:

```text
Question: Who won the 2015 Super Bowl?

Options included:
- Broncos
- Denver
- Super Bowl 50
- Denver Broncos  ← marked correct
```

“Broncos” can refer to the same team as “Denver Broncos,” so it is a poor distractor. This demonstrates why MCQ generation needs stronger validation.

## Step 7: Evaluate generated questions

The notebook evaluates generated questions against human-written reference questions using BLEU and ROUGE.

### BLEU

BLEU measures overlap between generated text and reference text, including sequences of words.

- **BLEU-1:** single-word overlap.
- **BLEU-2:** considers sequences up to two words.
- **BLEU-4:** considers sequences up to four words.

### ROUGE

ROUGE also measures overlap with a reference.

- **ROUGE-1:** single-word overlap.
- **ROUGE-2:** two-word sequence overlap.
- **ROUGE-L:** looks at the longest shared sequence of words, allowing gaps.

For ROUGE, the notebook reports average F-measures across evaluated examples.

### Saved results

The notebook reports the following on the first **500 validation examples**:

| Metric | Saved score |
|---|---:|
| BLEU-1 | 0.4058 |
| BLEU-2 | 0.2942 |
| BLEU-4 | 0.1599 |
| ROUGE-1 | 0.4884 |
| ROUGE-2 | 0.2718 |
| ROUGE-L | 0.4565 |

These numbers describe overlap with reference questions under this notebook’s evaluation procedure. They are **not accuracy percentages**.

For example, a BLEU-4 score of 0.1599 does not mean “15.99% of questions are correct.”

### Important evaluation caveats

1. The 500 examples are taken from the start of the validation set, not explicitly sampled randomly.
2. The same validation split is used for development decisions, so it should not be treated as an untouched final test set.
3. The training loop saves the best checkpoint, but the later evaluation uses the model left in memory after training; the notebook does not reload the best checkpoint before that evaluation.
4. The checkpoint-selection BLEU is calculated on a smaller subset, up to **200 examples**.
5. The validation BLEU generation function does not pass the attention mask, while the later question-generation function does. This can make checkpoint selection and later evaluation less consistent.
6. A question can be worded differently from the reference and still be correct. Conversely, a question can share words with the reference and still ask the wrong thing.
7. The reported metrics assess question-text overlap; they do not directly evaluate distractor quality or whether the marked answer is correct.

These points do not make the experiment useless. They define what can and cannot be concluded from it.

---

# 5. The interactive demos: what happens differently?

The final notebook sections add a more automatic user experience.

## 5.1 Automatic Q&A demo

The user enters a paragraph.

The demo then:

1. Cleans the text with a few specific replacements.
2. Uses spaCy NER to find candidate answers.
3. Finds a sentence containing each answer.
4. Highlights the answer using `<hl>` markers.
5. Sends the highlighted sentence to `valhalla/t5-small-qg-hl`.
6. Prints the generated question and selected answer.

Example:

```text
Sentence: Python was created by <hl> Guido van Rossum <hl>.
```

The model generates a question about the highlighted span.

### Why highlight the answer?

Highlighting makes the intended answer location explicit. This is especially useful when a passage contains several entities.

### Limitation: sentence-only context

The demo chooses the sentence containing the answer. This reduces input length, but it can remove context needed to interpret pronouns.

For example:

```text
Python is a programming language. It was created by Guido van Rossum.
```

If the model only sees:

```text
It was created by Guido van Rossum.
```

it may generate:

```text
Who created the idea?
```

The saved demo contains a similar vague question. The model needs the previous sentence to understand what “it” refers to.

## 5.2 Automatic MCQ demo

The second interactive demo:

1. Extracts named entities and their entity types.
2. Generates a question for each answer.
3. Prefers other entities of the same type as distractors.
4. Falls back to other extracted entities if necessary.
5. Fills missing options with “None of the above.”
6. Shuffles and displays the options.

The same-type preference is a sensible improvement over selecting any random entity. A person’s name is often a more plausible distractor for another person’s name than a date is.

However, the fallback can still produce weak options, and repeated “None of the above” entries can appear when too few candidates exist. Also, two different entities from the passage might both answer the question.

---

# 6. Why use this approach?

The notebook does not establish every original design decision, so the following are sensible technical reasons for the choices, rather than claims about the author’s undocumented intentions.

## 6.1 Why T5?

T5 fits the task naturally because both the input and output are text.

**Advantages:**

- Pretrained language knowledge reduces the amount of task-specific data needed.
- The encoder-decoder design works well for transforming one text sequence into another.
- A small model is more practical to fine-tune than a very large model.
- Hugging Face provides accessible tooling.

**Trade-offs:**

- Smaller models have limited capacity.
- Generated questions can be vague or factually incorrect.
- A fixed input limit makes long passages difficult.
- Fine-tuning and inference still require compute.

## 6.2 Why SQuAD?

SQuAD already contains passages, questions and answer spans, which can be rearranged for question generation.

**Advantages:**

- Large collection of supervised examples.
- Human-written reference questions.
- Answers are grounded in passages.

**Trade-offs:**

- Wikipedia-style data may not represent the intended real-world domain.
- The original dataset was created for question answering, not necessarily high-quality MCQ generation.
- It does not provide distractors for your MCQs.

## 6.3 Why answer-aware generation?

It gives the model a target fact.

Without an answer, a model may generate a question about any part of the passage. With an answer, the intended focus is clearer.

**Trade-off:** The answer must first be provided or extracted. If answer extraction is poor, the downstream question may also be poor.

## 6.4 Why spaCy NER?

NER provides a quick way to find potentially useful answer spans without training another model.

**Advantages:**

- Fast and relatively lightweight.
- Identifies common entity types.
- Useful for a prototype.

**Trade-offs:**

- Misses many concepts that are not named entities.
- Can misclassify entities.
- Does not know which facts are educationally important.
- Entity type alone does not prove an answer is suitable.

## 6.5 Why heuristic distractors?

A heuristic is easy to understand and inexpensive to run. It creates an end-to-end MCQ prototype without requiring a separate distractor-generation model.

The trade-off is quality: word overlap and entity type do not reliably establish that an option is plausible, distinct and incorrect.

---

# 7. Alternatives and trade-offs

| Component | Current approach | Alternative | Main trade-off |
|---|---|---|---|
| Question model | Fine-tuned T5 variant | Larger T5 or another encoder-decoder model | May improve quality but needs more memory and training time. |
| Question model | Fine-tuned T5 | Prompt a general-purpose language model | Fast to prototype and flexible, but may add cost, latency and less predictable behavior. |
| Training | Full fine-tuning | Parameter-efficient fine-tuning, such as LoRA | Can reduce training memory and the number of updated parameters; needs tuning and comparison. |
| Answer selection | Named entities | Noun phrases, keyphrase extraction or trained answer selection | Can cover more concepts, but may add irrelevant or low-quality candidates. |
| Passage handling | Full context with truncation or one sentence | Sliding windows or retrieval of relevant surrounding sentences | Preserves useful context, but adds complexity and may split important information. |
| Distractors | Entities and word-overlap heuristics | Same-type candidates from a curated knowledge source | Potentially more plausible, but needs a reliable source and checks for correctness. |
| Distractors | Heuristics | Generative model plus verification | Can produce varied distractors, but can also invent incorrect facts or accidentally create another correct answer. |
| Evaluation | BLEU and ROUGE | Semantic similarity, QA-based checks and human review | Captures more aspects of quality, but costs more and still requires careful design. |
| Delivery | Notebook | Web app or API | Easier for end users, but requires deployment, monitoring and maintenance. |

The strongest engineering approach is usually a combination. For example:

1. Generate several question candidates.
2. Check whether each question can be answered from the passage.
3. Reject candidates that do not recover the intended answer.
4. Generate or retrieve distractors.
5. Check whether any distractor is also correct.
6. Present the final result for human review.

A verification model can itself make mistakes, so this improves confidence rather than providing a guarantee.

---

# 8. Improvements, prioritized

## Priority 1: Fix evaluation and make results trustworthy

Before claiming better performance, make the experiment easier to trust.

### A. Reload the best checkpoint before final evaluation

The training loop saves the best model, but the later evaluation uses the in-memory model after the final epoch. Reloading the saved checkpoint would align the final evaluation with the selected model.

### B. Make generation settings consistent

Pass attention masks consistently and use clearly documented generation settings for checkpoint selection and final evaluation.

### C. Use a separate final test set

Use:

- Training set to update parameters.
- Validation set to select settings and checkpoints.
- A held-out test set for the final estimate.

If no official untouched test labels are available, create and document an appropriate split without leaking closely related passages across splits.

### D. Evaluate more than text overlap

Add a review set scored for:

- **Answerability:** Can the question be answered from the passage?
- **Answer consistency:** Is the supplied answer actually correct?
- **Clarity:** Is the question understandable on its own?
- **Grammar:** Is the wording natural?
- **Relevance:** Does it test an important fact?
- **Distractor quality:** Are wrong options plausible and genuinely wrong?

A small, carefully reviewed sample can reveal failures that BLEU and ROUGE miss.

## Priority 2: Prevent answer and context problems

- Ensure the answer remains in the model input after truncation.
- Select a relevant passage window around the answer.
- Include surrounding sentences when pronouns require context.
- Check that generated questions do not reveal the answer unnecessarily.
- Detect duplicates or near-duplicate questions.

A useful advanced improvement is **coreference resolution**: identifying what words such as “it,” “he,” or “the company” refer to. A simpler first step is to include the preceding sentence.

## Priority 3: Improve distractors

A better distractor should be:

1. Incorrect for the question.
2. Plausible to a learner.
3. Similar in type and grammatical form to the answer.
4. Different in meaning from the answer.
5. Free of duplicate or overlapping options.

For a date answer, other plausible dates are usually better than names of people. But type matching is only a starting point; a date can still be another valid answer.

Possible improvements:

- Use entity type and answer format.
- Remove duplicates and aliases.
- Check for semantic equivalence.
- Use a question-answering model to test whether each option could be correct.
- Avoid automatically filling multiple slots with the same placeholder.
- Allow fewer than four options or flag the MCQ for review when good distractors are unavailable.

## Priority 4: Improve answer selection

Go beyond NER by considering:

- Noun phrases.
- Key concepts.
- Important definitions.
- Events and relationships.
- Domain-specific terminology.

Then rank candidates by usefulness. A good educational answer is not merely an entity in the text; it represents something worth testing.

## Priority 5: Turn the notebook into a usable application

A practical application could include:

- A text box for the passage.
- Controls for question count and question type.
- A preview and edit screen.
- A warning or review flag for uncertain items.
- Export to CSV or quiz formats.
- Separate training and inference workflows.

For reproducibility, also pin dependency versions, document setup, record model and dataset versions, and save the configuration used for each experiment.

---

# 9. Advanced concepts you should understand

## 9.1 Training loss versus real-world quality

The model is trained to predict the reference question token by token. This is a useful learning signal, but there may be many valid questions for the same passage and answer.

For example:

```text
Who created Python?
Who developed Python?
Who was the creator of Python?
```

All may be acceptable, even if only one appears in the dataset.

This mismatch between the training/evaluation signal and the real goal is a central challenge in language generation.

## 9.2 Exposure bias

During training, the decoder typically learns using the correct previous target tokens. During generation, it uses its own previously generated tokens.

If it makes an early mistake, later tokens depend on that mistake. This is one reason generation can drift away from the intended question.

## 9.3 Hallucination and answer mismatch

A model can produce a grammatically fluent question that is unsupported by the passage or inconsistent with the supplied answer.

The notebook’s saved examples illustrate this: a question asking which team won was paired with “Carolina Panthers,” although that answer does not match the question as intended in the sample.

Fluency and correctness must therefore be evaluated separately.

## 9.4 Data leakage

If highly similar passages or examples appear across training and evaluation splits, evaluation can look more optimistic than performance on genuinely new material.

When creating a custom split, splitting by passage or document can be more informative than randomly splitting individual question rows, because several questions can share the same passage.

## 9.5 Distribution shift

A model trained on Wikipedia-style SQuAD passages may encounter very different input in production. Differences in vocabulary, writing style, question type or subject matter can lower quality.

A reliable next experiment would evaluate on real passages from the intended use case and categorize the errors.

## 9.6 Reproducibility

The notebook sets random seeds, which helps, but seeds alone do not guarantee identical results across hardware, library versions and GPU operations.

A stronger experiment record includes:

- Data version and split.
- Model and tokenizer version.
- Dependency versions.
- Hyperparameters.
- Hardware.
- Random seed.
- Checkpoint-selection rule.
- Evaluation code and decoding settings.

---

# 10. How to pitch the project in an interview

## 10.1 Thirty-second version

> “I worked on an NLP project that generates quiz questions from text. I fine-tuned a T5 encoder-decoder model on SQuAD by giving it a passage and an answer and training it to generate the corresponding question. I also explored multiple-choice generation using spaCy to find candidate answers and distractors. The main lesson was that a fluent question is not necessarily correct, so evaluation needs factual and answer-consistency checks in addition to BLEU and ROUGE.”

Adjust “I” to accurately reflect your own contribution.

## 10.2 Two-minute version

> “The project addresses the time required to turn reading material into practice questions. I framed question generation as an answer-aware text-to-text task: given a passage and an answer span, generate the question that the answer should satisfy.
>
> For training, I reused SQuAD v1.1, which contains passages, human-written questions and answer spans. I reformatted those examples as passage-plus-answer inputs and questions as targets, then fine-tuned `google/t5-v1_1-small` using PyTorch and Hugging Face Transformers. The notebook uses gradient accumulation, learning-rate warmup, gradient clipping and early stopping.
>
> For MCQs, I used spaCy entities and simple heuristics to select distractors. I also built interactive demos that extract candidate answers automatically and use a separate pretrained highlighted-answer question-generation model.
>
> I evaluated question overlap with BLEU and ROUGE, but the outputs also exposed limitations: a generated question can be fluent while the marked answer is wrong, and distractors can be aliases or even valid answers. My next steps would be to reload the best checkpoint consistently, evaluate on a held-out test set, add human and answer-consistency evaluation, and improve distractor validation.”

## 10.3 What not to overclaim

Be precise about the following:

- The notebook **fine-tunes** a pretrained model; it does not train T5 from scratch.
- The main trained model requires a **provided answer** at inference.
- The interactive demos use a **different pretrained question-generation model**.
- BLEU and ROUGE measure text overlap, not factual accuracy.
- The project **attempts** to generate distractors; it does not guarantee one unambiguously correct option.
- The saved metrics are from a particular subset and procedure, not proof of general performance.

Being open about limitations is often more impressive than presenting a prototype as a finished product.

---

# 11. Interview questions and sample answers

## Q1. What is the main objective of your project?

**Answer:**

> The objective is to generate questions from a passage to support quiz creation and revision. The main model generates a question from a passage and a selected answer. The project also explores automatically selecting answers and creating MCQ options.

## Q2. Why did you choose T5?

**Answer:**

> T5 treats tasks as text-to-text transformations, which fits question generation naturally. Its pretrained language knowledge lets me fine-tune on a smaller task-specific dataset instead of training a language model from scratch. I used a small variant to keep the computational requirements manageable.

## Q3. What is the difference between pretraining and fine-tuning?

**Answer:**

> Pretraining teaches a model broad language patterns from a large amount of data. Fine-tuning adapts that pretrained model to a specific task. In this project, the specific task is generating a question from a passage and answer.

## Q4. How did you use SQuAD for question generation?

**Answer:**

> SQuAD provides a passage, question and answer. I reversed the usual question-answering direction: the passage and answer became the input, and the human-written question became the target.

## Q5. Why include the answer in the input?

**Answer:**

> A passage can support many different questions. Supplying an answer helps the model focus on the intended fact and makes the generation task more controlled.

## Q6. Does your model generate the answer?

**Answer:**

> In the main fine-tuned pipeline, the answer is supplied from the dataset or manually; the model generates the question. In the interactive demo, spaCy first extracts candidate answers from the passage, and a separate question-generation model generates questions for them.

## Q7. What does the Transformer encoder-decoder do?

**Answer:**

> The encoder processes the passage and answer into internal representations. The decoder uses those representations to generate the question one token at a time. Attention helps the model use relevant information from the input and previously generated text.

## Q8. What is tokenization?

**Answer:**

> Tokenization converts text into numerical units the model can process. The tokenizer also handles special tokens, padding and truncation. In this project, long inputs can be truncated at 512 tokens, so preserving the answer and relevant context is important.

## Q9. What is gradient accumulation, and why use it?

**Answer:**

> Gradient accumulation combines gradients from multiple smaller batches before updating the model. It approximates using a larger batch while reducing the memory needed for each forward and backward pass. The notebook uses batches of 16 and accumulates for two steps.

## Q10. What is early stopping?

**Answer:**

> Early stopping ends training when a validation metric stops improving for a chosen number of evaluations. It can reduce unnecessary training and help limit overfitting. This notebook stops after three epochs without improvement in its validation BLEU measure.

## Q11. What is beam search?

**Answer:**

> Beam search keeps several promising partial outputs at each generation step instead of only choosing the single most likely next token. It can improve generation quality, but it costs more computation and does not guarantee a correct question.

## Q12. How are distractors generated?

**Answer:**

> In the main pipeline, spaCy extracts entities from the passage, and a simple word-overlap heuristic ranks them as distractor candidates. The later interactive MCQ demo prefers entities of the same type. Both approaches are prototypes and need stronger checks to ensure distractors are plausible and incorrect.

## Q13. Why are BLEU and ROUGE insufficient?

**Answer:**

> They measure word or sequence overlap with a reference question. A correct paraphrase may receive a low score, while a similar-looking but factually wrong question may receive a reasonable score. I would add human review and answer-consistency checks.

## Q14. What is the biggest limitation of the current project?

**Answer:**

> The biggest product limitation is reliability. The system can produce fluent questions that do not match the selected answer, and distractors can be ambiguous or correct alternatives. The saved examples demonstrate both types of issue.

## Q15. How would you improve the project?

**Answer:**

> First, I would make evaluation reliable by reloading the best checkpoint, standardizing generation settings and using a held-out test set. Then I would add answer-consistency checks, improve context selection, and validate distractors for type, duplication and correctness. Finally, I would evaluate on passages from the intended domain.

## Q16. How would you deploy it?

**Answer:**

> I would separate inference from training, package the model behind an API, and add a simple interface for entering text and reviewing generated questions. I would also monitor latency and user corrections, version the model, and evaluate its performance on real user content before relying on it.

---

# 12. A practical learning path

Study the project in this order:

1. **Understand the task:** Be able to explain passage + answer → question with your own example.
2. **Understand the data:** Identify context, question and answer in one SQuAD row.
3. **Understand T5:** Explain encoder, decoder, tokenization and fine-tuning in plain language.
4. **Trace the pipeline:** Follow a single example from CSV to model input, generated question and MCQ.
5. **Understand training choices:** Explain batches, learning rate, loss, gradient accumulation and early stopping.
6. **Understand evaluation:** Explain what BLEU and ROUGE measure and what they miss.
7. **Inspect failures:** Use the saved Super Bowl and Python examples to explain answer mismatch, vague questions and weak distractors.
8. **Defend the design:** Compare T5, NER and heuristic distractors with alternatives.
9. **Practice the pitch:** Give the 30-second version, then expand into the two-minute version.
10. **Be ready to discuss your contribution:** Separate what you personally implemented, adapted, tested or learned from what the libraries and pretrained models provided.

The project’s strongest story is that it combines transfer learning with a practical NLP pipeline—and that examining the failures leads naturally to better evaluation and better system design.
