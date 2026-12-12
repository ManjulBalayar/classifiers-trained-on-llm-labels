# LLM labels for text classifiers

The question is whether labels from a language model can stand in for human labels when training ordinary text classifiers.

The data is a 12-intent subset of BANKING77. Each row is a short message from a bank customer, and the label is what the customer wants (a failed transfer, a card that has not arrived, and so on). I turn the text into TF-IDF features and train logistic regression, a linear SVM, and a perceptron. Those three models are trained on the original human labels, and trained again on labels from Qwen2.5-3B-Instruct. Both versions are scored on the same human-labeled test set.

With a zero-shot prompt, the generated labels are weak. The model almost never uses a couple of the intent names, and the classifiers copy that mistake. Putting 3 human-labeled examples per intent in the prompt (36 total) fixes most of it. The classifiers trained on those labels end up close to the ones trained on full human labels.

## What is in here

- `scripts/` is the pipeline, numbered in the order it runs. It prepares the split, builds the features, trains the human-label models, asks the language model for labels, and trains on those labels.
- `data/raw` is the BANKING77 release. `data/subset` keeps the 12 intents. `data/splits` is the training, validation, and test split. `data/labels` has the generated labels.
- `outputs/` has the scores and the test predictions.
- `colab_results/` is the zero-shot and few-shot labeling run from Colab. The notebook itself is not in the repo.

The writeup and the slides are kept locally and are not committed.

## Running it

Packages are listed in `requirements.txt`. The local labeler uses MLX. The Colab run used the 16-bit Hugging Face weights on a T4, and the classifiers were trained again on the laptop so every score comes from the same setup.
