# Intent classification on CLINC150

How much does a contextual sentence embedding improve intent classification over averaged word vectors? With the same logistic regression classifier, MiniLM reached **85.71% test accuracy**, compared with **80.96%** for Word2Vec. The best model identified **95.47%** of supported requests correctly, but recognized only **41.80%** of out-of-scope requests.

## Data and experiment

Each observation is a short conversational request. The target is one of 150 supported intents or a single out-of-scope (`oos`) label.

| Split | Supported requests | Out of scope | Total |
|---|---:|---:|---:|
| Training | 15,000 | 100 | 15,100 |
| Test | 4,500 | 1,000 | 5,500 |

The modeling notebook (`2-Modeling.ipynb`) makes two comparisons:

1. **Change the embedding.** Average the available pretrained Google News Word2Vec vectors for each request, or encode the full request with `sentence-transformers/all-MiniLM-L6-v2`. Fit logistic regression to each representation. Both searches selected `C=10`.
2. **Change the classifier.** Keep the MiniLM vectors fixed and compare six classifiers. Use five-fold cross-validation on the training split to select hyperparameters by mean accuracy, then evaluate the selected configurations on the supplied test split. For QDA, fit PCA inside each training fold.

## Results

With logistic regression, switching to MiniLM raised test accuracy by **4.75 percentage points** and macro-F1 from **0.860 to 0.900**. Macro-F1 gives each intent equal weight. OOS recall answers a different question: of the truly unsupported requests, how many did the model flag?

| Classifier using MiniLM | Mean CV accuracy | Test accuracy | In-domain accuracy | OOS recall |
|---|---:|---:|---:|---:|
| Logistic regression | 95.99% | 85.71% | 95.47% | 41.80% |
| Linear SVM | 94.48% | 81.80% | 93.56% | 28.90% |
| PCA + QDA | 91.21% | 75.89% | 91.47% | 5.80% |
| Random forest | 91.05% | 74.89% | 91.02% | 2.30% |
| XGBoost | 90.01% | 80.89% | 90.42% | 38.00% |
| KNN | 89.96% | 74.65% | 90.80% | 2.00% |

### What the errors show

Both logistic regression models interpreted “what’s the word for trees in norway” as a definition request. The intended action was translation. MiniLM correctly labeled “what does amicable mean” as a definition, while Word2Vec labeled it out of scope. These examples illustrate specific confusions; their frequency is reported by the aggregate metrics.

Out-of-scope queries made up 0.66% of training requests and 18.18% of test requests. MiniLM with logistic regression missed 582 of the 1,000 unsupported test requests. That shift in class proportions increases the impact of those errors on test accuracy. A missed unsupported request could send a user into an unrelated workflow.

## Next experiments

- **Complete the embedding comparison.** Run Word2Vec through the same six classifiers, keeping fold assignments, scoring, and tuning grids matched within each classifier.
- **Test additional features.** Start with TF-IDF word unigrams and bigrams, then test simple features such as utterance length and negation. Compare one feature group at a time against the embedding-only baseline. Fit the TF-IDF vocabulary on each training fold.
- **Evaluate a fallback.** Tune an OOS confidence threshold on validation data. Measure both unsupported requests caught and supported requests incorrectly rejected. Use fresh held-out data to confirm improvements after inspecting the current test set.

## Running the modeling notebook

The current notebook uses NVIDIA RAPIDS cuML, CUDA-enabled XGBoost, and scikit-learn. Start Jupyter in a compatible CUDA environment with the project’s Python dependencies installed. The embedding step also needs the pretrained Word2Vec and MiniLM models available locally or on first download.

Run the notebook from its project notebook directory: its setup imports `Processing` and `Embedding` from `custom_scripts` in the parent directory and reads data from `../Data`. The notebook depends on those project files. The reported results come from its saved outputs.
