# Project 80: Spam Detection with Naive Bayes

This repository implements an **SMS and Email Spam Filtering Pipeline** using **Term Frequency-Inverse Document Frequency (TF-IDF)** feature engineering paired with a **Multinomial Naive Bayes (MultinomialNB)** classifier. The system pre-processes raw message inputs, compares Multinomial vs. Bernoulli Naive Bayes formulations, extracts feature log-likelihood profiles to identify key indicator words, and filters unseen incoming messages with confidence scoring.

---

## Technical and Mathematical Overview

1. **Naive Bayes Classification Model**:
   Given a document $d$ represented as a feature vector $\mathbf{x} = (x_1, x_2, \dots, x_M)$ of TF-IDF values, Naive Bayes calculates the posterior probability for class $c \in \{0, 1\}$ (where 0 = Ham, 1 = Spam):
   $$P(c \mid \mathbf{x}) \propto P(c) \prod_{j=1}^M P(x_j \mid c)$$
   Under log-space computations, the decision function is represented as:
   $$\hat{c} = \arg\max_{c} \left( \log P(c) + \sum_{j=1}^M x_j \log P(w_j \mid c) \right)$$
   where $P(c)$ is the prior probability of class $c$.

2. **Laplace (Additive) Smoothing**:
   To prevent zero-probability errors for terms unseen in specific categories during training, Laplace smoothing ($\alpha = 1.0$) is applied to the word probabilities:
   $$P(w_j \mid c) = \frac{N_{c,j} + \alpha}{N_c + \alpha \cdot M}$$
   where:
   - $N_{c,j}$ is the sum of TF-IDF values of word $w_j$ in documents of class $c$.
   - $N_c$ is the total sum of TF-IDF values of all words in class $c$.
   - $M$ is the vocabulary size.

3. **Multinomial vs. Bernoulli Naive Bayes**:
   *   **Multinomial Naive Bayes**: Models feature vectors using fractional occurrence values (such as TF-IDF scores), capturing word intensities.
   *   **Bernoulli Naive Bayes**: Binarizes word occurrences ($x_j \in \{0, 1\}$), ignoring word frequencies and focusing solely on presence vs. absence.

---

## Getting Started

### Prerequisites

Install scikit-learn, numpy, and matplotlib:
```bash
pip install scikit-learn numpy matplotlib
```

### Running the Spam Filter

To run the pipeline, train the models, check out-of-domain query classifications, and save the metrics dashboard, execute:
```bash
python main.py
```

---

## Results & Visual Dashboard

Upon execution, the script generates a performance dashboard saved as `spam_detection_results.png`.

![Spam Detection Dashboard](spam_detection_results.png)

The dashboard presents four panels:
1. **Naive Bayes Model Comparison**: Bar chart comparing accuracies of Multinomial vs. Bernoulli Naive Bayes on the evaluation test set.
2. **Multinomial NB Confusion Matrix**: Heatmap showing true vs. predicted counts for Spam and Ham.
3. **Top 5 Feature Likelihoods**: Side-by-side horizontal bar charts displaying words with the highest probability $P(w_j \mid c)$ for the *Ham* and *Spam* classes.
4. **Filter Inference & Generalization Report**: Output card listing predictions and class probability confidences for unseen test messages.
