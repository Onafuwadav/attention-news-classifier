<div align="center">

  <h1>News Category Classifier</h1>

  <p>
    Multi-head self attention in PyTorch to classify news headlines
  </p>
  <p>
     <a href="LICENSE">
       <img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT" />
     </a>
  <\p>
</div>

     
## About the Project

Started as University of Nottingham coursework, then rebuilt and extended.

Each article's headline and short description are cleaned, tokenised and capped at 40 tokens, embedded
with GloVe vectors, passed through a hand-written multi-head self-attention layer, and classified by a small feed forward head.

### Pipeline
- **Preprocessing of dataset**:
   * Join headline and description
   * Lowercase, tokenise, remove stopwords and lemmatise 
   * Cap each text at 40 tokens and add `<EOS>` and `<PAD>` tokens
   * Words seen fewer than 3 times become `<UNK>`
- **Embeddings**:
   * The embedding layer is initialised from GloVe vectors and is fine-tuned during training.
- **Model**: 
```mermaid
flowchart LR
  W --> X
  X --> Y
  subgraph W[Words to vectors]
    direction TD
    B["GloVe Embeddings"]
  end
  subgraph X[Context]
    direction TD
    C[Multi-head self attention]
  end
  subgraph Y[Classifier]
    direction TD
    D[Flatten word vectors]
    D --> E["Dropout (30%)"]
    E --> F[Compress to hidden layer]
    F --> G[Apply Sigmoid function]
    G --> H["Dropout (30%)"]
    H --> I[Score each category]
  end
  Y --> J[Highest score is prediction]
  ```
- **Training**:
   * 80/20 train/validation split
   * Adam optimiser, lr = 0.001, batch size = 256, epochs = 5
   * Cross-entropy loss weighted to help rare categories
   * Epoch with the best macro-F1 is kept



To check the attention layer is right, [`src/compare_attention.py`](src/compare_attention.py) copies its
weights into PyTorch's own `nn.MultiheadAttention` and compares the outputs. They agree to within about
1e-7, with and without the padding mask.


### Tech Stack

[![Python][python-badge]][python-url] [![PyTorch][pytorch-badge]][pytorch-url] [![scikit-learn][sklearn-badge]][sklearn-url] [![pandas][pandas-badge]][pandas-url] [![NLTK][nltk-badge]][nltk-url]

## Getting Started

### Installation
```bash
git clone https://github.com/Onafuwadav/attention-news-classifier.git
cd attention-news-classifier
pip install -r requirements.txt
```

### Run
```bash
cd src
python train.py --data sample    # Train on sample data, no download needed
python download_data.py          # Downloads full dataset and GloVe vectors
python train.py                  # Train on full dataset + GloVe
python train.py --no-glove       # Train on full dataset - GloVe
python compare_attention.py      # Compares attention layer against PyTorch's
```

## Results

Full dataset, 80/20 split, 5 epochs:

| Setting | Val accuracy | Val macro-F1 |
|---|---|---|
| Always predict most common class | 17.1% | — |
| 42 categories: embeddings from scratch | 42.2% | 0.37 |
| 42 categories: + GloVe | 52.9% | 0.47 |
| 32 categories: embeddings from scratch | 50.3% | 0.44 |
| **32 categories: + GloVe** | **61.4%** | **0.54** |

<details>
  <summary>Why 32 categories, not 42</summary>

HuffPost renamed several sections over the years, so the raw data has the same category under old and new
names (for example WORLDPOST, THE WORLDPOST and WORLD NEWS). Merging the 10 old names into their current
ones takes 42 categories down to 32, raising accuracy from 52.9% to 61.4%.

</details>

### Training curves

Over a 10-epoch run, validation loss is lowest at epoch 3 and rises after that while training loss keeps
falling, so the model starts to overfit.

![Training curves](outputs/training_curves_full.png)

## Contact

David Onafuwa: [LinkedIn](https://www.linkedin.com/in/david-onafuwa) · [Donafuwa@outlook.com](mailto:Donafuwa@outlook.com)

## Acknowledgements

- [News Category Dataset v3](https://www.kaggle.com/datasets/rmisra/news-category-dataset) (Misra, 2022; CC BY 4.0). `data/NewsHeadlines.csv` is a sample of it.
- [GloVe](https://nlp.stanford.edu/projects/glove/) 6B 100-d vectors (Pennington, Socher and Manning, 2014).

<!-- Tech stack badges -->
[python-badge]: https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white
[python-url]: https://www.python.org/
[pytorch-badge]: https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white
[pytorch-url]: https://pytorch.org/
[sklearn-badge]: https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white
[sklearn-url]: https://scikit-learn.org/
[pandas-badge]: https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white
[pandas-url]: https://pandas.pydata.org/
[nltk-badge]: https://img.shields.io/badge/NLTK-154F5B?style=for-the-badge
[nltk-url]: https://www.nltk.org/
