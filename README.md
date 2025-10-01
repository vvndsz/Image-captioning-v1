# Image Captioning with Flickr8k Dataset

This repository implements an image captioning system using the Flickr8k dataset. The model extracts image features with a pre-trained VGG16 network and generates captions using an LSTM-based sequence model.

---

## Table of Contents

* [Dataset](#dataset)
* [Dependencies](#dependencies)
* [Data Preparation](#data-preparation)
* [Feature Extraction](#feature-extraction)
* [Caption Preprocessing](#caption-preprocessing)
* [Data Generator](#data-generator)
* [Model Architecture](#model-architecture)
* [Training](#training)
* [Caption Generation](#caption-generation)
* [Evaluation](#evaluation)
* [Saving and Compressing Files](#saving-and-compressing-files)

---

## Dataset

* **Images:** `/kaggle/input/flickr8k/Images`
* **Captions:** `/kaggle/input/flickr8k/captions.txt`
* Dataset contains 8,092 images, each associated with 5 captions.

---

## Dependencies

* Python 3.x
* TensorFlow 2.18.0
* Keras
* NumPy, Pandas
* Matplotlib
* tqdm
* NLTK

Install missing packages using 
`pip install tensorflow keras pandas numpy matplotlib tqdm nltk`.

---

## Data Preparation

1. Load captions from `captions.txt`.
2. Map each image to its list of captions.
3. Preprocess captions:

   * Convert to lowercase
   * Remove special characters and digits
   * Remove single-character words
   * Add `startseq` and `endseq` tokens

---

## Feature Extraction

* Pre-trained **VGG16** model is used for extracting 4096-dimensional image features.
* The last dense layer is removed, and outputs are stored in a dictionary: `features[image_id] = feature`.

---

## Caption Preprocessing

* Tokenization using Keras `Tokenizer`.
* Vocabulary size: 8,485 unique words.
* Maximum caption length: 35 words.

---

## Data Generator

* Custom generator splits captions into input-output sequences:

  * Input 1: Image features
  * Input 2: Partial caption sequence
  * Output: Next word (one-hot encoded)
* Generates data in batches to avoid memory overload.

---

## Model Architecture

* **Encoder (Image features):** Dense layer with 256 units, Dropout 0.4
* **Decoder (Caption sequence):** Embedding → LSTM (256 units) → Dropout 0.4
* **Merge:** Add image and sequence features → Dense 256 → Output Dense `vocab_size` with softmax
* Loss: `categorical_crossentropy`
* Optimizer: Adam

---

## Training

* Train/Test split: 90% training, 10% testing
* Batch size: 32
* Epochs: 20
* Steps per epoch: `len(train_set) // batch_size`
* Uses data generator for memory-efficient training

---

## Caption Generation

* Predicts captions word by word using trained model.
* Stops when `endseq` token is predicted.
* Function `predict_caption(model, image_feature, tokenizer, max_length)` generates captions.

---

## Evaluation

* BLEU scores calculated using NLTK:

  * BLEU-1: 0.4849
  * BLEU-2: 0.2807

---


Compressed files:

* `image_caption_model.h5.gz`
* `tokenizer.pkl.gz`
* `image_features.pkl.gz`

All files are stored in `/kaggle/working/`.

---

## Usage

1. Load compressed model and tokenizer.
2. Load image features.
3. Use `predict_caption` to generate captions for new images.
4. Visualize captions alongside images with Matplotlib.

---

## References

* VGG16 pre-trained model: [Keras Applications](https://keras.io/api/applications/vgg/)
* Flickr8k Dataset: [Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k)
* BLEU metric: Papineni et al., 2002
