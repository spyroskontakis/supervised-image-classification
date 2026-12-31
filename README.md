# Supervised Image Classification

In the [University of Ioannina machine learning competition on Kaggle](https://www.kaggle.com/competitions/machine-learning-undergraduate-course-cse-uoi-gr/overview), the task was to predict one of two labels for each face image in the test set, **pleasant** or **unpleasant**.

Kaggle ranked submissions by **F1 score**, which balances precision and recall. We compared seven models. Our **convolutional neural network (CNN)** earned the highest score among our submissions, **0.95752**.

[Explore the notebook](classification.ipynb) · [Read the full report (Greek, PDF)](docs/classification-report.pdf) · [Compare the results](#5-results-and-conclusions) · [Run the project](#run-locally)

## 1. Two ways to classify an image

We compared two ways of learning from the same labelled images.

- **Learn directly from images.** We trained a CNN from scratch. It learned which visual patterns to look for and how to use them to predict a label.
- **Reuse a trained network.** We passed each image through VGG16, a network already trained on ImageNet. We kept its weights fixed and used it to turn each image into a list of numbers describing visual patterns. Six other models used these same numbers, called *features*, to make their predictions.

## 2. Preparing the images

During development, we used up to 200 images per class to check the code quickly. For the final experiments, we used all 6,376 labelled images.

1. The training images were organised into two folders, `pleasant` and `unpleasant`. We used the folder name as the label for every image inside it.
2. We resized each colour image to **50 × 50 pixels** and divided its pixel values by 255 to put them on a scale from 0 to 1.
3. We converted the labels to numbers so the models could use them.
4. For the unlabelled test images, we read the IDs and filenames from `Test-IDs.csv`. This let us match each prediction to the correct image when submitting to Kaggle.

## 3. Training the seven models

### Learning from pixels

Read the diagram from left to right. Early layers pick up simple patterns such as edges. Deeper layers combine these patterns into a more detailed description of the face. The coloured maps show where different filters respond to the image.

![A face passes through a series of feature maps, from local details on the left to a compact representation on the right.](docs/figures/cnn-features.png)

*Example from the introductory lecture, slide 73. The diagram illustrates how features change across layers. The network in our notebook is smaller.*

Our **CNN** starts with a 50 × 50 colour image. It applies two rounds of 3 × 3 filters followed by 2 × 2 max pooling. Pooling keeps the strongest response in each small region. The network then flattens the maps into a single list of numbers and uses fully connected layers to predict the label.

We varied the number of fully connected layers, the fraction of units switched off at random during training (*dropout*), and the number of images processed at once (*batch size*).

### Learning from VGG16 features

We loaded VGG16 without its original classification layers and averaged each feature map into one number. This gave us a compact description of each face. We then tried six ways to turn that description into a prediction.

| Model | How it makes a prediction |
| --- | --- |
| K-nearest neighbors (KNN) | Finds the most similar training images and lets their labels vote. |
| Support vector machine (SVM) | Finds a boundary between the two classes, leaving as much space as possible on either side. |
| Random forest | Combines the predictions of many decision trees. Each tree asks a series of questions about the features. |
| Bagging with linear SVMs | Trains several linear SVMs on different samples of the training data and combines their votes. |
| Shallow neural network | Uses one hidden layer to combine the features before predicting the label. |
| Deep neural network | Uses two to four hidden layers to learn more complex combinations of the same features. |

## 4. Evaluating the models

The [competition instructions reproduced on page 55 of our report](docs/classification-report.pdf#page=55) also asked us to evaluate each model on the training set. We calculated **accuracy**, **precision** and **recall**, built a **confusion matrix** and plotted a **ROC curve** to see how the model’s predictions changed with the decision threshold.

We used **five-fold cross-validation** to try different settings. We split the training images into five groups, trained on four and checked predictions on the fifth. We repeated this until each group had served as the validation set once.

### Reading a confusion matrix

Read across a row to see what happened to images with the same true label. The diagonal cells count correct predictions. The other two cells show which mistakes the model made.

<img src="docs/figures/confusion-matrix.png" alt="Rows show actual classes and columns show predictions. True negatives and true positives lie on the diagonal. False positives are at the top right and false negatives at the bottom left." width="560">

*Classification I, slide 40. Each column groups images that received the same prediction.*

Here is the CNN output from [page 44 of the report](docs/classification-report.pdf#page=44), evaluated on the full labelled dataset. The table follows the notebook’s `LabelEncoder` and the printed matrix. Here `pleasant` is 0 and `unpleasant` is 1. The accompanying report text uses the reverse label order.

| Actual label | Predicted pleasant | Predicted unpleasant |
| --- | ---: | ---: |
| Pleasant | **3,274** (TN) | 120 (FP) |
| Unpleasant | 52 (FN) | **2,930** (TP) |

### What the scores tell us

- **Accuracy** — How many images did the CNN classify correctly? It got 6,204 of 6,376 right (**97.30%**).
- **Precision** — Of the 3,050 images it called unpleasant, 2,930 actually were (**96.07%**).
- **Recall** — Of the 2,982 images labelled unpleasant in the dataset, it identified 2,930 (**98.26%**).
- **F1** — The harmonic mean of precision and recall gives **0.9715** for the unpleasant class. The CNN's **weighted F1 of 0.9730** combines both classes, giving each a weight proportional to its number of images.

<details>
<summary>See the formulas for accuracy, precision, recall and F1</summary>

#### Accuracy

<img src="docs/figures/accuracy.png" alt="Accuracy equals the number of true positives plus true negatives divided by the total number of images." width="340">

#### Precision and recall

<img src="docs/figures/precision-recall.png" alt="Precision is TP divided by TP plus FP. Recall is TP divided by TP plus FN." width="680">

#### F1 for one class

<img src="docs/figures/f1-score.png" alt="F1 equals twice the product of precision and recall divided by their sum." width="410">

</details>

### Submitting predictions to Kaggle

For each model, we submitted a CSV file with one row per test image. The `ID` column identifies the image and `LABEL` contains the prediction. The submission format uses **1 for pleasant** and **0 for unpleasant**, so we reversed the notebook’s internal labels before export.

## 5. Results and conclusions

The original project report compares two sets of F1 scores. **Jupyter** shows how the models performed on the full labelled dataset, including images used for training. **Kaggle** shows how their submissions scored on the separate test images. The table follows the Kaggle ranking on page 56 of the report.

| Model | Jupyter F1 | Kaggle F1 |
| --- | ---: | ---: |
| **CNN** | 0.9730 | **0.95752** |
| SVM | 0.6834 | 0.80442 |
| Random forest | 1.0000 | 0.78966 |
| Bagging with linear SVMs | 0.6835 | 0.77857 |
| KNN | 0.7466 | 0.71532 |
| Shallow neural network | 0.6632 | 0.69491 |
| Deep neural network | 0.6544 | 0.66898 |

The **random forest** classified every image correctly in the local evaluation, but its Kaggle F1 fell to 0.78966. This gap suggests overfitting. A model can learn the training examples very well and still make mistakes on new images.

The **CNN** ranked first on Kaggle. The **SVM** was the strongest of the six models using VGG16 features. Adding more hidden layers did not help in this experiment. The deep network scored slightly below the shallow one.

### Why the scores in results.csv differ

[results.csv](results.csv) records the **best individual validation fold** found for each model in the saved notebook outputs. For example, the CNN's 0.9130 comes from that search. The report lists 0.9200 for its best CNN fold, so the two records differ. Neither value is a five-fold average or a Kaggle score.

The notebook uses weighted F1 for the first five models and binary F1 for the two final neural networks. For a more consistent comparison, we would use one F1 definition and report the average and spread across all five folds. We would also check VGG16's input scaling, since the notebook applies ImageNet preprocessing to pixels already scaled to 0–1.

## Run locally

Use Python 3.11 in a virtual environment. The dependency versions are a suggested environment for the original code. The images and test manifest are external and are excluded from this repository.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab classification.ipynb
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. Run commands from the repository root after placing the files as follows.

| Local path | Expected contents |
| --- | --- |
| `data/train/pleasant/` | Pleasant training images |
| `data/train/unpleasant/` | Unpleasant training images |
| `data/test/` | Unlabelled images named in the manifest |
| `data/Test-IDs.csv` | UTF-8 CSV with ID and Filename columns |

Before running the notebook, check that each test ID is unique and every filename in `Test-IDs.csv` matches an image in `data/test/`. The notebook skips missing images but keeps their IDs, which can cause a length mismatch when exporting predictions.

Run the notebook in order with a fresh kernel. VGG16 downloads ImageNet weights on first use. Full parameter searches can be expensive. The notebook overwrites the image arrays with feature vectors midway through the run. Restart before repeating the CNN section.

The notebook writes one `predictions_submit_*.csv` file per model.

## Credits and provenance

Joint coursework by **Konstantinos-Andrianos Kossyvakis** and **Spyridon Kontakis**. This edition uses relative data paths and removes student numbers, saved outputs and machine-specific metadata. The comparison table uses the original course report. The validation CSV uses the saved notebook outputs. The experiment has not been rerun for this edition.

**Lecture figures.** K. Blekas, *Machine Learning* (MYE 002), University of Ioannina, 2021. The feature diagram comes from *Introduction* (slide 73). The confusion matrix and metric formulas come from *Classification I* (slides 40–43). The Greek text in slides 40 and 42 has been translated into English.
