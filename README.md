# Supervised Image Classification

We trained seven models to classify facial images as **pleasant** or **unpleasant**. Our convolutional neural network (CNN) achieved **0.95752 F1 on Kaggle**, the highest score among our seven submissions.

## Project overview

Which works better on new images, learning patterns from scratch or reusing patterns learned by a pretrained network?

We trained one CNN from scratch. For the other six models, we used **VGG16**, a network trained on ImageNet, to describe each image as a list of numbers. This let us compare six classifiers using exactly the same features.

## Dataset

We trained our models on **6,376 photos** labelled `pleasant` or `unpleasant`. We then predicted the labels for **500 new photos**. Kaggle compared our predictions with the correct answers.

**Want to see the results?** Open [classification.ipynb](classification.ipynb) on GitHub to see the code, charts and results for all seven models. You only need the original photos and `Test-IDs.csv` if you want to run the experiment again.

**Want to use the dataset?** Access to the original Kaggle dataset is restricted. We chose to leave the photos out of this repository because they’re protected by copyright. Feel free to [contact me](https://github.com/spyroskontakis) if you have questions about access. [Dataset licence (CC BY-NC-ND 4.0)](https://creativecommons.org/licenses/by-nc-nd/4.0/)

**Want to try an example?** You can [run the demo](#run-the-demo) without a Kaggle account. One model learns to tell `happy` and `sad` faces apart using 311 public photos from CMU. Because the photos and labels differ, the demo and Kaggle scores are not directly comparable.

## Data preprocessing

We started with up to 200 images per class to check the code quickly. We then used the full dataset.

1. **Read the label from the folder.** Every image in `pleasant/` gets the label `pleasant`. The same rule applies to `unpleasant/`.
2. **Resize the images.** We converted each image to **50 × 50 RGB pixels** and divided the pixel values by 255 to bring them into the range 0-1.
3. **Encode the labels.** The notebook uses 0 for pleasant and 1 for unpleasant. The competition uses the reverse order, so we switch the labels when exporting predictions.
4. **Match each prediction to an ID.** We load the test images in the order listed in `Test-IDs.csv`. This keeps each prediction paired with the right image.

## Methodology

### Learning from pixels with a CNN

Read the diagram from left to right. Early layers detect simple patterns such as edges. Deeper layers combine them into more detailed features. The coloured maps show where different filters respond to an image.

![A face passes through a series of feature maps, from local details on the left to a compact representation on the right.](docs/figures/cnn-features.png)

*Example from the introductory lecture, slide 73. The diagram illustrates how features change across layers. The network in our notebook is smaller.*

Imagine we give our CNN a photo of someone smiling. How does it go from a grid of pixels to a prediction?

1. **First convolution (80 filters)**

   The CNN looks at small patches of 3 × 3 pixels at a time. During training, the 80 filters learn to pick up patterns such as edges and curves. One filter might respond to part of the outline of a lip.

2. **Batch normalisation**

   We adjust the scale of each filter’s responses using the images in the current training batch. This helps keep training stable.

3. **Max pooling**

   For each filter, we keep only the highest value in each 2 × 2 region. This reduces the amount of data while keeping the strongest response in each region.

4. **Second convolution (85 filters)**

   The next 85 filters combine the patterns found in the first layer. For example, several short edges and curves might form the outline of a smile. We then repeat batch normalisation and max pooling.

5. **Flattening and fully connected layers**

   We turn the remaining values into a single list of numbers. The fully connected (dense) layers learn which combinations of features help distinguish the two classes.

6. **Final prediction (sigmoid)**

   The sigmoid function gives us a score between 0 and 1. In our notebook, a score of **0.5 or below** means `pleasant`, and a score **above 0.5** means `unpleasant`.

### Learning from VGG16 features

#### What is VGG16?

VGG16 is a convolutional neural network (CNN) developed by the Visual Geometry Group at the University of Oxford. The version we used was trained on more than one million images from the ImageNet dataset.

During training, VGG16 learned to recognise visual patterns such as edges, shapes and textures. We reused that knowledge to extract features from our photos of faces. This is a form of **transfer learning**.

Let’s use the same photo of someone smiling to see how this works.

1. **Start with a pretrained network**

   We loaded VGG16 with the weights it learned on ImageNet. These weights are the numbers that determine which patterns each filter responds to.

2. **Keep the layers that find patterns**

   We removed the final classification layers of VGG16, which were originally designed to classify images into 1,000 different ImageNet categories. We kept the remaining weights fixed and used the network only to extract features from our images.

3. **Turn the photo into 512 numbers**

   Our 50 × 50 photo has three colour values per pixel, or 7,500 numbers in total. VGG16 produces 512 feature maps, each showing how strongly a filter responds to the image. **Global average pooling** takes the average of each map. That gives us one number per map, or **512 features per photo**.

4. **Train six classifiers separately**

   For each training photo, we gave all six classifiers the same 512 numbers and the correct label, `pleasant` or `unpleasant`. This let us compare how each classifier used the same information.

5. **Make a prediction for a new photo**

   Imagine the smiling face is a new photo. We pass it through VGG16 and give each classifier the resulting 512 numbers. For example, our KNN model looks for the 15 most similar training photos. If 10 are labelled `pleasant` and 5 are labelled `unpleasant`, KNN predicts `pleasant`.

**How does each classifier decide?**

The examples below use the settings selected in our saved notebook.

| Classifier | How it makes a prediction |
| --- | --- |
| **K-nearest neighbours (KNN)** | Compares the 512 numbers with those of the training photos. The most common label among the 15 closest matches wins. |
| **Support vector machine (SVM)** | Learns a boundary between the two groups of photos. The side the new photo falls on determines its label. |
| **Random forest** | Each of 50 decision trees asks a series of questions, such as whether a feature is above a certain value. The forest averages the trees’ estimates and chooses the more likely label. |
| **Bagged linear SVM** | We train 13 linear SVMs on different samples of the training photos. Each estimates how likely the two labels are. We average those estimates and choose the more likely label. |
| **Shallow multilayer perceptron (MLP)** | One hidden layer learns which features are useful together. The output layer uses those combinations to predict the label. |
| **Deep MLP** | The first hidden layer combines the original features. A second hidden layer combines those results before the network predicts the label. |

## Hyperparameter tuning

We used **five-fold cross-validation**. We split the labelled images into five groups, trained on four and evaluated on the fifth. We rotated the groups until each one had served as the validation set.

For the CNN, we varied the number of dense layers, the fraction of units switched off at random during training (*dropout*) and the number of images processed at once (*batch size*).

For each model, the original code selected the settings that produced the **highest F1 on a single fold**. This can favour a particularly easy split. A five-fold average would give a more stable comparison.

<details>
<summary>See the settings we tried and the ones selected in the saved notebook</summary>

| Model | Values in the search | Selected settings |
| --- | --- | --- |
| CNN | 1, 3 or 5 dense layers · dropout 0.25 or 0.30 · batch size 32 or 64 | 5 layers, 0.25, 32 |
| KNN | 15, 30, 50 or 70 neighbours · Manhattan, cosine or Euclidean distance | 15, Manhattan |
| SVM | RBF, polynomial, linear or sigmoid kernel · C of 0.1, 1, 10 or 100 | Linear, C = 10 |
| Random forest | 5, 50 or 150 trees · maximum depth 10, 20 or 30 | 50 trees, depth 20 |
| Bagged linear SVM | 10, 13, 15, 17 or 20 estimators | 13 estimators |
| Shallow MLP | 64, 128, 256 or 512 units · sigmoid, ReLU or tanh · SGD or Adam | 512 units, ReLU, Adam |
| Deep MLP | 2, 3 or 4 layers · same widths and activations as the shallow MLP · Adam in both optimiser passes | 2 layers, 512 units each, ReLU, Adam |

We trained the CNN and both MLPs for seven epochs per fit. Each hidden dense layer in the CNN has 155 units. The [notebook](classification.ipynb) shows the code and saved output for each search.

</details>

## Evaluation

We also evaluated the models on all the labelled images. This helps us understand the mistakes each model made on familiar examples. Kaggle scored our predictions on a separate set of test images.

### Reading a confusion matrix

Read across a row to see what happened to images with the same true label. The diagonal counts correct predictions. The other cells show the two types of mistakes.

<img src="docs/figures/confusion-matrix.png" alt="Rows show actual classes and columns show predictions. True negatives and true positives lie on the diagonal. False positives are at the top right and false negatives at the bottom left." width="560">

*Classification I, slide 40. Each column groups images that received the same prediction.*

Here is the CNN example from [page 44 of the report](docs/classification-report.pdf#page=44). We follow the notebook’s label order, with **unpleasant** as the positive class. The report’s written explanation uses the competition’s reverse order.

| Actual label | Predicted pleasant | Predicted unpleasant |
| --- | ---: | ---: |
| Pleasant | **3,274** (TN) | 120 (FP) |
| Unpleasant | 52 (FN) | **2,930** (TP) |

### What the numbers mean

- **Accuracy** - How many images did the CNN classify correctly? It got 6,204 of 6,376 right (**97.30%**).
- **Precision** - Of the 3,050 images it called unpleasant, 2,930 actually were (**96.07%**).
- **Recall** - Of the 2,982 images labelled unpleasant in the dataset, it identified 2,930 (**98.26%**).
- **F1** - The harmonic mean of precision and recall gives **0.9715** for the unpleasant class. The CNN's **weighted F1 of 0.9730** combines both classes, giving each a weight proportional to its number of images.

<details>
<summary>See the formulas for accuracy, precision, recall and F1</summary>

#### Accuracy

<img src="docs/figures/accuracy.png" alt="Accuracy equals the number of true positives plus true negatives divided by the total number of images." width="340">

#### Precision and recall

<img src="docs/figures/precision-recall.png" alt="Precision is TP divided by TP plus FP. Recall is TP divided by TP plus FN." width="680">

#### F1 for one class

<img src="docs/figures/f1-score.png" alt="F1 equals twice the product of precision and recall divided by their sum." width="410">

</details>

### Reading a ROC curve

We label an image unpleasant when the CNN score is above 0.5. Lowering that threshold can increase the number of images we label unpleasant. The **receiver operating characteristic (ROC) curve** plots the fraction of unpleasant images we catch against the fraction of pleasant images we flag by mistake as we vary the threshold. Each of the seven experiments in the [notebook](classification.ipynb) includes its own curve.

## Experimental results

Each model produced a CSV with an `ID` and a predicted `LABEL` for every test image. The **Kaggle F1** column uses the scores shown in our submission screenshots. Each Kaggle score links to its screenshot in the report.

| Model | Peak fold F1 | Full set F1 (notebook) | Full set F1 (report) | Kaggle F1 |
| --- | ---: | ---: | ---: | ---: |
| **CNN** | 0.9130 | 0.8304 | 0.9730 | [**0.95752**](docs/classification-report.pdf#page=45) |
| SVM | 0.6989 | 0.6835 | 0.6834 | [0.80442](docs/classification-report.pdf#page=49) |
| Random forest | 0.7492 | 0.9992 | 1.0000 | [0.78966](docs/classification-report.pdf#page=50) |
| Bagged linear SVM | 0.6910 | 0.6826 | 0.6835 | [0.77857](docs/classification-report.pdf#page=52) |
| KNN | 0.7255 | 0.7466 | 0.7466 | [0.71532](docs/classification-report.pdf#page=47) |
| Shallow MLP | 0.6733 | 0.0617 | 0.6632 | [0.69491](docs/classification-report.pdf#page=53) |
| Deep MLP | 0.6833 | 0.6341 | 0.6544 | [0.66425](docs/classification-report.pdf#page=55) |

The **peak fold** is the best validation result in the saved notebook. Both **full set** columns include training images. Use the **Kaggle** column to compare performance on new images. [View all scores as CSV](results.csv).

<details>
<summary>Why the notebook, report and submission scores differ</summary>

The notebook and report preserve different local results. For example, the saved CNN run selected five dense layers and reached 0.9130 on its best fold. [Page 44](docs/classification-report.pdf#page=44) shows one dense layer and 0.9200. The full-set F1 values also differ. We kept both records so each number can be checked against its source.

For the deep MLP, the [submission screenshot and text on page 55](docs/classification-report.pdf#page=55) show **0.66425**. The [summary on page 56](docs/classification-report.pdf#page=56) lists **0.66898**. We use the screenshot in the table and keep both values in [results.csv](results.csv).

The `metric` column describes local F1. The CNN, KNN, SVM, random forest and bagged SVM use weighted F1 across the two classes. The MLPs use binary F1 for the unpleasant class. The CSV also records the page for each submission and the Kaggle values listed in the report summary.

</details>

## Conclusions and limitations

The **CNN** achieved our best Kaggle F1 at **0.95752**. The **linear SVM** was the strongest of the six classifiers using VGG16 features at **0.80442**. Adding hidden layers to the MLP did not improve its Kaggle score in this experiment.

The **random forest** classified every labelled image correctly in the report, yet scored **0.78966** on Kaggle. This gap suggests overfitting. A model can remember training examples and still make mistakes on new images.

<details>
<summary>What we would change in a follow-up experiment</summary>

- Use the same F1 definition for all models and report the mean and spread across all five folds. Fix the training seeds as well as the fold split.
- Refit the CNN on all labelled images after tuning. The original loop keeps the model from the last fold of the chosen settings, which may differ from the highest-scoring fold.
- Check the input scale for VGG16. The notebook applies ImageNet preprocessing to pixels already scaled to 0-1.
- Compare SGD and Adam separately in the deep MLP. The original loop reuses `optimizer_type` from the shallow MLP, so it uses Adam on both passes when the cells run in order.

</details>

## Run locally

### Run the demo

With Python 3.11 installed, download the project and open a terminal in the folder containing [demo.ipynb](demo.ipynb). Run the commands for your operating system.

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pillow scikit-learn
python -m jupyter lab demo.ipynb
```

<details>
<summary>Windows PowerShell</summary>

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install jupyterlab numpy pillow scikit-learn
.\.venv\Scripts\python.exe -m jupyter lab demo.ipynb
```

</details>

In JupyterLab, select **Run > Run All Cells**. The notebook downloads the photos, trains the model and shows how many predictions it got right.

### Rerun the original experiment

Create a folder called `data` next to `classification.ipynb` and arrange the files as shown below.

| Local path | Contents | Count |
| --- | --- | ---: |
| `data/train/pleasant/` | Images labelled pleasant | 3,394 |
| `data/train/unpleasant/` | Images labelled unpleasant | 2,982 |
| `data/test/` | Test images | 500 |
| `data/Test-IDs.csv` | One ID and filename per test image | 500 rows |

Check that each ID appears only once in `Test-IDs.csv` and that every filename matches a photo in `data/test/`. A missing photo leaves an ID without a prediction.

With Python 3.11 installed, open a terminal in the folder containing `classification.ipynb` and run the commands below.

**macOS or Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab classification.ipynb
```

<details>
<summary>Windows PowerShell</summary>

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m jupyter lab classification.ipynb
```

</details>

In JupyterLab, select **Kernel > Restart Kernel and Run All Cells**. The first run downloads the pretrained VGG16 weights. The notebook tries hundreds of model settings, so this can take a long time.

- To repeat the CNN section, reload the photos first. The VGG16 step replaces them in memory with lists of numbers.
- Each run saves seven `predictions_submit_*.csv` files in the project folder. Save a copy before running again if you want to keep earlier predictions.
- We suggest the versions in [requirements.txt](requirements.txt). We have not repeated the full experiment with these versions.

## Authors and references

We completed this project together at the University of Ioannina in spring 2025.

[Konstantinos-Andrianos Kossyvakis](https://github.com/Mrkossy123) and [Spyridon Kontakis](https://github.com/spyroskontakis)

### Figure credits

We used the University of Ioannina’s 2021 *Machine Learning* slides for the CNN diagram (*Introduction*, slide 73) and the confusion matrix and formulas (*Classification I*, slides 40-43). We translated the Greek text on slides 40 and 42 into English.
