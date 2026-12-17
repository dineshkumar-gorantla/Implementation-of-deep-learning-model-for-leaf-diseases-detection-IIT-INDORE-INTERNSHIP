\# Leaf Disease Detection using Knowledge Distillation



Work from my research internship at IIT Indore on detecting plant leaf diseases from images.



\## Problem



Plant diseases reduce crop yield, and checking leaves by hand takes time. Deep learning models can classify diseases from leaf images, but large models are hard to run on low-power devices.



\## Approach



\*\*Knowledge Distillation (KD)\*\* trains a small \*\*student\*\* model using guidance from a larger \*\*teacher\*\* model. The goal is a lighter model that stays accurate.



\*\*Workflow:\*\* Leaf images → Preprocessing → Train teacher → Train student with KD → Test → Compare results



\## How Knowledge Distillation Works



Besides the correct label, the student learns from the teacher's probabilities for every class, which show which diseases look similar. \*\*Temperature (T)\*\* softens these probabilities so the smaller values are easier to learn from.



The standard training loss is:



`Loss = α × Label Loss + (1 − α) × Distillation Loss`



\- \*\*Label Loss:\*\* compares the student's prediction with the correct answer.

\- \*\*Distillation Loss:\*\* compares the student's prediction with the teacher's.

\- \*\*α:\*\* controls the balance between the two.



\## Methods Explored



| Folder name | Method | In simple words |

|---|---|---|

| `KD` | Standard KD | Student learns from softened teacher predictions |

| `LS\_KD` | Label smoothing KD | Reduces overconfidence in labels |

| `Multi\_ATS\_KD` | Multiple asymmetric temperature scaling | Different temperatures for correct and incorrect classes |

| `Multilevel\_Logits\_KD` | Multilevel logit distillation | Matches outputs at more than one level |

| `Refined\_Logits\_KD` | Refined logit distillation | Corrects misleading teacher outputs |

| `Efficient\_Logits\_KD` | Efficient logit distillation | Aims for simpler knowledge transfer |



\## Models



VGG, ResNet and DenseNet models, along with lightweight models such as ShuffleNetV2 and MobileNetV2.



\## Datasets



Maize and grape leaf images. The datasets are not included.



\## Project Files



Experiment folders typically include:



\- `experiment.py`: runs the experiment

\- `model\_builder.py`: defines the models

\- `data\_setup.py`: loads the data

\- `engine.py`: training and testing code

\- `utils.py`: helper functions

\- `Results/`: graphs and reports



\## Evaluation



\- \*\*Accuracy:\*\* share of images classified correctly

\- \*\*Precision:\*\* how many predictions of a disease were right

\- \*\*Recall:\*\* how many real cases of a disease were found

\- \*\*F1-score:\*\* balance of precision and recall

\- \*\*Confusion matrix:\*\* shows which classes get mixed up



The results also include accuracy and loss curves, Top-1 and Top-3 comparisons, and model statistics.



\## How to Run



1\. Clone this repository.

2\. Install PyTorch and the other libraries imported by the code.

3\. Download the dataset and update its path in the code.

4\. Open an experiment folder and run `python experiment.py`.



Trained model weights are not included because of their large size.



\## Applications



With further testing on field images, lightweight models like these could support mobile or edge-device tools for farmers.



\## Author



Venkata Dinesh Kumar Gorantla

