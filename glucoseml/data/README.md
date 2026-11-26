# Pima Indians Diabetes dataset

`pima-indians-diabetes.csv` is the headerless, 768-row, nine-column CSV used by the training script. The first eight columns are pregnancies, glucose, diastolic blood pressure, triceps skin-fold thickness, two-hour serum insulin, BMI, diabetes pedigree function, and age. The final column is the binary outcome label.

The file was obtained from Jason Brownlee's public Datasets repository: <https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv>. The `mlbench` documentation records the underlying UCI dataset source and attributes its original data ownership to the National Institute of Diabetes and Digestive and Kidney Diseases, with Vincent Sigillito as donor: <https://search.r-project.org/CRAN/refmans/mlbench/help/PimaIndiansDiabetes.html>.

The `mlbench` documentation notes that zeros in glucose, blood pressure, triceps skin fold, insulin, and BMI can be physically impossible values and are treated as missing in the corrected dataset. This project marks those zero values as missing and fits median imputation only on the training split. The exported model file contains the learned preprocessing values and logistic-regression weights. The website performs inference locally in the browser.

This data and model are for an educational machine-learning exercise. They are not clinically validated and must not be used for diagnosis or care decisions.
