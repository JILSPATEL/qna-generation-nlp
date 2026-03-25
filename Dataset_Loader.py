from datasets import load_dataset

# 1. Downloads and loads the SQuAD v1.1 dataset
dataset = load_dataset("rajpurkar/squad")

# 2. Converts the 'train' split to a CSV file named "squad_train.csv"
dataset['train'].to_csv("squad_train.csv")

# 3. (Optional) Repeat for the validation/dev set
dataset['validation'].to_csv("squad_validation.csv")