import os

# Tests must never read or write real Kaggle runs, even when they are run on Kaggle.
os.environ["TRINITY_LOCAL"] = "1"
