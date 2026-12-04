"""Fetch and verify the experiment CSV from Kaggle."""

from diabetes_g6.data import download_dataset


if __name__ == "__main__":
    print(f"Dataset ready: {download_dataset()}")
