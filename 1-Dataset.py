from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
import pandas as pd


def main():
    dataset = BNCI2014_001()
    paradigm = MotorImagery()

    X, y, metadata = paradigm.get_data(dataset=dataset)

    print("Dataset loaded successfully")
    print("X shape:", X.shape)
    print("Unique labels:", set(y))
    print("\nMetadata head:")
    print(metadata.head())

    print("\nSubjects:", metadata["subject"].nunique())
    print("Sessions:", metadata["session"].nunique())
    print("Runs:", metadata["run"].nunique())

    # Add labels to metadata for easier analysis
    df = metadata.copy()
    df["label"] = y

    print("\nTrials per class:")
    print(df["label"].value_counts())

    print("\nTrials per session:")
    print(df["session"].value_counts())

    print("\nTrials per subject:")
    print(df["subject"].value_counts().sort_index())

    print("\nTrials per subject and session:")
    print(pd.crosstab(df["subject"], df["session"]))

    print("\nTrials per class and session:")
    print(pd.crosstab(df["label"], df["session"]))


if __name__ == "__main__":
    main()