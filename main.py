# main.py
from cartiq import load_and_process

if __name__ == "__main__":
    df = load_and_process()  # this reads from data/your_dataset.csv
    print(df.head())
