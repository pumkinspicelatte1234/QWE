from __future__ import annotations

import csv
import os
import sys
from typing import List, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image


# Data model

class Question:
    def __init__(self, qid: int, text: str, options: List[str], correct_index: int, image_path: str | None = None):
        self.qid = qid
        self.text = text
        self.options = options  # length should be 4
        self.correct_index = correct_index  # 0-based index
        self.image_path = image_path  # optional path to image (Type B)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "qid": self.qid,
            "text": self.text,
            "options": self.options,
            "correct_index": self.correct_index,
            "image_path": self.image_path,
        }


image_path = "input_images/Katong_otak_otak.jpg"

img = Image.open(image_path)

def load_question_bank() -> List[Question]:
    questions = [
        Question(
            qid=1,
            text="The Flatbread that is Roti Canai that is brought to Malaysia by which peoples? (Type A)",
            options=[
                "A.	Tamil, where the Vietnamese migrant who brought their culinary traditions to Malaya",
                "B.	Tamil, where Indian migrant the Tamil who brought their culinary traditions to Malaya",
                "C.	Orang Asli, who create the Flatbread after being inspire from Indian immigrant culinary food",
                "D.	Banjarese, where the Banjarese migrant brought their culinary traditions to Malaya",
            ],
            correct_index=0,
            image_path=None,
        ),
        Question(
            qid=2,
            text="What is the food of Char Kway Teow and who created it? (Type A)",
            options=[
                "A.	Fried Chicken lace with BBQ sauce that is created by the British during colonial rule",
                "B.	Friend Rice with Eggs and Sausages that is created by Teochew and Hokkien immigrants in the 20th Century",
                "C.	Wok-Frierd Noodles with Mince Meat, Pepper, and Chicken Slice that is created by the Tamil in the 19th Century",
                "D.	Wok-Frierd Noodles with Prawn, Cockle, and Chive that is created by Teochew and Hokkien immigrants in the 19th Century",
            ],
            correct_index=3,
            image_path=None,
        ),
        Question(
            qid=3,
            text="Name this food where Muar, Johor is known for and its origin. (Type B)",
            options=[
                "A.	Fried Fish Cake, its originated from Singapore",
                "B.	Otak-Otak, its originated from Vietnam",
                "C.	Kuih, originated from Thailand",
                "D.	Otak-Otak, originated from Palembang from South Sumatra of Indonesia",
            ],
            correct_index=0,
            image_path=image_path="input_images/Katong_otak_otak.jpg",
            img = Image.open(image_path),
        ),
        Question(
            qid=4,
            text="Name this food where it originated from and who brought them? (Type B)",
            options=[
                "A.	Youtiao, known in Malaysia as yau char kwai or cakoi, originated from China during the Song Dynasty where it was later brought by Chinese immigrants, it is a staple breakfast and teatime food in Malaysia",
                "B.	Jianbing, Kaya toast with eggs that was brought Chinses cuisine to Malaysia variant where Malaysia local adaptation is often served with kaya or peanut spread",
                "C.	Cha Kuih or Char Kuey Teow where it origin came from Chinese immigrant cuisine, adapted in Malaysia for tea-time snacks and breakfast contexts",
                "D.	Nian Gao (Rice cake) where it origin came from Chinese immigrant cuisine, widely consumed during treats and breakfast/tea-time in Malaysia",
            ],
            correct_index=1,
            image_path=image_path="input_images/youtiao_11.jpg",
            img = Image.open(image_path),
        ),
    ]
    return questions



def ensure_output_dir(path: str) -> None:
    dirpath = os.path.dirname(path)
    if dirpath and not os.path.exists(dirpath):
        os.makedirs(dirpath, exist_ok=True)


def save_results_csv(filename: str, results: List[Dict[str, Any]]) -> None:
    ensure_output_dir(filename)
    fieldnames = ["name"] + [f"q{q.qid}" for q in load_question_bank()]
    with open(filename, mode="w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow(row)


def ask_question(question: Question, participant_name: str) -> int:
    print(f"\nQuestion {question.qid} for {participant_name}:")
    print(question.text)
    if question.image_path:
        print(f"[Image: {question.image_path}]")

    for idx, option in enumerate(question.options, start=1):
        print(f"  {idx}. {option}")

    while True:
        try:
            choice = input("Enter your answer (1-4): ").strip()
            if choice.lower() in {"q", "quit"}:
                print("Quitting the quiz early.")
                sys.exit(0)
            choice_int = int(choice)
            if 1 <= choice_int <= 4:
                return choice_int - 1
            else:
                print("Please enter a number between 1 and 4.")
        except ValueError:
            print("Invalid input. Please enter a number between 1 and 4.")


def run_quiz_for_participant(name: str, questions: List[Question]) -> Dict[str, Any]:
    print(f"\nStarting quiz for: {name}")
    answers = []
    score = 0

    for q in questions:
        user_index = ask_question(q, name)
        answers.append(user_index)
        if user_index == q.correct_index:
            score += 1

    result = {
        "name": name,
    }
    for i, ans_index in enumerate(answers, start=1):
        result[f"q{i}"] = ans_index

    result["score"] = score
    return result



def analyze_results(results: List[Dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(results)
    for i in range(1, 5):
        col = f"q{i}"
        if col not in df.columns:
            df[col] = np.nan

    if "score" not in df.columns:
        df["score"] = df[[f"q{i}" for i in range(1, 5)]].apply(
            lambda row: sum(
                (row[f"q{i}"] == load_question_bank()[i - 1].correct_index)
                for i in range(1, 5)
            ),
            axis=1,
        )


    scores = df["score"].astype(int).values
    average_score = float(np.mean(scores))
    median_score = float(np.median(scores))


    summary = {
        "average_score": average_score,
        "median_score": median_score,
        "num_participants": int(len(df)),
    }

    summary_df = pd.DataFrame([summary])
    return df, summary_df


def visualize_results(df: pd.DataFrame, title: str = "Quiz Score Distribution") -> None:
    if "score" not in df.columns:
        print("No score data available for visualization.")
        return

    scores = df["score"].astype(int).values
    plt.figure(figsize=(6, 4))
    plt.hist(scores, bins=np.arange(0, 5 + 1) - 0.5, edgecolor="black")
    plt.title(title)
    plt.xlabel("Score (out of 4)")
    plt.ylabel("Number of participants")
    plt.xticks(range(0, 5))
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.show()




def main():
    questions = load_question_bank()
    if len(questions) != 4:
        print("Error: The question bank must contain exactly 4 questions.")
        sys.exit(1)

    MIN_PARTICIPANTS = 5
    results: List[Dict[str, Any]] = []

    print("Malaysian Delicacies Knowledge Quiz")
    print("-----------------------------------")
    print(f"Please enter at least {MIN_PARTICIPANTS} participants.\n")

    participant_count = 0
    while participant_count < MIN_PARTICIPANTS:
        name = input(f"Enter participant {participant_count + 1} name (or type 'quit' to exit): ").strip()
        if not name:
            print("Name cannot be empty. Please try again.")
            continue
        if name.lower() in {"quit", "exit"}:
            print("Exiting before reaching the minimum number of participants.")
            break

        participant_result = run_quiz_for_participant(name, questions)
        results.append(participant_result)
        participant_count += 1
        print(f"Finished quiz for {name}. Current score: {participant_result['score']}/{4}\n")

    if len(results) < MIN_PARTICIPANTS:
        print(f"Only {len(results)} participants completed the quiz. At least {MIN_PARTICIPANTS} are required for analysis.")
        print("Exiting without analysis.")
        return

    output_csv = "output/results.csv"
    save_results_csv(output_csv, results)
    print(f"\nAll results saved to: {output_csv}")

    df, summary_df = analyze_results(results)
    print("\nSummary Statistics:")
    print(summary_df.to_string(index=False))

    print("\nPer-Participant Results:")
    print(df[['name', 'score'] + [f"q{i}" for i in range(1, 5)]].to_string(index=False))

    visualize = input("\nWould you like to view a score distribution histogram? (y/n): ").strip().lower()
    if visualize == "y":
        visualize_results(df, title="Quiz Score Distribution (4 questions)")

    print("\nProgram completed.")

if __name__ == "__main__":
    main()