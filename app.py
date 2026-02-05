import os
from flask import Flask, render_template, request
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

client = Groq(api_key=os.getenv("groq_api_key"))

def analyze_sentiment(text):
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a sentiment analysis assistant. "
                    "Analyze the given text and extract statements. "
                    "Classify each statement as Positive, Negative, or Neutral. "
                    "Return the result strictly in this format:\n\n"
                    "Positive:\n- statement\n\n"
                    "Negative:\n- statement\n\n"
                    "Neutral:\n- statement"
                )
            },
            {"role": "user", "content": text}
        ],
        temperature=0.3,
    )

    return response.choices[0].message.content



@app.route("/", methods=["GET", "POST"])
def home():
    analysis = None
    if request.method == "POST":
        user_text = request.form["text"]

        if user_text.strip():
            analysis = analyze_sentiment(user_text)
        else:
            analysis = "Please enter some text."

    return render_template("index.html", analysis=analysis)


if __name__ == "__main__":
    app.run(debug=True)
