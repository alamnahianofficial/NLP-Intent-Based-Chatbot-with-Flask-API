from flask import Flask, render_template, request, jsonify
from predict import get_response

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json["message"]
    bot_response = get_response(user_input)
    return jsonify({"reply": bot_response})

if __name__ == "__main__":
    app.run(debug=True)
