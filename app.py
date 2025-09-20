from flask import Flask, render_template, request, jsonify

app = Flask(__name__)

# Homepage route
@app.route('/')
def home():
    return """
    <h1>Movie Sentiment Analysis</h1>
    <form action="/predict" method="post">
        <label for="review">Enter your movie review:</label><br>
        <textarea name="review" rows="5" cols="50"></textarea><br><br>
        <input type="submit" value="Analyze Sentiment">
    </form>
    """

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():
    review = request.form.get('review')
    if not review:
        return "No review text provided!", 400

    # Dummy sentiment logic (replace with your trained model)
    sentiment = "Positive" if "good" in review.lower() else "Negative"

    return f"<h2>Sentiment: {sentiment}</h2><a href='/'>Back</a>"

if __name__ == '__main__':
    app.run(debug=True)
