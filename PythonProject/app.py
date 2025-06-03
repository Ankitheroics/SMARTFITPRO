from flask import Flask, render_template, request
import google.generativeai as genai
import os
import numpy as np
import pickle

# Set your API key
os.environ["GOOGLE_API_KEY"] = "AIzaSyDcXfALSYYiMJq2H8kI4aji8ER1OShbsxk"
genai.configure(api_key=os.environ["GOOGLE_API_KEY"])

app = Flask(__name__)

# Initialize the model
model = genai.GenerativeModel("models/gemini-1.5-flash")
rfr = pickle.load(open('rfr.pkl', 'rb'))


# function to predict calorie burn out
def predict_calorie_burnout(Gender, Age, Height, Weight, Duration, Heart_rate, Body_temp):
    features = np.array([[Gender, Age, Height, Weight, Duration, Heart_rate, Body_temp]])
    prediction = rfr.predict(features).reshape(1, -1)
    return prediction[0][0]


# Function to generate recommendations
def generate_recommendation(dietary_preferences, fitness_goals, lifestyle_factors, dietary_restrictions,
                            health_conditions, user_query, calorie_burnout):
    prompt = f"""
    Based on the user's dietary preferences, fitness goals, lifestyle factors, dietary restrictions,
    and health conditions, generate a personalized fitness and nutrition plan that includes:
    Diet Recommendations [RETURN LIST]: List 5 specific diet types suited to their preferences and goals.
    Workout Options [RETURN LIST]: Suggest 5 workout routines aligned with their fitness level and objectives.
    Meal Suggestions [RETURN LIST]: Provide 5 breakfast ideas and 5 dinner options that match their dietary needs.
    Additional Recommendations [RETURN LIST]: Offer useful snacks, supplements, or hydration tips tailored to their profile.

    User Profile:
    Dietary Preferences: {dietary_preferences}
    Fitness Goals: Weight {fitness_goals}
    Lifestyle: {lifestyle_factors}
    Dietary Restrictions: {dietary_preferences}
    Health Conditions: {health_conditions}
    Calorie Burnout: {calorie_burnout}
    User query: {user_query}
    Ensure that all recommendations are practical, effective, and aligned with their health conditions. In case
    I have provided any wrong inputs or any impossible scenarios, then return empty lists."
    """

    response = model.generate_content(prompt)
    return response.text if response else "No response from the model."


@app.route('/')
def index():
    return render_template('index.html', recommendations=None)


@app.route('/recommendations', methods=['POST'])
def recommendations():
    if request.method == "POST":
        gender = request.form['Gender']
        age = request.form['Age']
        height = request.form['Height']
        weight = request.form['Weight']
        duration = request.form['duration']
        heartrate = request.form['heart_rate']
        bodytemp = request.form['body_temp']

        gender_numeric = 1 if gender == "MALE" else 0 if gender == "FEMALE" else None
        calorie_burnout = predict_calorie_burnout(gender_numeric, age, height, weight, duration, heartrate, bodytemp)

        dietary_preferences = request.form['dietary_preferences']
        fitness_goals = request.form['fitness_goals']
        lifestyle_factors = request.form['lifestyle_factors']
        dietary_restrictions = request.form['dietary_restrictions']
        health_conditions = request.form['health_conditions']
        user_query = request.form['user_query']

        # Generate recommendations using the model
        recommendations_text = generate_recommendation(
            dietary_preferences, fitness_goals, lifestyle_factors, dietary_restrictions,
            health_conditions, user_query, calorie_burnout
        )

        # Parse the results for display
        recommendations = {
            "diet_types": [],
            "workouts": [],
            "breakfasts": [],
            "dinners": [],
            "additional_tips": []
        }

        print("text : ", recommendations_text)

        # Split and map responses based on keywords
        current_section = None
        for line in recommendations_text.splitlines():
            if "Diet Recommendations" in line:
                current_section = "diet_types"
            elif "Workout Options" in line:
                current_section = "workouts"
            elif "Breakfast" in line:
                current_section = "breakfasts"
            elif "Dinner" in line:
                current_section = "dinners"
            elif "Additional Recommendations" in line:
                current_section = "additional_tips"
            elif "])" in line or "]" in line or "Important Note" in line or "Disclaimer" in line:
                current_section = None
            elif line.strip() and current_section:
                recommendations[current_section].append(line.strip())

        print("dict : ", recommendations)
        return render_template('index.html', recommendations=recommendations)


if __name__ == "__main__":
    app.run(debug=True)