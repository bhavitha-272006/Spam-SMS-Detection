import streamlit as st
import pickle

# Load saved model and vectorizer
model = pickle.load(open("spam_model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

st.title("Spam SMS Detection App")

st.write("Enter a message below to check if it is Spam or Not Spam.")

message = st.text_area("Enter your message")

if st.button("Check Message"):

    message_vector = vectorizer.transform([message])

    prediction = model.predict(message_vector)

    if prediction[0] == 1:
        st.error("This message is Spam 🚨")
    else:
        st.success("This message is Not Spam ✅")