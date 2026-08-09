# facevault

A small computer vision app that turns a face into a list of numbers, and recognizes people by comparing those numbers.

facevault is not a production security system. It is a learning project built to actually understand what an embedding is, instead of treating face recognition as a black box.

## What it does

* Upload a photo of a person, give them a name, and the app turns their face into a 128 number vector and files it in a small local database
* Upload a new photo and the app tells you who it is closest to, along with the actual distance number behind that decision
* A Vector Space tab plots every stored face as a dot on a 2D map, so you can watch photos of the same person cluster together

## The idea in plain terms

A pretrained deep learning model called Facenet looks at a face and outputs 128 numbers. Nobody trains this model from scratch here, it already learned from millions of faces how to represent one.

Two photos of the same person produce vectors that land close together. Two different people produce vectors that land far apart. Recognizing someone is not a lookup, it is a distance calculation, the closest stored vector wins.

## Project structure
facevault/
├── app.py the Streamlit app
├── src/
│ ├── embeddings.py photo in, 128 number vector out
│ ├── similarity.py the distance math between two vectors
│ └── database.py save, load, and match known faces
├── build_database.py a small script to file the first people in
├── run_test.py a script for testing the embedding step by itself
├── identify_test.py a script for testing identification directly
├── .streamlit/
│ └── config.toml the dark theme
├── requirements.txt
└── .gitignore
## Setup

This project uses Python 3.12. Newer Python versions are not yet fully supported by TensorFlow, which this project depends on.
git clone https://github.com/sharmilad24/Facevault.git
cd facevault
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt


The first run downloads the pretrained model weights, which needs an internet connection once. After that, everything runs locally.

## Running it

streamlit run app.py


This opens the app in your browser. From there:

1. Go to **Add a Person**, upload a couple of clear photos of a person, and file them under their name
2. Go to **Identify**, upload a new photo, and see who it is matched against
3. Go to **Vector Space** to watch the dots cluster once you have filed at least two people

## A note on privacy

Real faces are being processed here. Test photos and the generated `data/known_faces.json` file are kept out of this repository on purpose, through `.gitignore`. If you clone this, use your own photos, or photos of people who are fine with it, and keep them local.

## Built with

Python, DeepFace, Facenet, Streamlit, and scikit learn for the vector space projection.

## What could come next

* Compare `Facenet` against a heavier model like `ArcFace` to see if accuracy improves
* Swap the JSON file for a real vector database, since checking distance against everyone one by one does not scale past a handful of people
* Deploy it publicly with Streamlit Community Cloud instead of running it locally