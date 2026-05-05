from flask import Flask, render_template, request, send_from_directory, redirect, url_for
from flask import Response
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt
import pickle
import os
import uuid
import re
import torch
import torch.nn as nn
import pandas as pd
import sqlite3
import soundfile as sf

import tensorflow as tf
from tensorflow.keras.models import load_model
from transformers import BertTokenizer, BertModel
from topic_modelling import Topic_modeling
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
import cv2

# ---------------- App Config ----------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["PLOT_FOLDER"] = "static/plots"

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["PLOT_FOLDER"], exist_ok=True)

# ---------------- AUDIO EMOTION MODEL ----------------
emotion_model = load_model("Models/cnn_emotion_model.h5", compile=False)

with open("Models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

AUDIO_LABELS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad']
EXPECTED_FEATURES = 1620
CONFIDENCE_THRESHOLD = 0.6

# ---------------- TEXT SENTIMENT MODEL ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEXT_LABELS = ['Anger', 'Fear', 'Joy', 'Neutral', 'Sadness']
MAX_LEN = 128

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

class BertClassifier(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        self.bert = BertModel.from_pretrained("bert-base-uncased")
        self.dropout = nn.Dropout(0.3)
        self.fc1 = nn.Linear(self.bert.config.hidden_size, 256)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        x = self.fc1(outputs.pooler_output)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)

text_model = BertClassifier()
text_model.load_state_dict(torch.load("Models/bert_model.pth", map_location=device))
text_model.to(device)
text_model.eval()

# ---------------- UTILITIES ----------------
def clean_text(text):
    text = re.sub(r"http\S+|@\S+|#\S+", "", text)
    text = re.sub(r"[^A-Za-z\s]", "", text)
    return text.strip().upper()

# ---------------- AUDIO FEATURES ----------------
def zcr(data):
    return np.squeeze(librosa.feature.zero_crossing_rate(y=data))

def rmse(data):
    return np.squeeze(librosa.feature.rms(y=data))

def mfcc(data, sr, n_mfcc=13):
    return np.ravel(librosa.feature.mfcc(y=data, sr=sr, n_mfcc=n_mfcc).T)

def extract_features(data, sr):
    return np.hstack((zcr(data), rmse(data), mfcc(data, sr)))

def process_audio(path):
    data, sr = librosa.load(path, duration=2.5, offset=0.6)
    features = extract_features(data, sr)
    features = np.nan_to_num(features)

    if len(features) < EXPECTED_FEATURES:
        features = np.pad(features, (0, EXPECTED_FEATURES - len(features)))
    else:
        features = features[:EXPECTED_FEATURES]

    features = scaler.transform(features.reshape(1, -1))
    features = np.expand_dims(features, axis=2)

    return features, data, sr

# ---------------- PLOTS ----------------
def save_waveplot(data, sr, name):
    path = os.path.join(app.config["PLOT_FOLDER"], f"{name}_wave.png")
    plt.figure(figsize=(8, 3))
    librosa.display.waveshow(data, sr=sr)
    plt.title("Waveform")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

def save_melspectrogram(data, sr, name):
    path = os.path.join(app.config["PLOT_FOLDER"], f"{name}_mel.png")
    plt.figure(figsize=(8, 3))
    mel = librosa.feature.melspectrogram(y=data, sr=sr)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel")
    plt.colorbar(format="%+2.0f dB")
    plt.title("Mel Spectrogram")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return path

# ---------------- TEXT PREDICTION ROUTE ----------------
@app.route("/predict_text", methods=["POST"])
def predict_text():
    text = request.form.get("text", "")

    if text.strip() == "":
        return render_template("home.html", error_message="Please enter some text.")

    cleaned = clean_text(text)

    encoding = tokenizer.encode_plus(
        cleaned,
        add_special_tokens=True,
        max_length=MAX_LEN,
        return_token_type_ids=False,
        padding='max_length',
        truncation=True,
        return_attention_mask=True,
        return_tensors='pt'
    )

    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        outputs = text_model(input_ids, attention_mask)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]

    pred_idx = np.argmax(probs)
    text_emotion = TEXT_LABELS[pred_idx]
    text_conf = round(probs[pred_idx] * 100, 2)

    # Topic Modeling
    df = pd.DataFrame({"sentence": [text]})
    topic_id, top_words = Topic_modeling(df)

    return render_template(
        "result.html",
        text=text,
        text_emotion=text_emotion,
        text_conf=text_conf,
        topic_id=topic_id,
        top_words=top_words
    )


# ---------------- AUDIO PREDICTION ROUTE ----------------
@app.route("/predict_audio", methods=["POST"])
def predict_audio():
    if 'audio' not in request.files:
        return render_template("home.html", error_message="No file uploaded")

    file = request.files['audio']

    if file.filename == "":
        return render_template("home.html", error_message="No selected file")

    filename = str(uuid.uuid4()) + ".wav"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Convert to WAV if needed
    data, sr = librosa.load(filepath, sr=None)
    sf.write(filepath, data, sr)

    features, data, sr = process_audio(filepath)

    preds = emotion_model.predict(features)[0]
    emotion_idx = np.argmax(preds)
    audio_emotion = AUDIO_LABELS[emotion_idx]
    audio_emotion_conf = round(preds[emotion_idx] * 100, 2)

    waveplot = save_waveplot(data, sr, filename)
    melplot = save_melspectrogram(data, sr, filename)

    return render_template(
        "result.html",
        audio_emotion=audio_emotion,
        audio_emotion_conf=audio_emotion_conf,
        waveplot=waveplot,
        melplot=melplot
    )

# ---------------- FACE EMOTION MODEL ----------------
base_effnet = EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(128, 128, 3)
)

x = base_effnet.output
x = GlobalAveragePooling2D()(x)
x = Dropout(0.5)(x)
head = Dense(5, activation='softmax')(x)

face_model = Model(inputs=base_effnet.input, outputs=head)
face_model.load_weights("Models/efficientnet_weights.h5")

FACE_LABELS = ['Angry', 'Fear', 'Happy', 'Sad', 'Surprise']

def make_gradcam(model, img_tensor, class_idx, last_conv="top_conv"):
    grad_model = Model(
        inputs=model.input,
        outputs=[model.get_layer(last_conv).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(img_tensor)
        loss = preds[:, class_idx]

    grads = tape.gradient(loss, conv_out)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_out = conv_out[0]
    heatmap = tf.reduce_sum(conv_out * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + 1e-8

    return heatmap.numpy()

@app.route("/predict_face", methods=["POST"])
def predict_face():
    if 'image' not in request.files:
        return render_template("home.html", error_message="No image uploaded")

    file = request.files['image']

    if file.filename == "":
        return render_template("home.html", error_message="No selected image")

    filename = str(uuid.uuid4()) + ".png"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # Preprocess image
    img = load_img(filepath, target_size=(128, 128))
    img_array = img_to_array(img)
    img_preprocessed = preprocess_input(img_array)
    input_tensor = np.expand_dims(img_preprocessed, axis=0)

    # Prediction
    pred = face_model.predict(input_tensor)
    pred_idx = np.argmax(pred)
    face_emotion = FACE_LABELS[pred_idx]
    face_conf = round(pred[0][pred_idx] * 100, 2)

    # Grad-CAM
    heatmap = make_gradcam(face_model, input_tensor, pred_idx)

    img_cv = cv2.imread(filepath)
    img_cv = cv2.resize(img_cv, (128, 128))

    heatmap = cv2.resize(heatmap, (128, 128))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    overlay = cv2.addWeighted(img_cv, 0.6, heatmap, 0.4, 0)

    heatmap_path = os.path.join(app.config["PLOT_FOLDER"], f"{filename}_heat.png")
    overlay_path = os.path.join(app.config["PLOT_FOLDER"], f"{filename}_overlay.png")

    cv2.imwrite(heatmap_path, heatmap)
    cv2.imwrite(overlay_path, overlay)

    return render_template(
        "result.html",
        face_emotion=face_emotion,
        face_conf=face_conf,
        face_image=filepath,
        heatmap=heatmap_path,
        overlay=overlay_path
    )


# ---------------- REAL-TIME FACE STREAM ----------------

face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

def generate_frames():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            face = frame[y:y+h, x:x+w]

            try:
                face_resized = cv2.resize(face, (128, 128))
                face_array = np.array(face_resized)
                face_preprocessed = preprocess_input(face_array)
                input_tensor = np.expand_dims(face_preprocessed, axis=0)

                pred = face_model.predict(input_tensor, verbose=0)
                idx = np.argmax(pred)
                label = FACE_LABELS[idx]

                cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
                cv2.putText(frame, label, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

            except Exception as e:
                print("Error:", e)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/realtime_face')
def realtime_face():
    return render_template('realtime_face.html')



@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')

@app.route('/home')
def home():
	return render_template('home.html')

@app.route('/prediction')
def prediction():
	return render_template('prediction.html')

@app.route("/graphs")
def graphs():
    return render_template("graphs.html")


@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')



# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=False)
