import streamlit as st
import librosa
import numpy as np
import joblib


# ==============================
# Load Saved Model
# ==============================

model = joblib.load(
    "TESS Toronto emotional speech set data/emotion_model.pkl"
)

scaler = joblib.load(
    "TESS Toronto emotional speech set data/scaler.pkl"
)

encoder = joblib.load(
    "TESS Toronto emotional speech set datamodels/encoder.pkl"
)


# ==============================
# Feature Extraction
# Same as Training
# ==============================

def extract_features(audio_file):

    audio, sr = librosa.load(
        audio_file,
        duration=3
    )

    features = []


    # MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    features.extend(
        np.mean(mfcc.T, axis=0)
    )


    # Chroma

    chroma = librosa.feature.chroma_stft(
        y=audio,
        sr=sr
    )

    features.extend(
        np.mean(chroma.T, axis=0)
    )


    # Mel Spectrogram

    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=sr
    )

    features.extend(
        np.mean(mel.T, axis=0)
    )


    # Zero Crossing Rate

    zcr = librosa.feature.zero_crossing_rate(
        audio
    )

    features.append(
        np.mean(zcr)
    )


    # RMS Energy

    rms = librosa.feature.rms(
        y=audio
    )

    features.append(
        np.mean(rms)
    )


    # Spectral Centroid

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr
    )

    features.append(
        np.mean(centroid)
    )


    return np.array(features)



# ==============================
# Streamlit Interface
# ==============================

st.set_page_config(
    page_title="Speech Emotion Detection",
    page_icon="🎤"
)


st.title("🎤 Speech Emotion Detection")

st.write(
    "Upload a WAV audio file and detect the speaker's emotion."
)


audio_file = st.file_uploader(
    "Upload Audio",
    type=["wav"]
)



if audio_file:


    st.audio(
        audio_file
    )


    if st.button(
        "Predict Emotion"
    ):


        features = extract_features(
            audio_file
        )


        features = features.reshape(
            1,-1
        )


        features = scaler.transform(
            features
        )


        prediction = model.predict(
            features
        )


        emotion = encoder.inverse_transform(
            prediction
        )


        st.success(
            f"Detected Emotion: {emotion[0].upper()}"
        )


        if hasattr(model,"predict_proba"):

            probability = model.predict_proba(
                features
            )

            confidence = np.max(
                probability
            ) * 100


            st.info(
                f"Confidence: {confidence:.2f}%"
            )