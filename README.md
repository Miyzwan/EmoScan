# EmoScan

Real-time facial expression recognition from a webcam, in the browser.

EmoScan finds faces in each webcam frame with an OpenCV Haar cascade. It then classifies every 48×48 face crop with a Keras CNN (`model_ekspresi_wajah_74.h5`) and shows the predicted expression and its confidence live in a Streamlit interface. Predictions below the confidence threshold show as *Uncertain*.

**Stack:** Python · TensorFlow/Keras · OpenCV · Streamlit

## Run it

```sh
pip install -r requirements.txt
streamlit run streamlit_emotion_webcam.py
```

Then allow camera access in the browser tab that Streamlit opens.

> A student project from 2024. The model was trained separately; only the trained weights are included here.
