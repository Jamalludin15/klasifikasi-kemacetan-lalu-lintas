from __future__ import annotations

import math
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow.keras.models import load_model


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model_bpnn_terbaik.keras"
SCALER_PATH = ROOT / "scaler.pkl"
ENCODER_PATH = ROOT / "encoder.pkl"

FEATURES = ["hour", "day", "temp", "rain_1h", "clouds_all", "holiday"]
DAY_CODES = {
    "Senin": 0,
    "Selasa": 1,
    "Rabu": 2,
    "Kamis": 3,
    "Jumat": 4,
    "Sabtu": 5,
    "Minggu": 6,
}
DISPLAY_CLASSES = ["Lancar", "Sedang", "Macet"]
CLASS_COLORS = {"Lancar": "#16794b", "Sedang": "#a76500", "Macet": "#b42318"}
MEDIAN_TEMP = 280.15
MEDIAN_RAIN = 0.0
RAIN_MISSING_MARKER = 9831.30


def _load_model(model_path: Path):
    if model_path.is_file():
        return load_model(model_path, compile=False)

    if not model_path.is_dir():
        raise FileNotFoundError(f"File model tidak ditemukan: {model_path}")

    required_files = {"config.json", "metadata.json", "model.weights.h5"}
    available_files = {item.name for item in model_path.iterdir() if item.is_file()}
    missing_files = required_files - available_files
    if missing_files:
        raise FileNotFoundError(
            "Folder model tidak lengkap. File yang tidak ditemukan: "
            + ", ".join(sorted(missing_files))
        )

    # Keras membaca format .keras sebagai ZIP; buat arsip sementara tanpa mengubah artefak.
    with tempfile.TemporaryDirectory() as temporary_directory:
        archive_path = Path(temporary_directory) / "model_bpnn_terbaik.keras"
        with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_STORED) as archive:
            for item in sorted(model_path.iterdir()):
                if item.is_file():
                    archive.write(item, arcname=item.name)
        return load_model(archive_path, compile=False)


@st.cache_resource(show_spinner="Memuat model dan artefak preprocessing...")
def load_artifacts():
    for artifact_path in (SCALER_PATH, ENCODER_PATH):
        if not artifact_path.is_file():
            raise FileNotFoundError(f"File artefak tidak ditemukan: {artifact_path}")

    model = _load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    encoder = joblib.load(ENCODER_PATH)

    if getattr(scaler, "n_features_in_", len(FEATURES)) != len(FEATURES):
        raise ValueError("Scaler tidak sesuai: jumlah fitur harus tepat 6.")
    scaler_features = getattr(scaler, "feature_names_in_", None)
    if scaler_features is not None and list(scaler_features) != FEATURES:
        raise ValueError(
            "Urutan fitur scaler tidak sesuai. Ditemukan: "
            + ", ".join(map(str, scaler_features))
        )

    classes = [str(label) for label in encoder.inverse_transform(np.arange(3))]
    if len(classes) != 3 or set(classes) != set(DISPLAY_CLASSES):
        raise ValueError(
            "Encoder harus berisi tiga kelas: Lancar, Sedang, dan Macet. "
            f"Kelas yang ditemukan: {classes}"
        )

    model_input_shape = model.input_shape
    model_output_shape = model.output_shape
    if model_input_shape[-1] != len(FEATURES) or model_output_shape[-1] != len(classes):
        raise ValueError(
            "Dimensi model tidak cocok dengan artefak: model harus menerima 6 fitur "
            "dan menghasilkan 3 probabilitas kelas."
        )

    return model, scaler, encoder, classes


def show_home() -> None:
    st.title("Aplikasi Klasifikasi Tingkat Kemacetan Lalu Lintas")
    st.caption(
        "Perkirakan kategori kemacetan dari waktu, cuaca, dan informasi hari "
        "menggunakan model BPNN hasil penelitian."
    )

    try:
        model, scaler, encoder, classes = load_artifacts()
    except Exception as error:
        st.error(f"Artefak belum dapat dimuat: {error}")
        st.info(
            "Pastikan model_bpnn_terbaik.keras, scaler.pkl, dan encoder.pkl berada "
            "di folder yang sama dengan app.py."
        )
        return

    st.subheader("Masukkan kondisi pengamatan")
    with st.form("prediction_form"):
        first_column, second_column = st.columns(2)
        with first_column:
            hour = st.selectbox("Jam pengamatan", options=list(range(24)), format_func=lambda value: f"{value:02d}:00")
            day_name = st.selectbox("Hari pengamatan", options=list(DAY_CODES))
            temp = st.number_input(
                "Suhu udara (Kelvin)", value=MEDIAN_TEMP, step=0.01, format="%.2f"
            )
        with second_column:
            rain_1h = st.number_input(
                "Curah hujan (mm)", min_value=0.0, value=0.0, step=0.1, format="%.2f"
            )
            clouds_all = st.number_input(
                "Tutupan awan (%)", min_value=0, max_value=100, value=50, step=1
            )
            holiday_name = st.selectbox("Status hari", options=["Tidak Libur", "Hari Libur"])

        st.caption(
            "Sesuai preprocessing training, suhu 0 Kelvin dan penanda curah hujan "
            "9831.30 mm diganti dengan median data training."
        )
        submitted = st.form_submit_button("Prediksi Kemacetan", type="primary", use_container_width=True)

    if not submitted:
        return

    input_values = {
        "hour": float(hour),
        "day": float(DAY_CODES[day_name]),
        "temp": float(temp),
        "rain_1h": float(rain_1h),
        "clouds_all": float(clouds_all),
        "holiday": float(holiday_name == "Hari Libur"),
    }
    if not all(math.isfinite(value) for value in input_values.values()):
        st.error("Semua nilai harus berupa angka yang valid.")
        return

    if input_values["temp"] == 0:
        input_values["temp"] = MEDIAN_TEMP
    if input_values["rain_1h"] == RAIN_MISSING_MARKER:
        input_values["rain_1h"] = MEDIAN_RAIN

    input_frame = pd.DataFrame([[input_values[name] for name in FEATURES]], columns=FEATURES)
    try:
        normalized_input = scaler.transform(input_frame)
        probabilities = np.asarray(model.predict(normalized_input, verbose=0))[0]
        if probabilities.shape != (len(classes),) or not np.isfinite(probabilities).all():
            raise ValueError("Model tidak menghasilkan tiga probabilitas yang valid.")
        predicted_index = int(np.argmax(probabilities))
        predicted_class = classes[predicted_index]
    except Exception as error:
        st.error(f"Prediksi tidak dapat dilakukan: {error}")
        return

    st.divider()
    st.subheader("Hasil Prediksi")
    color = CLASS_COLORS[predicted_class]
    st.markdown(
        f'<div style="border-left: 6px solid {color}; padding: 14px 18px; '
        f'background: #f5f7f6; margin-bottom: 16px;">'
        f'<div style="font-size: 13px; color: #53615b;">Kategori dengan probabilitas tertinggi</div>'
        f'<div style="font-size: 30px; font-weight: 700; color: {color};">{predicted_class}</div>'
        f'<div>Prediksi menunjukkan kondisi lalu lintas berada pada kategori {predicted_class}.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Hasil ini merupakan prediksi model berdasarkan data yang dimasukkan, "
        "bukan informasi kondisi lalu lintas secara real-time."
    )

    st.markdown("**Probabilitas setiap kategori**")
    probability_by_class = {label: float(probabilities[index]) for index, label in enumerate(classes)}
    probability_columns = st.columns(3)
    for column, label in zip(probability_columns, DISPLAY_CLASSES):
        with column:
            st.metric(label, f"{probability_by_class[label] * 100:.2f}%")
    chart_data = pd.DataFrame(
        {"Probabilitas (%)": [probability_by_class[label] * 100 for label in DISPLAY_CLASSES]},
        index=DISPLAY_CLASSES,
    )
    st.bar_chart(chart_data, horizontal=True, x_label="Persentase", y_label="Kategori", height=190)

    st.markdown("**Ringkasan input**")
    summary = pd.DataFrame(
        {
            "Fitur": ["Jam", "Hari", "Suhu (K)", "Curah hujan (mm)", "Tutupan awan (%)", "Status hari"],
            "Nilai": [
                f"{int(hour):02d}:00",
                day_name,
                f"{input_values['temp']:.2f}",
                f"{input_values['rain_1h']:.2f}",
                f"{int(clouds_all)}%",
                holiday_name,
            ],
        }
    )
    st.dataframe(summary, hide_index=True, use_container_width=True)


def show_model_information() -> None:
    st.title("Tentang Model")
    st.caption("Ringkasan metode dan konfigurasi model yang digunakan dalam penelitian.")

    details = {
        "Metode": "Backpropagation Neural Network (BPNN)",
        "Arsitektur": "6–32–16–3",
        "Aktivasi": "ReLU (hidden), Softmax (output)",
        "Optimizer": "Adam",
        "Learning rate": "0,001",
        "Loss function": "Sparse Categorical Crossentropy",
        "Epoch": "100",
        "Batch size": "32",
        "Akurasi pengujian": "89,93%",
        "Precision Macro": "90,11%",
        "Recall Macro": "89,92%",
        "F1-Score Macro": "89,99%",
        "Test loss": "0,2768",
    }
    st.dataframe(
        pd.DataFrame({"Parameter": details.keys(), "Nilai": details.values()}),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Cara kerja BPNN")
    st.write(
        "Enam fitur masukan dinormalisasi menggunakan scaler hasil training, lalu "
        "diproses berurutan oleh dua hidden layer beraktivasi ReLU. Lapisan output "
        "Softmax menghasilkan probabilitas untuk kelas Lancar, Sedang, dan Macet. "
        "Kelas dengan probabilitas tertinggi menjadi hasil klasifikasi. Bobot model, "
        "scaler, dan encoder berasal dari hasil penelitian; aplikasi tidak melakukan training ulang."
    )
    st.subheader("Pengkodean input")
    st.write(
        "Hari menggunakan kode Pandas dayofweek: Senin 0 sampai Minggu 6. Status "
        "hari menggunakan 0 untuk Tidak Libur dan 1 untuk Hari Libur. Urutan fitur "
        "yang diberikan ke scaler adalah hour, day, temp, rain_1h, clouds_all, holiday."
    )


st.set_page_config(page_title="Klasifikasi Kemacetan BPNN", layout="wide")
with st.sidebar:
    st.markdown("### Klasifikasi Kemacetan")
    page = st.radio("Menu", ["Beranda", "Tentang Model"], label_visibility="collapsed")

if page == "Beranda":
    show_home()
else:
    show_model_information()