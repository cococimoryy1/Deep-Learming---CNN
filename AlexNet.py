import os
import time
from glob import glob
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    roc_auc_score, precision_recall_fscore_support, roc_curve, auc as calc_auc
)
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------
# Helper functions
# -----------------------
def build_alexnet(input_shape=(128,128,3), n_classes=10, dropout_rate=0.5):
    model = models.Sequential([
        layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(64, (3,3), activation='relu'),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2,2)),

        layers.Conv2D(128, (3,3), activation='relu'),
        layers.MaxPooling2D((2,2)),

        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(dropout_rate),
        layers.Dense(n_classes, activation='softmax')
    ])
    return model


def get_file_label_list(root_dir, exts=('jpg','jpeg','png','bmp')):
    filepaths, labels = [], []
    classes = sorted([d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))])
    for cls in classes:
        pattern = os.path.join(root_dir, cls, '**/*')
        for p in glob(pattern, recursive=True):
            if os.path.isfile(p) and p.split('.')[-1].lower() in exts:
                filepaths.append(p)
                labels.append(cls)
    df = pd.DataFrame({'filepath': filepaths, 'label': labels})
    return df, classes


# -----------------------
# Streamlit UI
# -----------------------
st.title("🍛 AlexNet Training & Evaluation — Padang Food Classification")

with st.sidebar:
    st.header("⚙️ Konfigurasi")
    root_dir = st.text_input("Folder dataset (root)", value="./dataset_padang_food")
    img_h = st.number_input("Input height", value=128)
    img_w = st.number_input("Input width", value=128)
    batch_size = st.number_input("Batch size", value=16)
    epochs = st.number_input("Epochs", value=3)
    lr = st.number_input("Learning rate", value=1e-4, format="%.6f")
    test_ratio = st.number_input("Test set ratio", value=0.2)
    start_btn = st.button("🚀 Mulai Training")

if start_btn:
    if not os.path.isdir(root_dir):
        st.error("❌ Folder dataset tidak ditemukan.")
    else:
        with st.spinner("📁 Mengumpulkan data..."):
            df, classes = get_file_label_list(root_dir)
        st.write(f"📸 Total gambar: {len(df)} — Kelas: {len(classes)}")

        # Split data
        val_ratio = 0.2
        trainval_df, test_df = train_test_split(df, test_size=test_ratio, stratify=df['label'], random_state=42)
        train_df, val_df = train_test_split(trainval_df, test_size=val_ratio, stratify=trainval_df['label'], random_state=42)

        st.write("📊 Jumlah data:", {"train": len(train_df), "val": len(val_df), "test": len(test_df)})

        le = LabelEncoder()
        le.fit(df['label'].values)
        n_classes = len(le.classes_)

        # Data augmentation
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            horizontal_flip=True,
            rotation_range=20,
            shear_range=0.2,
            zoom_range=0.2,
            fill_mode='nearest'
        )
        test_val_datagen = ImageDataGenerator(rescale=1./255)

        train_gen = train_datagen.flow_from_dataframe(
            train_df.assign(label_str=train_df['label']),
            x_col='filepath', y_col='label_str',
            target_size=(img_h,img_w),
            classes=list(le.classes_),
            batch_size=int(batch_size),
            class_mode='categorical',
            shuffle=True
        )
        val_gen = test_val_datagen.flow_from_dataframe(
            val_df.assign(label_str=val_df['label']),
            x_col='filepath', y_col='label_str',
            target_size=(img_h,img_w),
            classes=list(le.classes_),
            batch_size=int(batch_size),
            class_mode='categorical',
            shuffle=False
        )
        test_gen = test_val_datagen.flow_from_dataframe(
            test_df.assign(label_str=test_df['label']),
            x_col='filepath', y_col='label_str',
            target_size=(img_h,img_w),
            classes=list(le.classes_),
            batch_size=int(batch_size),
            class_mode='categorical',
            shuffle=False
        )

        # === Build model ===
        st.info("Membangun model AlexNet...")
        model = build_alexnet(input_shape=(img_h,img_w,3), n_classes=n_classes)
        model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'])
        st.text(model.summary())

        # === Train model ===
        os.makedirs("checkpoints", exist_ok=True)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint("checkpoints/alexnet_best.keras", monitor='val_accuracy', save_best_only=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
        ]

        st.write("🚧 Training dimulai...")
        start = time.time()
        history = model.fit(train_gen, validation_data=val_gen, epochs=int(epochs), callbacks=callbacks)
        dur_train = time.time() - start
        st.success(f"✅ Training selesai dalam {dur_train:.1f} detik.")

        # === Grafik Training ===
        st.subheader("📈 Grafik Training")
        fig1, ax1 = plt.subplots(1, 2, figsize=(12, 4))
        ax1[0].plot(history.history['accuracy'], label='Train Acc')
        ax1[0].plot(history.history['val_accuracy'], label='Val Acc')
        ax1[0].set_title('Akurasi per Epoch')
        ax1[0].legend()
        ax1[0].grid(True)

        ax1[1].plot(history.history['loss'], label='Train Loss')
        ax1[1].plot(history.history['val_loss'], label='Val Loss')
        ax1[1].set_title('Loss per Epoch')
        ax1[1].legend()
        ax1[1].grid(True)
        st.pyplot(fig1)

        # === Evaluasi ===
        st.subheader("🔍 Evaluasi pada Test Set")
        start_test = time.time()
        preds_prob = model.predict(test_gen)
        y_true = test_gen.classes
        dur_test = time.time() - start_test

        y_pred = np.argmax(preds_prob, axis=1)
        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)

        # === ROC-AUC ===
        try:
            y_true_bin = to_categorical(y_true, num_classes=n_classes)
            auc_macro = roc_auc_score(y_true_bin, preds_prob, average='macro', multi_class='ovr')
        except Exception as e:
            auc_macro = None
            st.warning(f"ROC-AUC tidak dapat dihitung: {e}")

        # === ROC Curve per kelas ===
        if auc_macro is not None:
            st.subheader("📉 ROC Curve per Kelas")
            fig_roc, ax_roc = plt.subplots(figsize=(8,6))
            for i, label in enumerate(le.classes_):
                fpr, tpr, _ = roc_curve(y_true_bin[:, i], preds_prob[:, i])
                roc_auc = calc_auc(fpr, tpr)
                ax_roc.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {roc_auc:.2f})")
            ax_roc.plot([0,1],[0,1],'--',color='gray')
            ax_roc.set_xlabel("False Positive Rate")
            ax_roc.set_ylabel("True Positive Rate")
            ax_roc.set_title("ROC Curve per Kelas")
            ax_roc.legend(loc="lower right")
            st.pyplot(fig_roc)

        # === Akurasi per kelas ===
        st.subheader("📋 Akurasi per Kelas")
        y_true = np.array(y_true).ravel()
        y_pred = np.array(y_pred).ravel()

        per_class_acc = {}
        for i, label in enumerate(le.classes_):
            mask = (y_true == i)
            if np.any(mask):  # hanya hitung kalau kelas itu ada di data uji
                per_class_acc[label] = np.mean(y_pred[mask] == y_true[mask])
            else:
                per_class_acc[label] = np.nan  # kelas tidak muncul di test set

        # Tampilkan tabel akurasi
        df_acc = pd.DataFrame(list(per_class_acc.items()), columns=["Kelas", "Akurasi"])
        st.dataframe(df_acc.style.format({"Akurasi": "{:.2%}"}))

        # === Confusion Matrix ===
        st.subheader("🧩 Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=le.classes_, yticklabels=le.classes_, cbar=True, ax=ax_cm)
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Kelas Sebenarnya")
        ax_cm.set_title("Confusion Matrix (AlexNet)")
        st.pyplot(fig_cm)

        # === Tabel Ringkasan ===
        st.subheader("📊 Ringkasan Hasil Evaluasi")
        # Hitung total waktu training + testing
        total_time = dur_train + dur_test
        # Tampilkan juga sebagai teks ringkas
        st.write(f"⏱️ **Waktu Training:** {dur_train:.2f} detik")
        st.write(f"⏱️ **Waktu Testing:** {dur_test:.2f} detik")
        st.write(f"🕒 **Total Waktu (Training + Testing):** {total_time:.2f} detik")
        st.write("---")
        # Buat tabel metrik lengkap
        summary_data = {
            "Metrik": [
                "Akurasi","Precision (Macro)","Recall (Macro)","F1-Score (Macro)","ROC-AUC (Macro)","Waktu Training (s)",
                "Waktu Testing (s)","Total Waktu (s)"
            ],
            "Nilai": [
                f"{acc:.4f}", f"{prec:.4f}",f"{rec:.4f}", f"{f1:.4f}", f"{auc_macro:.4f}" if auc_macro is not None else "-",
                f"{dur_train:.1f}",
                f"{dur_test:.1f}",
                f"{total_time:.1f}"
            ]
        }
        df_summary = pd.DataFrame(summary_data)
        st.table(df_summary)
        st.balloons()
