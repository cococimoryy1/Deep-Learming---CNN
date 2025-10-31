# train_alexnet_streamlit.py
import os
import time
from glob import glob
import math
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer, LabelEncoder
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, precision_recall_fscore_support
)
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns   # === NEW === (for better CM visualization)

# -----------------------
# Helper functions
# -----------------------
def build_alexnet(input_shape=(128,128,3), n_classes=10, dropout_rate=0.5):
    model = models.Sequential()
    model.add(layers.Conv2D(32, (3,3), activation='relu', input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))

    model.add(layers.Conv2D(64, (3,3), activation='relu'))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling2D((2,2)))

    model.add(layers.Conv2D(128, (3,3), activation='relu'))
    model.add(layers.MaxPooling2D((2,2)))

    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation='relu'))
    model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(n_classes, activation='softmax'))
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

def make_tf_dataset(df, labels_encoder, batch_size=32, img_size=(227,227), shuffle=True, augment=False, datagen=None):
    filepaths = df['filepath'].values
    labels = labels_encoder.transform(df['label'].values)
    labels_cat = to_categorical(labels, num_classes=len(labels_encoder.classes_))

    if datagen is not None and augment:
        df_copy = df.copy()
        df_copy['label_str'] = df_copy['label']
        generator = datagen.flow_from_dataframe(
            df_copy,
            x_col='filepath',
            y_col='label_str',
            target_size=img_size,
            class_mode='categorical',
            classes=list(labels_encoder.classes_),
            batch_size=batch_size,
            shuffle=shuffle
        )
        return generator
    else:
        def load_and_preprocess(path, label):
            img = tf.io.read_file(path)
            img = tf.image.decode_image(img, channels=3)
            img.set_shape([None, None, 3])
            img = tf.image.resize(img, img_size)
            img = tf.cast(img, tf.float32) / 255.0
            return img, label

        ds = tf.data.Dataset.from_tensor_slices((filepaths, labels_cat))
        if shuffle:
            ds = ds.shuffle(buffer_size=len(filepaths), seed=42)
        ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return ds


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
    test_ratio = st.number_input("Test set ratio (of total)", value=0.2)
    use_image_datagen = st.checkbox("Gunakan ImageDataGenerator (augmentasi)", value=True)
    start_btn = st.button("🚀 Mulai Training")

if start_btn:
    if not os.path.isdir(root_dir):
        st.error("❌ Folder dataset tidak ditemukan. Pastikan path benar.")
    else:
        with st.spinner("Mengumpulkan file..."):
            df, classes = get_file_label_list(root_dir)
        st.write(f"📸 Total gambar: {len(df)} — Kelas: {len(classes)}")
        st.write("Contoh kelas:", classes[:10])

        val_ratio_of_train = 0.2
        trainval_df, test_df = train_test_split(df, test_size=test_ratio, stratify=df['label'], random_state=42)
        train_df, val_df = train_test_split(trainval_df, test_size=val_ratio_of_train, stratify=trainval_df['label'], random_state=42)

        st.write("📊 Jumlah data:", {"train": len(train_df), "val": len(val_df), "test": len(test_df)})

        le = LabelEncoder()
        le.fit(df['label'].values)
        n_classes = len(le.classes_)

        if use_image_datagen:
            train_datagen = ImageDataGenerator(
                rescale=1./255,
                horizontal_flip=True,
                rotation_range=20,
                shear_range=0.2,
                zoom_range=0.2,
                fill_mode='nearest'
            )
            test_val_datagen = ImageDataGenerator(rescale=1./255)
            train_gen = make_tf_dataset(train_df, le, batch_size=int(batch_size), img_size=(img_h,img_w), shuffle=True, augment=True, datagen=train_datagen)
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
        else:
            train_ds = make_tf_dataset(train_df, le, batch_size=int(batch_size), img_size=(img_h,img_w))
            val_ds = make_tf_dataset(val_df, le, batch_size=int(batch_size), img_size=(img_h,img_w))
            test_ds = make_tf_dataset(test_df, le, batch_size=int(batch_size), img_size=(img_h,img_w))

        # === Build & Train ===
        st.info("Membangun model AlexNet...")
        model = build_alexnet(input_shape=(img_h,img_w,3), n_classes=n_classes)
        model.compile(optimizer=optimizers.Adam(learning_rate=lr), loss='categorical_crossentropy', metrics=['accuracy'])
        st.text(model.summary())

        os.makedirs("checkpoints", exist_ok=True)
        callbacks = [
            tf.keras.callbacks.ModelCheckpoint("checkpoints/alexnet_best.keras", monitor='val_accuracy', save_best_only=True, verbose=1),
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, verbose=1)
        ]

        st.write("🚧 Training dimulai...")
        start = time.time()
        if use_image_datagen:
            history = model.fit(train_gen, validation_data=val_gen, epochs=int(epochs), callbacks=callbacks)
        else:
            history = model.fit(train_ds, validation_data=val_ds, epochs=int(epochs), callbacks=callbacks)
        dur_train = time.time() - start
        st.success(f"✅ Training selesai dalam {dur_train:.1f} detik.")

        # === NEW: Plot Accuracy & Loss ===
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

        # === Evaluate ===
        st.subheader("🔍 Evaluasi pada Test Set")
        start_test = time.time()

        if use_image_datagen:
            preds_prob = model.predict(test_gen)
            y_true = test_gen.classes
        else:
            preds_prob = model.predict(test_ds)
            y_true = le.transform(test_df['label'].values)

        dur_test = time.time() - start_test

        # Ubah hasil prediksi ke indeks kelas
        y_pred = np.argmax(preds_prob, axis=1)

        # ✅ Pastikan y_true dan y_pred dalam bentuk array 1D
        y_true = np.array(y_true).ravel()
        y_pred = np.array(y_pred).ravel()

        # Hitung metrik utama
        acc = accuracy_score(y_true, y_pred)
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', zero_division=0
        )


        # === NEW: Tabel Akurasi per Kelas ===
        st.subheader("📋 Akurasi per Kelas")
        per_class_acc = {}
        for i, label in enumerate(le.classes_):
            idx = np.where(y_true == i)[0]
            if len(idx) > 0:
                per_class_acc[label] = np.mean(y_pred[idx] == y_true[idx])
        df_acc = pd.DataFrame(list(per_class_acc.items()), columns=["Kelas", "Akurasi"])
        st.dataframe(df_acc.style.format({"Akurasi": "{:.2%}"}))

        # === NEW: Confusion Matrix dengan seaborn heatmap ===
        st.subheader("🧩 Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(8,6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="YlGnBu", xticklabels=le.classes_, yticklabels=le.classes_, cbar=True, ax=ax_cm)
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Kelas Sebenarnya")
        ax_cm.set_title("Confusion Matrix (AlexNet)")
        st.pyplot(fig_cm)

        # === Ringkasan ===
        st.subheader("📊 Ringkasan Hasil")
        st.write(f"**Akurasi:** {acc:.4f}")
        st.write(f"**Precision (macro):** {prec:.4f}")
        st.write(f"**Recall (macro):** {rec:.4f}")
        st.write(f"**F1-score (macro):** {f1:.4f}")
        st.write(f"⏱️ Waktu: Training {dur_train:.1f}s, Testing {dur_test:.1f}s")
        st.balloons()
